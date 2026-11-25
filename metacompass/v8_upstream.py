"""Pinned BulkFormer Latest extraction, adaptation, and explicit context cache contracts."""
import argparse
import hashlib
import json
from contextlib import nullcontext
from pathlib import Path
import re
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from data_pipeline.download import file_digest
from metacompass.v71_data import json_write, rna_contract

CHECKPOINT = "latest-20261106-epoch20-update148300"
WEIGHTS = "19f2e82807edfd5638cd57e97712895d95409b328c9f0bb1ab58dd0e7fe9a50e"
CODE_REVISION = "cec8b90587691341f44e9ac6b46ce18c82c60bcd"


class LoRA(nn.Module):
    def __init__(self, base, rank, gain=2.):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.in_projection = nn.Linear(base.in_features,rank,bias=False,
                                       device=base.weight.device,dtype=base.weight.dtype)
        self.out_projection = nn.Linear(rank,base.out_features,bias=False,
                                        device=base.weight.device,dtype=base.weight.dtype)
        nn.init.zeros_(self.out_projection.weight)
        self.gain=gain

    def forward(self, x):
        return self.base(x)+self.gain*self.out_projection(self.in_projection(x))


class CPUGraph(nn.Module):
    """Keep the released CSR graph operation on CPU for Metal inference."""

    def __init__(self, graph):
        super().__init__()
        self.graph = graph

    def forward(self, hidden, edge_index, edge_weight):
        return self.graph(hidden.cpu(), edge_index, edge_weight).to(hidden.device)


def to_metal(model):
    graph = model.graph_block
    del model.graph_block
    model.to("mps")
    model.graph_block = CPUGraph(graph).eval()
    return model


def load(directory, device, mode="frozen", rank=8, last=2, gain=2., targets="qv"):
    from bulkformer.inference import load_latest
    modules={"qv":{"to_q","to_v"},"attention":{"to_q","to_k","to_v","to_out"},
             "attention-ffn":{"to_q","to_k","to_v","to_out","w1","w2"}}
    if mode not in {"frozen","lora","partial","full"} or not 1<=last<=12 or rank<1 or targets not in modules or gain<=0:
        raise ValueError("Invalid BulkFormer adaptation")
    directory=Path(directory)
    manifest=json.loads((directory/"manifest.json").read_text())
    if manifest["checkpoint"]["checkpoint_id"]!=CHECKPOINT or manifest["files"]["model.pt"]["sha256"]!=WEIGHTS:
        raise ValueError("Unexpected BulkFormer Latest release")
    base=load_latest(directory,device)[0]
    base.requires_grad_(mode=="full").eval()
    changed=[]
    for name,module in list(base.performer.named_modules()):
        order=re.search(r"(?:^|\.)layers\.(\d+)\.",name)
        if order is None or int(order[1]) < base.config.depth-last:
            continue
        if mode=="lora" and isinstance(module,nn.Linear) and name.rsplit(".",1)[-1] in modules[targets]:
            parent,_,leaf=name.rpartition(".")
            setattr(base.performer.get_submodule(parent),leaf,LoRA(module,rank,gain))
            changed.append("performer."+name)
        if mode=="partial" and isinstance(module,nn.Linear):
            module.requires_grad_(True)
            changed.append("performer."+name)
    if mode in {"lora","partial"} and not changed:
        raise ValueError("Pinned Performer did not expose requested trainable layers")
    if mode=="lora" and len(changed)!=last*len(modules[targets]):
        raise ValueError(f"Pinned checkpoint does not expose all requested {targets} projections: {changed}")
    names=tuple(pd.read_csv(directory/"gene_vocab.csv").ensembl_gene)
    return base,names,{"checkpoint":CHECKPOINT,"code_revision":CODE_REVISION,"weight_sha256":WEIGHTS,
                       "mode":mode,"gene_axis_count":len(names),"adapted_modules":changed,
                       "frozen_parameters":sum(p.numel() for p in base.parameters() if not p.requires_grad),
                       "trainable_parameters":sum(p.numel() for p in base.parameters() if p.requires_grad)}


def transcribe(raw, native_axis, vocabulary):
    index={gene:i for i,gene in enumerate(native_axis)}
    source=np.array([index.get(g,-1) for g in vocabulary])
    return align_log_expression(raw, source)


def align_log_expression(raw, source):
    present=source>=0
    if np.isinf(raw).any() or (raw[np.isfinite(raw)]<0).any():
        raise ValueError("Expected measured nonnegative log2(TPM+1) and NaN")
    x=np.full((len(raw),len(source)),-10.,np.float32)
    x[:,present]=np.nan_to_num(np.asarray(raw[:,source[present]],np.float32)*np.log(2),nan=-10.)
    return x


def projection_matrix(dim, width, device):
    if not 0 < width <= dim:
        raise ValueError("Projection width must be positive and at most the upstream width")
    if width==dim:
        return torch.eye(dim,device=device)
    basis=np.random.default_rng(17081).standard_normal((dim,width)).astype(np.float32)
    return torch.from_numpy(basis/np.float32(np.sqrt(width))).to(device)


def latest_context(model, expression):
    """Call the native release to avoid backend-dependent reconstruction of its graph path."""
    return model(expression,return_gene_embeddings=True)["gene_embeddings"]


class InlineBulkFormer(nn.Module):
    """Run the pinned upstream across the full input and return axis-aligned context."""
    def __init__(self, weights, device, mode, rank, layers, input_axis, output_positions, projection=None,
                 gain=2., targets="qv"):
        super().__init__()
        self.base, self.vocabulary, self.statistics = load(weights,device,mode,rank,layers,gain,targets)
        source = {gene:i for i,gene in enumerate(input_axis)}
        self.source = np.asarray([source.get(g,-1) for g in self.vocabulary])
        lookup = {gene:i for i,gene in enumerate(self.vocabulary)}
        positions = torch.tensor([lookup.get(input_axis[j],-1) for j in output_positions],device=device)
        self.register_buffer("positions",positions,persistent=False)
        basis=projection_matrix(self.base.config.dim,projection,device) if projection is not None else None
        self.register_buffer("basis",basis,persistent=False)
        self.width=projection or self.base.config.dim
        self.statistics["context_projection_width"]=projection
        if gain!=2. or targets!="qv":
            self.statistics.update({"lora_alpha_over_rank":gain,"lora_target_modules":targets})

    def train(self, mode=True):
        # Adapt parameters through deterministic released features.
        super().train(mode)
        self.base.eval()
        return self

    def forward(self, raw, valid):
        x=torch.from_numpy(align_log_expression(raw,self.source)).to(valid.device)
        feature=latest_context(self.base,x).index_select(1,self.positions.clamp_min(0))
        if self.basis is not None:
            with torch.autocast(valid.device.type,enabled=False):
                feature=feature.float() @ self.basis
        return feature.masked_fill(
            ~(valid&self.positions.ge(0))[...,None],0.)


def extract(prepared, directory, out, device, batch, projection, maximum=None, upstream="bulkformer"):
    prepared,out=Path(prepared),Path(out)
    manifest=json.loads((prepared/"manifest.json").read_text())
    raw=np.load(prepared/"bulk.npy",mmap_mode="r")
    if file_digest(prepared/"bulk.npy")!=manifest["sha256"]["bulk.npy"]:
        raise ValueError("Prepared transcriptome checksum mismatch")
    target_axis=tuple(manifest["bulk_axis"])
    if upstream=="bulkformer":
        model,model_axis,statistics=load(directory,device)
        dim=model.config.dim
    else:
        from metacompass.v7_bulk import BULK_REVISION,BULK_WEIGHTS,BulkRNABert
        model=BulkRNABert(directory,device)
        model_axis,dim=model.genes,256
        statistics={"checkpoint":BULK_REVISION,"weight_sha256":BULK_WEIGHTS,"mode":"frozen",
                    "frozen_parameters":sum(p.numel() for p in model.model.parameters()),"trainable_parameters":0}
    positions={g:i for i,g in enumerate(model_axis)}
    keep=np.array([index for index,g in enumerate(target_axis) if g in positions],dtype=np.int64)
    selection=np.array([positions[target_axis[i]] for i in keep],dtype=np.int64)
    matrix=projection_matrix(dim,projection,device)
    out.mkdir(parents=True,exist_ok=True)
    shape=(len(raw),len(selection),projection)
    contract={"rna":rna_contract(manifest),"upstream":upstream,"shape":list(shape),"model":statistics,
              "projection_seed":17081,"target_axis":hashlib.sha256("\n".join(target_axis).encode()).hexdigest()}
    if (out/"contract.json").exists():
        if json.loads((out/"contract.json").read_text())!=contract:
            raise ValueError("Existing upstream cache belongs to different data")
        dest=np.load(out/"context.npy",mmap_mode="r+")
        done=np.load(out/"done.npy",mmap_mode="r+")
    else:
        dest=np.lib.format.open_memmap(out/"context.npy",mode="w+",dtype=np.float16,shape=shape)
        done=np.lib.format.open_memmap(out/"done.npy",mode="w+",dtype=bool,shape=(len(raw),))
        done[:]=False
        np.save(out/"positions.npy",keep,allow_pickle=False)
        json_write(out/"contract.json",contract)
    jobs=np.flatnonzero(~done)[:maximum]
    start=time.monotonic()
    if str(device).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(device)
    for off in range(0,len(jobs),batch):
        ids=jobs[off:off+batch]
        values=np.array(raw[ids])
        with torch.inference_mode():
            if upstream=="bulkformer":
                x=torch.from_numpy(transcribe(values,target_axis,model_axis)).to(device)
                amp=torch.autocast("cuda",dtype=torch.bfloat16) if str(device).startswith("cuda") else nullcontext()
                with amp:
                    state=latest_context(model,x)[:,selection]
                h=state.float() @ matrix
            else:
                h=model.extract(values,"log2_TPM_plus_1",selection,batch_size=batch).to(device) @ matrix
            h=h.masked_fill(~torch.as_tensor(np.isfinite(values[:,keep]),device=device)[...,None],0.)
            h=h.cpu().numpy().astype(np.float16)
        if not np.isfinite(h).all():
            raise ValueError("Nonfinite contextual output")
        dest[ids]=h
        dest.flush()
        done[ids]=True
        done.flush()
        if off==0 or off % max(batch,32)==0:
            print(upstream,"done",int(done.sum()),len(done),flush=True)
    elapsed=time.monotonic()-start
    receipt={**contract,"device":str(device),"samples_completed":int(done.sum()),"new_samples":len(jobs),
             "seconds":elapsed,"profiles_per_second":len(jobs)/max(elapsed,.001),
             "cache_bytes":(out/"context.npy").stat().st_size,
             "peak_allocated_mib":torch.cuda.max_memory_allocated(device)/2**20 if str(device).startswith("cuda") else None,
             "peak_reserved_mib":torch.cuda.max_memory_reserved(device)/2**20 if str(device).startswith("cuda") else None}
    json_write(out/"receipt.json",receipt)
    return receipt


def read_cache(path,manifest):
    path=Path(path)
    contract=json.loads((path/"contract.json").read_text())
    context=np.load(path/"context.npy",mmap_mode="r")
    done=np.load(path/"done.npy")
    index=np.load(path/"positions.npy")
    if (contract["rna"]!=rna_contract(manifest) or tuple(contract["shape"])!=context.shape
            or len(done)!=len(context) or not done.all() or len(index)!=context.shape[1]):
        raise ValueError("Frozen feature cache incomplete or incompatible")
    inverse=np.full(len(manifest["bulk_axis"]),-1,np.int64)
    inverse[index]=np.arange(len(index))
    return context,inverse


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("prepared","weights","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--device",default="cpu")
    p.add_argument("--upstream",choices=("bulkformer","bulkrnabert"),default="bulkformer")
    p.add_argument("--batch",type=int,default=1)
    p.add_argument("--projection",type=int,default=48)
    p.add_argument("--maximum",type=int)
    p.add_argument("--threads",type=int,default=6)
    a=p.parse_args()
    torch.set_num_threads(a.threads)
    print(json.dumps(extract(a.prepared,a.weights,a.out,torch.device(a.device),a.batch,
                            a.projection,a.maximum,a.upstream),indent=2))


if __name__=="__main__":
    main()
