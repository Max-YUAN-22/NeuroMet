"""Export portable RNA states and score independent historical protein transfer probes."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
import torch
from torch import nn

from data_pipeline.download import file_digest
from metacompass.v6_baselines import features, kernel_predict, kernels
from metacompass.v71_data import json_write
from metacompass.v71_train import Dataset, atomic_save, correlation
from metacompass.v8_train import Study
from models.metabolic_v8 import GeneStream, MetabolicStates, V8Config


class FrozenV8(nn.Module):
    def __init__(self,path):
        super().__init__()
        a=torch.load(path,map_location="cpu",weights_only=True)
        self.axis=tuple(a["axis"])
        self.cfg=V8Config(**a["config"])
        self.context_width=a["gene"]["upstream.weight"].shape[1]
        self.needs_context=a.get("contextual",False)
        self.gene=GeneStream(len(self.axis),self.cfg.width,self.context_width)
        self.states=MetabolicStates(self.cfg)
        self.gene.load_state_dict(a["gene"],strict=True)
        self.states.load_state_dict(a["latent"],strict=True)
        self.register_buffer("indices",torch.as_tensor(a["active_gene_tokens"]),persistent=False)
        self.register_buffer("prior",a["subsystem_members"],persistent=False)
        self.quantiles=a["quantiles"].numpy()
        self.requires_grad_(False).eval()

    @torch.inference_mode()
    def forward(self,raw,context=None):
        array=np.asarray(raw)
        if array.ndim!=2 or array.shape[1]!=len(self.axis):
            raise ValueError("Expected the complete ordered raw RNA axis")
        if self.needs_context and context is None:
            raise ValueError("This export requires the bound frozen contextual views")
        device=self.indices.device
        selection=self.indices.cpu().numpy()
        x=array[:,selection]
        valid=np.isfinite(x)
        if (valid.sum(1)==0).any() or np.isinf(x).any() or (x[valid]<0).any():
            raise ValueError("Expected measured nonnegative log2(TPM+1) values and optional NaNs")
        same=rankdata(x,axis=1,nan_policy="omit")/(valid.sum(1,keepdims=True)+1)
        less=(x[None]>self.quantiles[:,None]).sum(0)
        ties=(x[None]==self.quantiles[:,None]).sum(0)
        across=np.where(valid,(less+.5*ties)/5-.9,0.)
        tensor=lambda v:torch.as_tensor(v.astype(np.float32),device=device)
        if context is not None:
            if context.shape!=(*array.shape,self.context_width):
                raise ValueError("Ordered contextual features must match the export")
            context=torch.as_tensor(context[:,selection],device=device)
        mask=torch.as_tensor(valid,device=device)
        genes=self.gene(tensor(np.nan_to_num(x)),tensor(np.nan_to_num(2*same-1).astype(np.float16)),
                        tensor(across.astype(np.float16)),mask,
                        context,self.indices)
        prior=None
        if self.prior is not None:
            linked=self.prior.ge(0)
            prior=(self.gene.identities(self.prior.clamp_min(0))*linked[...,None]).sum(1)
            prior=prior/linked.sum(1,keepdim=True).clamp_min(1)
        return genes,self.states(genes,mask,prior)


def export(path, prepared, gem, added):
    state=torch.load(path,map_location="cpu",weights_only=True)
    info=json.loads((path.parent/"learning.json").read_text())
    if info["contextual"]:
        raise ValueError("The fitted raw export utility expects a raw-input run")
    if "quantiles" not in state:
        n=len(state["active_gene_tokens"])
        data=Study(prepared,gem,info["seed"],64,added=added,max_genes=n)
        if state["active_gene_tokens"]!=data.keep.tolist():
            raise ValueError("The training gene axis is different from the export axis")
        state["quantiles"]=torch.from_numpy(data.quantiles)
        prior=data.prior[:state["config"]["latents"]//2]
        state["subsystem_members"]=torch.from_numpy(prior)
        atomic_save(state,path)
    return file_digest(path)


def predict_single(train, test, y, penalty):
    shift=train.mean(0)
    scale=train.std(0).clip(1e-4)
    x=(train-shift)/scale
    q=(test-shift)/scale
    width=x.shape[1]
    gram=x@x.T/width
    gram.flat[::len(gram)+1]+=penalty
    weights=solve(gram,y-y.mean(),assume_a="pos")
    return q@x.T@weights/width+y.mean()


def whole_rna_probe(rna, y, support, inner, query, donors):
    options=(.005,.05,.5,5.,50.)
    eligible=np.isfinite(y[support]).sum(0)>=8
    scores=[]
    core,select=support[~inner],support[inner]
    for view in ("log","rank"):
        a,b,_=features(rna[core],rna[select],view)
        gram,cross=kernels(a,b,"linear")
        candidates=kernel_predict(gram,cross,y[core],np.repeat("support",len(core)),donors[core],
                                  eligible,options,minimum=8)
        for penalty,p in candidates.items():
            rho=correlation(y[select],p,minimum=8)["rho"]
            if rho is not None:
                scores.append((rho,view,penalty))
    _,view,penalty=max(scores)
    a,b,_=features(rna[support],rna[query],view)
    gram,cross=kernels(a,b,"linear")
    p=kernel_predict(gram,cross,y[support],np.repeat("support",len(support)),donors[support],
                     eligible,(penalty,),minimum=8)[penalty]
    return {**correlation(y[query],p),"view":view,"penalty":penalty}


def probe(prepared, model, batch=8):
    d=Dataset(prepared,None,raw_only=True,stage_c=True)
    transfer=next(p for p in d.panels.values() if p.task=="transfer")
    held=np.array([int(x[:8],16)%5==0 for x in d.donors[transfer.row]])
    support,query=np.flatnonzero(~held),np.flatnonzero(held)
    inner=np.array([int(d.donors[transfer.row[i]][9:17],16)%4==0 for i in support])
    y=transfer.targets
    base=np.load(Path(prepared)/"bulk.npy",mmap_mode="r")
    vocabulary_index={gene:i for i,gene in enumerate(model.axis)}
    selected_targets=np.argsort(-(np.isfinite(y[support]).sum(0)),kind="stable")
    active_position={index:j for j,index in enumerate(model.indices.tolist())}
    retained=[]
    for target in selected_targets:
        gene=d.receipt["genes"][target]
        at=vocabulary_index.get(gene,-1)
        if at in active_position and np.isfinite(y[support,target]).sum()>=36:
            retained.append((target,at))
        if len(retained)==96:
            break
    target_idx=np.array([t for t,_ in retained])
    absolute=np.array([a for _,a in retained])
    local=np.array([active_position[a] for a in absolute])
    measurements=y[:,target_idx]
    cls=[]; latent=[]
    for ix in np.array_split(transfer.row,max(1,len(transfer.row)//batch)):
        genes,h=model(base[ix])
        cls.append(genes[:,local].float().cpu().numpy())
        latent.append(h.flatten(1).float().cpu().numpy())
    gene=np.concatenate(cls).astype(np.float64)
    state=np.concatenate(latent).astype(np.float64)
    cis=np.nan_to_num(base[np.ix_(transfer.row,absolute)])[...,None].astype(np.float64)
    prediction={name:[] for name in ("raw_cis","gene_token","latent","gene_plus_latent")}
    for i in range(len(target_idx)):
        values=measurements[:,i]
        shapes={"raw_cis":cis[:,i],"gene_token":gene[:,i],"latent":state,
                "gene_plus_latent":np.column_stack((gene[:,i],state))}
        train=support[np.isfinite(values[support])]
        core=support[~inner & np.isfinite(values[support])]
        selection=support[inner & np.isfinite(values[support])]
        for name,feature in shapes.items():
            path=[]
            for alpha in (.005,.05,.5,5.,50.):
                guess=predict_single(feature[core],feature[selection],values[core],alpha)
                score=correlation(values[selection,None],guess[:,None],minimum=5)["rho"]
                if score is not None:
                    path.append((score,alpha))
            alpha=max(path)[1] if path else .5
            prediction[name].append(predict_single(feature[train],feature[query],values[train],alpha))
    return {"development_domain":transfer.name,"support_donors":len(support),"query_donors":len(query),
            "target_count":len(retained),"nested_prior_penalties":[.005,.05,.5,5.,50.],
            "predictors":{**{name:correlation(measurements[query],np.stack(p,axis=1))
                          for name,p in prediction.items()},
                          "whole_RNA_Ridge":whole_rna_probe(base[transfer.row],measurements,support,inner,query,
                                                           d.donors[transfer.row])}}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for label in ("prepared","gem","checkpoint","out"):
        p.add_argument("--"+label,type=Path,required=True)
    p.add_argument("--added",type=Path)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--device",default="cpu")
    a=p.parse_args()
    torch.set_num_threads(a.threads)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(a.threads):
        sha=export(a.checkpoint,a.prepared,a.gem,a.added)
        model=FrozenV8(a.checkpoint).to(a.device)
        result=probe(a.prepared,model)
    result["representation_sha256"]=sha
    json_write(a.out,result)
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
