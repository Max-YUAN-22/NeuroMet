"""Measure official BulkFormer and MetaQuery jointly on its real RNA workload."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from metacompass.v71_data import json_write
from metacompass.v8_train import Study, cis_evidence, get_inputs, get_query, loss
from metacompass.v8_upstream import InlineBulkFormer, align_log_expression, latest_context
from models.metabolic_v8 import MetaQuery, V8Config


def run(args):
    device=torch.device("cuda")
    torch.manual_seed(3019)
    torch.set_num_threads(args.threads)
    data=Study(args.prepared,args.gem,3019,64,added=args.added)
    cfg=V8Config(args.width,args.latents,args.heads,2,args.blocks,ffn_ratio=args.ffn_ratio,dropout=args.dropout)
    inline=InlineBulkFormer(args.weights,device,"lora",args.rank,args.layers,data.axis,data.keep,
                          args.projection,args.gain,args.lora_targets)
    network=MetaQuery(len(data.axis),data.total,len(data.slices),inline.width,cfg).to(device)
    network.upstream_adapter=inline
    opt=torch.optim.AdamW([p for p in network.parameters() if p.requires_grad],lr=.0002)
    panel=next(p for p in data.slices if p.label=="CCLE__abundance")
    target_ix=data.probes[panel.label][0][:args.targets]
    axis=torch.as_tensor(data.keep,device=device)
    priors=torch.as_tensor(data.prior[:cfg.latents//2],device=device)
    diagnostics={}
    raw_align=torch.from_numpy(align_log_expression(data.x[panel.global_rows[panel.train[:1]]],inline.source)).to(device)
    with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16):
        expected=inline.base(raw_align,return_gene_embeddings=True)["gene_embeddings"].float().clone()
        actual=latest_context(inline.base,raw_align)
        delta=expected-actual.float()
        error=float(delta.abs().max())
        rms=float(delta.square().mean().sqrt())
    if not np.isfinite(error):
        raise RuntimeError("Nonfinite repeated official features")
    del expected,actual,raw_align
    for batch in args.batches:
        opt.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        rows=panel.train[:batch]
        actual_rows=panel.global_rows[rows]
        target=torch.as_tensor(panel.y[np.ix_(rows,target_ix)],device=device)
        times=[]
        upstream_times=[]
        gradients={}
        for step in range(args.repeats+1):
            torch.cuda.synchronize()
            start=time.monotonic()
            with torch.autocast("cuda",dtype=torch.bfloat16):
                x=get_inputs(network,data,actual_rows,device)
            torch.cuda.synchronize()
            upstream=time.monotonic()-start
            with torch.autocast("cuda",dtype=torch.bfloat16):
                genes,latent=network.representations(*x,prior_indices=priors,indices=axis)
                q=get_query(network,panel,target_ix,batch,device)
                mean,variance=network.retrieve(q,genes,latent,x[3],
                    expression=network.full_expression(x[2],x[3],axis),
                    cis=cis_evidence(data,panel,target_ix,x,device))
                value=loss(mean,variance,target)
            value.backward()
            for name,parameter in inline.named_parameters():
                if "out_projection" in name:
                    gradients[name]=float(parameter.grad.float().norm()) if parameter.grad is not None else 0.
            opt.step()
            opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            if step:
                times.append(time.monotonic()-start)
                upstream_times.append(upstream)
        sec=float(np.median(times))
        diagnostics[str(batch)]={"profile_seconds":times,"upstream_and_input_seconds":upstream_times,
            "profiles_per_second":batch/sec,"upstream_positions_per_second":batch*19973/sec,
            "peak_allocated_mib":torch.cuda.max_memory_allocated()/2**20,
            "peak_reserved_mib":torch.cuda.max_memory_reserved()/2**20,
            "nonzero_adapter_gradients":sum(v>0 for v in gradients.values()),
            "adapter_gradient_norms":gradients}
        if not all(v>0 and np.isfinite(v) for v in gradients.values()):
            raise RuntimeError("Missing finite gradient in a requested BulkFormer adapter")
        print(batch,diagnostics[str(batch)],flush=True)
    result={"gpu":torch.cuda.get_device_name(),"gpu_memory_mib":torch.cuda.get_device_properties(device).total_memory/2**20,
            "torch":torch.__version__,"config":vars(cfg),"net_parameters":sum(p.numel() for p in network.parameters()),
            "trainable_parameters":sum(p.numel() for p in network.parameters() if p.requires_grad),
            "upstream":inline.statistics,"dtype":"bf16 autocast","queries":len(target_ix),
            "repeated_native_feature_max_absolute_difference":error,
            "repeated_native_feature_rmse":rms,"batches":diagnostics}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    json_write(args.out,result)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for label in ("prepared","gem","weights","out"):
        p.add_argument("--"+label,type=Path,required=True)
    p.add_argument("--added",type=Path)
    p.add_argument("--width",type=int,default=192)
    p.add_argument("--heads",type=int,default=6)
    p.add_argument("--latents",type=int,default=128)
    p.add_argument("--blocks",type=int,default=4)
    p.add_argument("--ffn-ratio",type=int,default=4)
    p.add_argument("--dropout",type=float,default=0.)
    p.add_argument("--projection",type=int,default=96)
    p.add_argument("--targets",type=int,default=192)
    p.add_argument("--rank",type=int,default=8)
    p.add_argument("--layers",type=int,default=2)
    p.add_argument("--gain",type=float,default=2.)
    p.add_argument("--lora-targets",choices=("qv","attention","attention-ffn"),default="qv")
    p.add_argument("--batches",type=int,nargs="+",default=(2,4,8))
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--threads",type=int,default=6)
    print(json.dumps(run(p.parse_args()),indent=2))

if __name__=="__main__":
    main()
