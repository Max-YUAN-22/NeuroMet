"""Train and diagnose the matched metabolic RNA pretraining models."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from data_pipeline.download import file_digest
from data_pipeline.metabolic_v3 import json_file
from data_pipeline.v3_network import compile_graph, write_graphs
from metacompass.foundation import inputs
from metacompass.protein import seed_everything
from metacompass.training_runtime import atomic_save, memory_sample, snapshot, synchronize
from models.compass_adapter import resolve_device
from models.foundation_v3 import FoundationV3, MetaboliteHead

MODES=("real","randomized","generic")


def matrix(corpus):
    with np.load(corpus/"corpus.local.npz") as src:
        x,seen=inputs(src["rna"],torch.from_numpy(src["center"]),torch.from_numpy(src["scale"]))
        return x.clamp(-8,8),seen,src["fit"],src["val"]


def gradients(net, parts):
    return {name:float(torch.stack([x.grad.detach().square().sum() for x in params if x.grad is not None]).sum().sqrt())
            for name,params in parts.items() if any(x.grad is not None for x in params)}


def loss_step(net,x,seen,mask):
    score=net.reconstruct(x.masked_fill(mask,0),seen&~mask)
    return (F.smooth_l1_loss(score,x,reduction="none")*mask).sum()/mask.sum().clamp_min(1)


def diagnostic(corpus, processed, graphs, output, config, selected):
    output.mkdir(parents=True,exist_ok=False)
    x,seen,fit,_=matrix(corpus)
    root=json.loads((processed/"network_registry.json").read_text())
    axis=json.loads((corpus/"rna_axis.json").read_text())
    assays=json.loads((processed/"metabolite_registry.json").read_text())
    full=compile_graph(root,assays,axis,"real",config["seed"],cap=None)
    graph=json.loads((graphs/"real.json").read_text())
    variants=[("selected96",graph,96,2,16),("selected128",graph,128,4,16),
              ("full128",full,128,4,2)]
    reports=[]
    for dev in ("cpu",selected):
        if dev=="cpu" and reports:
            continue
        for tag,g,width,blocks,batch in variants:
            seed_everything(config["seed"],config["threads"])
            model=FoundationV3(g,width,blocks,config["rank"]).to(dev)
            a,b=x[fit[:batch]].to(dev),seen[fit[:batch]].to(dev)
            mask=(torch.rand(a.shape,generator=torch.Generator().manual_seed(40))<.3).to(dev)&b
            m=MetaboliteHead(width,config["rank"],len(g["metabolites"])).to(dev)
            synchronize(dev)
            t=perf_counter()
            model.zero_grad()
            read,local=model.metabolite_features(a,b)
            pred=m(read,local)
            loss=loss_step(model,a,b,mask)+pred.square().mean()
            loss.backward()
            norms=gradients(model,{"gene":[model.gene_id],"activity":list(model.activity.parameters()),
                                    "exchange":list(model.blocks.parameters()),"species":[model.species_id],
                                    "reaction":[model.rxn_id],"assay":list(m.parameters())})
            if not norms or any(v<=0 or not np.isfinite(v) for v in norms.values()):
                raise ValueError(f"Invalid diagnostic gradients {norms}")
            synchronize(dev)
            result={"variant":tag,"device":dev,"batch":batch,"seconds":perf_counter()-t,
                    "loss":float(loss.detach()),"gradients":norms,"shape":list(pred.shape),
                    "parameters":sum(p.numel() for p in model.parameters())+sum(p.numel() for p in m.parameters()),
                    **memory_sample(dev)}
            reports.append(result)
            print(result,flush=True)
            del model,m,pred,loss,read,local
            if dev=="mps":
                torch.mps.empty_cache()
        if selected=="cpu":
            break
    json_file(output/"device_diagnostics.json",reports)


def schedule(opt, steps, warm):
    def factor(t):
        if t<warm:
            return .2+.8*(t+1)/max(1,warm)
        return .1+.9*.5*(1+np.cos(np.pi*(t-warm)/max(1,steps-warm)))
    return torch.optim.lr_scheduler.LambdaLR(opt,factor)


def pretrain(corpus, graphs, output, config, device, mode, seed, width, blocks, epochs):
    output.mkdir(parents=True,exist_ok=False)
    seed_everything(seed,config["threads"])
    graph_path=graphs/f"{mode}.json"
    graph=json.loads(graph_path.read_text())
    x,seen,fit,val=matrix(corpus)
    args={"width":width,"blocks":blocks,"rank":config["rank"],"dropout":config["pretrain_dropout"]}
    net=FoundationV3(graph,**args).to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=config["pretrain_lr"],weight_decay=config["pretrain_wd"])
    batch=config["pretrain_batch_size"]
    sched=schedule(opt,epochs*((len(fit)+batch-1)//batch),max(8,(len(fit)//batch)//2))
    fit_x,fit_seen=x.to(device),seen.to(device)
    valid_mask=torch.rand(seen.shape,generator=torch.Generator().manual_seed(99)).to(device)<config["mask_fraction"]
    generator=torch.Generator().manual_seed(seed)
    rows=[]
    best=float("inf")
    best_epoch=None
    for epoch in range(1,epochs+1):
        net.train()
        tick=perf_counter()
        totals=[]
        for ids in torch.tensor(fit)[torch.randperm(len(fit),generator=generator)].split(batch):
            values,observed=fit_x[ids],fit_seen[ids]
            masked=(torch.rand(values.shape,generator=generator).to(device)<config["mask_fraction"]) & observed
            opt.zero_grad(set_to_none=True)
            loss=loss_step(net,values,observed,masked)
            loss.backward()
            grad=torch.nn.utils.clip_grad_norm_(net.parameters(),3.)
            opt.step()
            sched.step()
            totals.append(torch.stack((loss.detach(),grad.detach())))
        loss,grad=torch.stack(totals).mean(0).cpu().tolist()
        if not np.isfinite(loss+grad):
            raise ValueError("Nonfinite pretraining update")
        net.eval()
        with torch.no_grad():
            observation=[loss_step(net,fit_x[ix],fit_seen[ix],valid_mask[ix]&fit_seen[ix])
                         for ix in torch.tensor(val).split(batch)]
            validation=float(torch.stack(observation).mean())
        synchronize(device)
        rows.append({"epoch":epoch,"rna_fit_huber":loss,"rna_development_huber":validation,"mean_gradient":grad,
                     "lr":opt.param_groups[0]["lr"],"updates":len(totals),"seconds":perf_counter()-tick,**memory_sample(device)})
        pd.DataFrame(rows).to_csv(output/"learning.csv",index=False)
        print(mode,width,epoch,round(validation,5),round(rows[-1]["seconds"],2),flush=True)
        if validation<best-config["pretrain_min_delta"]:
            best,best_epoch=validation,epoch
            atomic_save({"state":snapshot(net),"model":args,"graph":mode,"graph_sha256":file_digest(graph_path),
                         "rna_sha256":file_digest(corpus/"corpus.local.npz"),"selected_epoch":epoch,"seed":seed},
                        output/"best.pt")
        if epoch>=config["pretrain_min_epochs"] and epoch-best_epoch>=config["pretrain_patience"]:
            break
    json_file(output/"run.json",{"mode":mode,"seed":seed,"model":args,"epochs":len(rows),
              "selected_epoch":best_epoch,"best_rna_huber":best,"updates":sum(r["updates"] for r in rows),
              "parameters":sum(p.numel() for p in net.parameters()),"checkpoint_sha256":file_digest(output/"best.pt"),
              "graph_sha256":file_digest(graph_path),"device":device,"torch":str(torch.__version__)})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("diagnose","compile","pretrain"))
    p.add_argument("--root",type=Path,default=Path("artifacts/metabolic-v3-training"))
    p.add_argument("--processed",type=Path,default=Path("data/v3/processed"))
    p.add_argument("--config",type=Path,default=Path("configs/metabolic_v3_training.json"))
    p.add_argument("--device",default="auto")
    p.add_argument("--graph",choices=MODES,default="real")
    p.add_argument("--width",type=int,default=128)
    p.add_argument("--blocks",type=int,default=4)
    p.add_argument("--epochs",type=int)
    p.add_argument("--seed",type=int)
    a=p.parse_args()
    cfg=json.loads(a.config.read_text())
    device=resolve_device(a.device)
    root=a.root
    if a.mode=="compile":
        write_graphs(a.processed,root/"corpus",root/"graphs",cfg["seed"],cfg["ports_per_anchor"])
    elif a.mode=="diagnose":
        diagnostic(root/"corpus",a.processed,root/"graphs",root/"diagnostics",cfg,device)
    else:
        seed=cfg["seed"] if a.seed is None else a.seed
        dest=root/f"pretrained/{a.graph}-{a.width}-{seed}"
        pretrain(root/"corpus",root/"graphs",dest,cfg,device,a.graph,seed,a.width,a.blocks,
                 a.epochs or cfg["pretrain_epochs"])


if __name__=="__main__":
    main()
