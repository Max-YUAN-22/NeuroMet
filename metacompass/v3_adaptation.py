"""Nested study selection for graph transfer, anchored neural heads and additive kernels."""
import argparse
import json
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from scipy.linalg import solve
from torch.nn import functional as F

from data_pipeline.download import file_digest
from data_pipeline.metabolic_v3 import json_file
from metacompass.foundation import inputs
from metacompass.metabolite_benchmark import (Data, MIN_MEASURED, STUDIES, expression_view, mask_groups,
                                              rank_skill, ridge, scored, standardize, verify_split)
from metacompass.protein import seed_everything
from metacompass.training_runtime import atomic_save, snapshot, synchronize
from metacompass.v3_pretraining import MODES, schedule
from models.compass_adapter import resolve_device
from models.foundation_v3 import FoundationV3, MetaboliteHead

NEURAL={"frozen_low":("frozen",.10),"frozen_high":("frozen",.30),
        "partial":("partial",.15),"full":("full",.30),"direct":("frozen",.20),
        "normalized_direct":("frozen",.20),"normalized_residual":("frozen",.20)}
DIRECT={"direct","normalized_direct"}
ALPHAS=(2.,16.,64.)


class Fold:
    """Only a declared reference set can produce fitted targets and normalization."""
    def __init__(self,data,train,query,registry):
        self.fit,self.query=data.indices(train),data.indices(query)
        verify_split(data,self.fit,self.query)
        self.train_studies=tuple(train)
        self.group=data.samples.iloc[self.fit].study.to_numpy()
        features,_=expression_view(data,self.fit,self.query,registry,None,need_pca=False)
        self.rna=features["rna"]
        self.pathway=features["pathway"]
        self.y,self.support,self.counts=data.training(train)
        self.relative=self.y[:,self.support]
        self.base=np.full((len(self.query),self.y.shape[1]),.5,dtype=np.float32)
        self.offset=self.crossfit()

    def anchor(self,alpha):
        output=self.base.copy()
        output[:,self.support]=ridge(*self.rna,self.relative,alpha)
        return output

    def crossfit(self):
        x,_=self.rna
        offset=np.full_like(self.relative,.5)
        for group in self.train_studies:
            held=self.group==group
            count=np.isfinite(self.relative[~held]).sum(0)
            eligible=count>=MIN_MEASURED
            if eligible.any():
                offset[np.ix_(held,eligible)]=ridge(x[~held],x[held],self.relative[np.ix_(~held,eligible)],16.)
        return offset


class Bank:
    def __init__(self,data,base,device,width):
        self.root=base
        corpus=base/"corpus"
        self.graphs={m:json.loads((base/f"graphs/{m}.json").read_text()) for m in MODES}
        self.graph_hash={m:file_digest(base/f"graphs/{m}.json") for m in MODES}
        self.rna_hash=file_digest(corpus/"corpus.local.npz")
        axis=self.graphs["real"]["axis"]["genes"]
        if self.graphs["real"]["metabolites"]!=data.met_ids:
            raise ValueError("The decoder analyte axis differs from the measured registry")
        lookup={g:i for i,g in enumerate(data.genes)}
        x=np.full((len(data.samples),len(axis)),np.nan,dtype=np.float32)
        available=[(j,lookup[g]) for j,g in enumerate(axis) if g in lookup]
        left,right=zip(*available,strict=True)
        x[:,left]=data.x[:,right]
        with np.load(corpus/"corpus.local.npz") as pp:
            self.x,self.seen=inputs(x,torch.from_numpy(pp["center"]),torch.from_numpy(pp["scale"]))
        self.x=self.x.clamp(-8,8).to(device)
        self.seen=self.seen.to(device)
        self.device=device
        self.width=width
        self.cached={}
        self.checksums={}

    def checkpoint(self,mode,seed):
        name=f"{mode}-{self.width}-{seed}"
        result=self.root/f"pretrained/{name}"
        path=result/"best.pt"
        state=torch.load(path,weights_only=True,map_location="cpu")
        proof=json.loads((result/"run.json").read_text())
        self.checksums[name]=file_digest(path)
        if (state["graph_sha256"]!=self.graph_hash[mode] or state["rna_sha256"]!=self.rna_hash
                or self.checksums[name]!=proof["checkpoint_sha256"]):
            raise ValueError("Transfer checkpoint, graph or RNA corpus changed")
        return state

    def net(self,mode,seed):
        state=self.checkpoint(mode,seed)
        model=FoundationV3(self.graphs[mode],**state["model"],stable_norm=True).to(self.device)
        model.load_state_dict(state["state"])
        return model

    @torch.no_grad()
    def frozen(self,mode,seed):
        if (mode,seed) not in self.cached:
            model=self.net(mode,seed).eval()
            pieces=[model.metabolite_features(x,m) for x,m in zip(self.x.split(64),self.seen.split(64),strict=True)]
            self.cached[mode,seed]=tuple(torch.cat(z) for z in zip(*pieces,strict=True))
        return self.cached[mode,seed]


def parameters(net, head, policy, learning_rate):
    if policy=="full":
        net.requires_grad_(True)
    else:
        net.requires_grad_(False)
        if policy=="partial":
            for module in (net.blocks[-1],net.backbone,net.graph_pool,net.graph_norm):
                module.requires_grad_(True)
    net.rna_bias.requires_grad_(False)
    net.local_rna.requires_grad_(False)
    trainable=[p for p in net.parameters() if p.requires_grad]
    groups=[{"params":head.parameters(),"lr":learning_rate}]
    if trainable:
        groups.append({"params":trainable,"lr":learning_rate*.12})
    return torch.optim.AdamW(groups,weight_decay=.04),sum(p.numel() for p in trainable)


def loss_fn(residual,offset,target,group,known):
    pred=offset+residual
    err=F.smooth_l1_loss(pred,target,reduction="none",beta=.12)*known
    penalties=[]
    for ix in group:
        valid=known[ix]
        w=valid.sum(0).clamp_min(1)
        loss=err[ix].sum()/valid.sum().clamp_min(1)
        u,v=pred[ix],target[ix]
        u=(u-(u*valid).sum(0)/w)*valid
        v=(v-(v*valid).sum(0)/w)*valid
        cov=(u*v).sum(0)
        scale=((u.square().sum(0)+.002)*(v.square().sum(0)+.002)).sqrt()
        good=(w>=6)&(scale>.005)
        correlation=(cov/scale*good).sum()/good.sum().clamp_min(1)
        penalties.append(loss-.025*correlation)
    return torch.stack(penalties).mean()+.04*residual.square().mean()


def neural(fold,bank,mode,seed,variant,cfg,anchor,truth=None,budget=None,keep=None):
    policy,drop=NEURAL[variant]
    device=bank.device
    seed_everything(seed,cfg["threads"])
    net=bank.net(mode,seed)
    head=MetaboliteHead(net.width,net.rank,int(fold.support.sum()),drop).to(device)
    with torch.no_grad():
        head.shared[-1].weight.zero_()
        head.shared[-1].bias.zero_()
        head.local.zero_()
    opt,trainable=parameters(net,head,policy,cfg["adaptation_lr"])
    curve=[]
    best,best_epoch=-float("inf"),0
    value,head_state,model_state=None,None,None
    epochs=budget or cfg["adaptation_epochs"]
    sched=schedule(opt,cfg["adaptation_epochs"],5)
    y=torch.as_tensor(np.nan_to_num(fold.relative,nan=0),device=device)
    known=torch.as_tensor(np.isfinite(fold.relative),device=device)
    offset=torch.as_tensor(fold.offset,device=device)
    if variant in DIRECT:
        offset=torch.full_like(offset,.5)
    groups=[np.flatnonzero(fold.group==study) for study in fold.train_studies]
    supported=np.flatnonzero(fold.support)
    assay_index=torch.as_tensor(supported,device=device)
    if policy=="frozen":
        z,a=bank.frozen(mode,seed)
        train=[z[fold.fit],a[fold.fit]]
        query=[z[fold.query],a[fold.query]]
    elif policy=="partial":
        net.eval()
        with torch.no_grad():
            train=net.prefix(bank.x[fold.fit],bank.seen[fold.fit],-1)
            query=net.prefix(bank.x[fold.query],bank.seen[fold.query],-1)
    else:
        train=[bank.x[fold.fit],bank.seen[fold.fit]]
        query=[bank.x[fold.query],bank.seen[fold.query]]

    center,scale=None,None
    if variant.startswith("normalized_"):
        target_features=train[1].index_select(1,assay_index)
        center=target_features.mean(0)
        scale=target_features.std(0,unbiased=False).clamp_min(.0003)

    def correction(pair):
        if policy=="frozen":
            z,a=pair
        elif policy=="partial":
            z,a=net.adapt_cached(*pair)
        else:
            z,a=net.metabolite_features(*pair)
        assays=a.index_select(1,assay_index)
        if center is not None:
            assays=((assays-center)/scale).clamp(-5,5)
        return head(z,assays)-.5

    start=perf_counter()
    for epoch in range(1,epochs+1):
        head.train()
        net.train(policy!="frozen")
        opt.zero_grad(set_to_none=True)
        residual=correction(train)
        loss=loss_fn(residual,offset,y,groups,known)
        loss.backward()
        active=[p for pg in opt.param_groups for p in pg["params"]]
        norm=torch.nn.utils.clip_grad_norm_(active,3.).detach()
        opt.step()
        sched.step()
        stats={"epoch":epoch,"loss":float(loss.detach()),"gradient_norm":float(norm),
               "trainable_encoder_parameters":trainable,"seconds":perf_counter()-start}
        if not np.isfinite(stats["loss"]+stats["gradient_norm"]):
            failing=[k for k,p in list(net.named_parameters())+list(head.named_parameters())
                     if p.grad is not None and not bool(p.grad.isfinite().all())]
            raise ValueError(f"Nonfinite {mode}/{variant} epoch {epoch}: {stats}; gradients={failing}")
        if truth is not None:
            head.eval()
            net.eval()
            with torch.no_grad():
                delta=correction(query).cpu().numpy()
            estimate=(.5+delta) if variant in DIRECT else (anchor[:,supported]+.35*delta)
            score=float(np.nanmedian(rank_skill(truth[:,supported],estimate)))
            stats["dev_spearman"]=score
            if score>best+.0002:
                best,best_epoch,value=score,epoch,delta
            if epoch>=cfg["adaptation_min_epochs"] and epoch-best_epoch>=cfg["adaptation_patience"]:
                curve.append(stats)
                break
        curve.append(stats)
    if truth is None:
        net.eval()
        head.eval()
        with torch.no_grad():
            value=correction(query).cpu().numpy()
        if keep:
            head_state=snapshot(head)
            model_state=snapshot(net) if policy!="frozen" else None
            atomic_save({"head":head_state,"encoder":model_state,"pretrained_sha256":bank.checksums[f"{mode}-{bank.width}-{seed}"],
                         "support":torch.from_numpy(fold.support),"policy":policy,"setting":variant,
                         "epochs":len(curve),"seed":seed,"graph":mode,"width":net.width,"rank":net.rank,
                         "local_center":center.cpu() if center is not None else None,
                         "local_scale":scale.cpu() if scale is not None else None},keep)
        best_epoch=epochs
    out=np.zeros_like(fold.base)
    out[:,supported]=value
    if not np.isfinite(out).all() or not np.isfinite(curve[-1]["loss"]):
        raise ValueError("Invalid downstream head")
    return out,best_epoch,curve


def mixed_kernel(fold,bank,mode,seed,fraction):
    """Blend an RNA feature kernel with global and metabolite-addressed frozen features."""
    if not fraction:
        return fold.anchor(16.)
    h,local=bank.frozen(mode,seed)
    z,q=standardize(h[fold.fit].cpu().numpy(),h[fold.query].cpu().numpy())
    x,query=fold.rna
    kr=x@x.T/x.shape[1]
    qr=query@x.T/x.shape[1]
    kz=z@z.T/z.shape[1]
    qz=q@z.T/z.shape[1]
    sx=local[fold.fit].cpu().numpy()
    sq=local[fold.query].cpu().numpy()
    centers=sx.mean(0)
    scales=sx.std(0).clip(.003)
    sx,sq=((a-centers)/scales for a in (sx,sq))
    result=fold.base.copy()
    for j in np.flatnonzero(fold.support):
        y=fold.y[:,j]
        use=np.isfinite(y)
        left=sx[use,j].clip(-6,6)
        right=sq[:,j].clip(-6,6)
        local_gram=left@left.T/left.shape[1]
        local_cross=right@left.T/left.shape[1]
        gram=(kr+fraction*.65*kz)[np.ix_(use,use)]+fraction*.35*local_gram
        cross=(qr+fraction*.65*qz)[:,use]+fraction*.35*local_cross
        location=gram.mean(0)
        centered=gram-location[:,None]-location[None,:]+location.mean()
        adjusted=cross-cross.mean(1,keepdims=True)-location+location.mean()
        mean=y[use].mean()
        coef=solve(centered.astype(np.float64)+(16./len(use))*np.eye(len(gram)),y[use]-mean,assume_a="pos")
        result[:,j]=adjusted@coef+mean
    return result


def macro(truth,p,support):
    return float(np.nanmedian(rank_skill(truth[:,support],p[:,support])))


def develop(data,bank,registry,cfg,output,args):
    output.mkdir(parents=True,exist_ok=False)
    seed=cfg["seed"]
    settings_rows,curves,locks=[],[],[]
    for held in STUDIES:
        dev=[c for c in STUDIES if c!=held]
        by=defaultdict(list)
        anchor_scores=defaultdict(list)
        for valid in dev:
            fold=Fold(data,[c for c in dev if c!=valid],[valid],registry)
            truth=data.measured(valid)
            supports=fold.support
            anchors={a:fold.anchor(a) for a in ALPHAS}
            for a in ALPHAS:
                value=macro(truth,anchors[a],supports)
                anchor_scores[a].append(value)
                settings_rows.append({"held":held,"validation":valid,"mode":"ridge","variant":"ridge",
                                      "strength":a,"anchor":a,"median_spearman":value})
            for mode in MODES:
                variants=("frozen_low","frozen_high","partial","full","direct") if args.include_full else ("frozen_low","frozen_high","partial","direct")
                for variant in variants:
                    z,epoch,curve=neural(fold,bank,mode,seed,variant,cfg,anchors[16.],truth)
                    curves.extend({"held":held,"validation":valid,"mode":mode,"variant":variant,**row} for row in curve)
                    for a in ALPHAS:
                        for weight in cfg["elastic_weights"]:
                            score=macro(truth,anchors[a]+weight*z,supports)
                            by[mode,variant,a,weight].append((score,epoch))
                            settings_rows.append({"held":held,"validation":valid,"mode":mode,"variant":variant,
                                             "strength":weight,"anchor":a,"median_spearman":score,"head_epoch":epoch})
                    if variant=="direct":
                        standalone=macro(truth,.5+z,supports)
                        by[mode,variant,0.,1.].append((standalone,epoch))
                        settings_rows.append({"held":held,"validation":valid,"mode":mode,"variant":variant,
                                              "strength":1.,"anchor":0.,"median_spearman":standalone,"head_epoch":epoch})
                for amount in (.12,.35,.75):
                    kernel=mixed_kernel(fold,bank,mode,seed,amount)
                    score=macro(truth,kernel,supports)
                    by[mode,"kernel",16.,amount].append((score,0))
                    settings_rows.append({"held":held,"validation":valid,"mode":mode,"variant":"kernel",
                                          "strength":amount,"anchor":16.,"median_spearman":score})
            print("Development",held,valid,"complete",flush=True)
            pd.DataFrame(curves).to_csv(output/"learning.csv",index=False)
            pd.DataFrame(settings_rows).to_csv(output/"development.csv",index=False)
        anchor=max(ALPHAS,key=lambda x:np.mean(anchor_scores[x]))
        options={}
        for mode in MODES:
            def winner(x):
                (m,v,a,s),rows=x
                return {"mode":m,"variant":v,"anchor":a,"weight":s,
                        "selection":float(np.mean([d[0] for d in rows])),
                        "epochs":int(np.median([r[1] for r in rows]))}
            plans=[winner(x) for x in by.items() if x[0][0]==mode]
            full=max(plans,key=lambda z:z["selection"])
            structure=max((p for p in plans if p["anchor"]!=0 and p["weight"]>0),key=lambda z:z["selection"])
            deep=max((p for p in plans if p["anchor"]==0),key=lambda z:z["selection"])
            options[mode]={"primary":full,"nonzero_transfer":structure,"standalone":deep,
                           "per_regime":{variant:max((p for p in plans if p["variant"]==variant),
                                        key=lambda z:z["selection"]) for variant in sorted({p["variant"] for p in plans})}}
        locks.append({"held":held,"ridge_strength":anchor,"ridge_development":float(np.mean(anchor_scores[anchor])),
                      "models":options})
        json_file(output/"selection.json",locks)
    json_file(output/"run.json",{"graph_sha256":bank.graph_hash,"training_rna_sha256":bank.rna_hash,
              "checkpoint_sha256":bank.checksums,"width":bank.width,"development_seed":seed,
              "source_inventory_sha256":file_digest(data.path/"inventory.json"),
              "config_sha256":file_digest(args.config),"device":bank.device})


def cli():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("develop","evaluate"))
    p.add_argument("--root",type=Path,default=Path("artifacts/metabolic-v3-training"))
    p.add_argument("--data",type=Path,default=Path("data/v3/processed"))
    p.add_argument("--config",type=Path,default=Path("configs/metabolic_v3_training.json"))
    p.add_argument("--width",type=int,default=128)
    p.add_argument("--device",default="auto")
    p.add_argument("--selection",type=Path)
    p.add_argument("--refinement",type=Path)
    p.add_argument("--refinement-config",type=Path,default=Path("configs/metabolic_v3_refinement.json"))
    p.add_argument("--decoder-selection",type=Path)
    p.add_argument("--decoder-config",type=Path,default=Path("configs/metabolic_v3_decoder_search.json"))
    p.add_argument("--local-selection",type=Path)
    p.add_argument("--local-config",type=Path,default=Path("configs/metabolic_v3_local_prior.json"))
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--include-full",action=argparse.BooleanOptionalAction,default=True)
    a=p.parse_args()
    cfg=json.loads(a.config.read_text())
    dev=resolve_device(a.device)
    data=Data(a.data)
    bank=Bank(data,a.root,dev,a.width)
    registry=json.loads(Path("configs/research_registry.json").read_text())
    if a.action=="develop":
        develop(data,bank,registry,cfg,a.output,a)
    else:
        from metacompass.v3_evaluation import evaluate
        evaluate(data,bank,registry,cfg,a)


if __name__=="__main__":
    cli()
