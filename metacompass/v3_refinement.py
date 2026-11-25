"""Development-only study-residualized transfer to separate assay shift from biology."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import solve

from data_pipeline.download import file_digest
from data_pipeline.metabolic_v3 import json_file
from metacompass.metabolite_benchmark import Data, STUDIES, standardize
from metacompass.v3_adaptation import Bank, Fold, macro
from metacompass.v3_pretraining import MODES


def center_groups(x, groups, studies):
    values=x.copy()
    for study in studies:
        subset=groups==study
        values[subset]-=values[subset].mean(0)
    return values


def assay_neighborhoods(bank, mode):
    """Trace assay species through reaction ports to their expressed GPR leaves."""
    key=("assay_neighborhoods",mode)
    if key in bank.cached:
        return bank.cached[key]
    graph=bank.graphs["real"] if mode=="generic" else bank.graphs[mode]
    species_to_reactions=defaultdict(set)
    for r,s,_,_ in graph["edges"]:
        species_to_reactions[s].add(r)
    genes=defaultdict(set)
    for g,r in graph["gene_links"]:
        genes[r].add(g)
    result=defaultdict(Counter)
    for a,s in graph["assay_links"]:
        for reaction in species_to_reactions[s]:
            for gene in genes[reaction]:
                result[a][gene]+=1
    ranked={a:np.asarray(sorted(c,key=lambda g:(-c[g],g))[:48],dtype=int)
            for a,c in result.items() if len(c)>=2}
    if mode=="generic":
        rng=np.random.default_rng(917)
        width=len(graph["axis"]["genes"])
        ranked={a:rng.choice(width,len(c),replace=False) for a,c in ranked.items()}
    bank.cached[key]=ranked
    return ranked


def centered_kernel(fold,bank,mode,seed,graph_weight,alpha,*,local_prior=False):
    """Use fitting-study covariance; query cohorts never define a location or scale."""
    a,b=fold.rna
    x=center_groups(a,fold.group,fold.train_studies)
    kr=x@x.T/x.shape[1]
    qr=b@x.T/x.shape[1]
    local=None
    if graph_weight:
        z,m=bank.frozen(mode,seed)
        g,q=standardize(z[fold.fit].cpu().numpy(),z[fold.query].cpu().numpy())
        g=center_groups(g,fold.group,fold.train_studies)
        kr+=graph_weight*.55*(g@g.T/g.shape[1])
        qr+=graph_weight*.55*(q@g.T/g.shape[1])
        u,v=m[fold.fit].cpu().numpy(),m[fold.query].cpu().numpy()
        scale=u.std(0).clip(.003)
        local=center_groups(u,fold.group,fold.train_studies)/scale,(v-u.mean(0))/scale
    fields={}
    if local_prior and graph_weight:
        fields=assay_neighborhoods(bank,mode)
        zq=bank.x[fold.query].cpu().numpy()
        zt=center_groups(bank.x[fold.fit].cpu().numpy(),fold.group,fold.train_studies)
    result=fold.base.copy()
    for j in np.flatnonzero(fold.support):
        target=fold.y[:,j]
        seen=np.isfinite(target)
        present=fold.group[seen]
        _,where,counts=np.unique(present,return_inverse=True,return_counts=True)
        # Each study contributes equal mass for the analyte after its observation mask is applied.
        weight=(len(present)/(len(counts)*counts[where]))**.5
        train=kr[np.ix_(seen,seen)]
        test=qr[:,seen]
        if local is not None:
            u=local[0][seen,j].clip(-6,6)
            v=local[1][:,j].clip(-6,6)
            if j in fields:
                indexes=fields[j]
                a,b=zt[seen][:,indexes],zq[:,indexes]
                train=train+graph_weight*.30*(a@a.T/a.shape[1])
                test=test+graph_weight*.30*(b@a.T/a.shape[1])
                local_fraction=.15
            else:
                local_fraction=.45
            train=train+graph_weight*local_fraction*(u@u.T/u.shape[1])
            test=test+graph_weight*local_fraction*(v@u.T/u.shape[1])
        center=np.average(train,axis=0,weights=weight**2)
        total=np.average(center,weights=weight**2)
        train=train-center[:,None]-center[None,:]+total
        test=test-np.average(test,axis=1,weights=weight**2)[:,None]-center+total
        observed=target[seen]
        mean=np.average(observed,weights=weight**2)
        kernel=train.astype(np.float64)*weight[:,None]*weight
        dual=solve(kernel+(alpha/len(seen))*np.eye(len(present)),(observed-mean)*weight,assume_a="pos")
        result[:,j]=test@(dual*weight)+mean
    return result


def run(args):
    import torch

    torch.set_num_threads(2)
    data=Data(args.data)
    bank=Bank(data,args.root,"cpu",128)
    cfg=json.loads(args.config.read_text())
    variant="local_prior_kernel" if cfg.get("local_prior") else "centered_kernel"
    registry=json.loads(Path("configs/research_registry.json").read_text())
    args.output.mkdir(parents=True,exist_ok=False)
    rows, locks=[],[]
    for held in STUDIES:
        others=[s for s in STUDIES if s!=held]
        for val in others:
            fold=Fold(data,[n for n in others if n!=val],[val],registry)
            truth=data.measured(val)
            first,second=(fold.rna[0][fold.group==c].mean(0) for c in fold.train_studies)
            shift=float(np.sqrt(np.mean((first-second)**2)))
            for alpha in cfg["alphas"]:
                for mode in ("rna",*MODES):
                    for amount in cfg["weights"] if mode!="rna" else [0.]:
                        prediction=centered_kernel(fold,bank,mode,cfg["seed"],amount,alpha,local_prior=bool(cfg.get("local_prior")))
                        rows.append({"held":held,"validation":val,"mode":mode,"anchor":alpha,"weight":amount,
                                     "median_spearman":macro(truth,prediction,fold.support),
                                     "fit_study_mean_expression_shift_rms":shift})
            print("Study-shift development",held,val,flush=True)
        table=pd.DataFrame(rows)
        table.to_csv(args.output/"development.csv",index=False)
        select=table[table.held.eq(held)].groupby(["mode","anchor","weight"]).median_spearman.mean().reset_index()
        plan={}
        for mode in ("rna",*MODES):
            items=select[select["mode"].eq(mode)]
            best=items.loc[items.median_spearman.idxmax()]
            plan[mode]={"mode":mode,"variant":variant,"anchor":float(best.anchor),
                        "weight":float(best.weight),"selection":float(best.median_spearman),"epochs":0}
        locks.append({"held":held,"models":plan})
        json_file(args.output/"selection.json",locks)
    json_file(args.output/"run.json",{"config_sha256":file_digest(args.config),
              "graph_sha256":bank.graph_hash,"pretraining_rna_sha256":bank.rna_hash,
              "checkpoints":bank.checksums,"source_inventory_sha256":file_digest(data.path/"inventory.json")})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("artifacts/metabolic-v3-training"))
    p.add_argument("--data",type=Path,default=Path("data/v3/processed"))
    p.add_argument("--config",type=Path,default=Path("configs/metabolic_v3_refinement.json"))
    p.add_argument("--output",type=Path,required=True)
    run(p.parse_args())
