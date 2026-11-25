"""Replogle response diagnostics on the pre-existing target-disjoint split."""
import argparse
import hashlib
from pathlib import Path

import numpy as np

from metacompass.v71_data import json_write
from metacompass.v71_network import load_graph
from metacompass.v8_perturb import coexpression_reference, scalar_metrics


def mean_response(y):
    return np.nansum(y,axis=0)/np.isfinite(y).sum(0).clip(1)


def diagnostics(conditions,rna,gem):
    with np.load(conditions,allow_pickle=False) as source:
        data={k:source[k] for k in source.files}
    axis,targets=data["vocabulary"].tolist(),data["target"]
    fit,held=np.flatnonzero(~data["held"]),np.flatnonzero(data["held"])
    if set(targets[fit])&set(targets[held]):
        raise ValueError("Replogle target overlap")
    y=data["y"]
    train_mean=mean_response(y[fit])
    baseline=np.broadcast_to(train_mean,y[held].shape)
    yheld=y[held]
    norm=lambda x:x/np.maximum(1e-6,np.linalg.norm(x,axis=1,keepdims=True))
    expr=norm(coexpression_reference(rna,axis)[targets])
    network=load_graph(gem).physical
    members=(network.module_reaction.sign()@network.gene_reaction.T.sign()).T.tocsr()
    lookup={g:i for i,g in enumerate(network.genes)}
    for_perturb=np.array([lookup.get(axis[i],-1) for i in targets])
    has_gem=for_perturb>=0
    pathways=np.zeros((len(targets),len(network.modules)),np.float32)
    pathways[has_gem]=(members[for_perturb[has_gem]].toarray()>0).astype(np.float32)
    co=expr@expr.T
    bio=norm(pathways)@norm(pathways).T
    similarity=co+.5*bio
    inner=np.array([hashlib.sha256(f"replogle-inner/{axis[targets[i]]}".encode()).digest()[0]<51 for i in fit])

    def predict(f,q,k,weight):
        mu=mean_response(y[f])
        truth=np.nan_to_num(y[f]-mu,nan=0.)
        if weight==0:
            return np.broadcast_to(mu,(len(q),len(mu)))
        sim=similarity[np.ix_(q,f)]
        idx=np.argpartition(-sim,k-1,axis=1)[:,:k]
        top=np.take_along_axis(sim,idx,axis=1)
        local=np.exp(4*(top-top.max(1,keepdims=True)))
        local/=local.sum(1,keepdims=True)
        return mu[None]+weight*(truth[idx]*local[...,None]).sum(1)

    options=[(0.,8),(.10,8),(.25,8),(.50,8),(.10,32),(.25,32),(.50,32)]
    comparisons=[]
    for weight,k in options:
        pred=predict(fit[~inner],fit[inner],k,weight)
        comparisons.append({"weight":weight,"k":k,**scalar_metrics(pred,y[fit[inner]])})
    chosen=min(comparisons,key=lambda trial:trial["rmse"])
    p=predict(fit,held,chosen["k"],chosen["weight"])
    loss_delta=np.nanmean(np.square(p-yheld)-np.square(baseline-yheld),axis=1)
    rng=np.random.default_rng(141)
    draw=rng.choice(loss_delta,(1000,len(loss_delta)),replace=True).mean(1)
    strata={}
    counts=data["cells"][held,0]
    for label,mask in (("under_100_cells",counts<100),("at_least_100_cells",counts>=100),
                       ("mapped_gem",has_gem[held]),("other_targets",~has_gem[held])):
        strata[label]={"conditions":int(mask.sum()),"median_cells":float(np.median(counts[mask])),
                       "training_mean":scalar_metrics(baseline[mask],yheld[mask]),
                       "nested_neighbors":scalar_metrics(p[mask],yheld[mask])}
    zero=scalar_metrics(np.zeros_like(yheld),yheld)
    basic=scalar_metrics(baseline,yheld)
    return {"fitting_targets":len(fit),"held_targets":len(held),"matching_control_contexts":len(data["base"]),
            "held_median_perturbed_cells":float(np.median(counts)),"masked_direct_cis_scored_pairs":int(np.isnan(yheld).sum()),
            "mean_relative_mse_reduction_over_zero":1-(basic["rmse"]/zero["rmse"])**2,
            "zero":zero,"training_mean":basic,"training_only_selection":comparisons,
            "held_neighbors":scalar_metrics(p,yheld),"selected":chosen,
            "neighbors_minus_mean_MSE_95":np.quantile(draw,[.025,.975]).tolist(),"strata":strata}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("conditions","rna","gem","out"):
        p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args()
    json_write(a.out,diagnostics(a.conditions,a.rna,a.gem))

if __name__=="__main__":
    main()
