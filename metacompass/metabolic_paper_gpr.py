"""Train fit-only kernel choices and serialize an inductive predictor without training rows."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path

import numpy as np
from scipy.linalg import solve
from threadpoolctl import threadpool_limits

from data_pipeline.download import file_digest
from metacompass.metabolic_formal_residual import choose_ridge, grouped_splits, scale, transform
from metacompass.metabolic_gpr_v2 import competitors, configurations, choose, tuning_array, loci
from metacompass.v5_data import rank_expression
from metacompass.v6_baselines import _source_weights
from metacompass.v71_data import json_write


def estimate_choices(x,y,donors,records,genes,recipes,degree,mode_names):
    scores=defaultdict(list)
    eligible=np.array([len(r["direct"])>=2 for r in records])
    if eligible.any():
        for tr,val in grouped_splits(donors,"gpr-v2-train-only/3019"):
            yy=y[tr]
            norm=scale(yy,False)
            view,a=choose_ridge(x[tr],yy,donors[tr],False)[0]
            _, paths=competitors(x[tr],x[val],transform(yy,norm,False),donors[tr],view,a,
                                 records,genes,recipes,degree,3019)
            for name in mode_names:
                support=np.ones(len(eligible),bool) if name=="v1_pathway" else eligible
                scores[name].append(tuning_array(transform(y[val],norm,False),paths[name],support))
    selected={k:choose(scores[k],k=="adaptive") if k in scores else 0 for k in mode_names}
    return selected


def load_prior(prior,ref):
    plan=json.loads(prior.read_text())
    if list(ref["genes"])!=plan["gene_axis"] or list(ref["targets"])!=plan["target_axis"]:
        raise ValueError("The native GPR plan does not match ordered genes and exact chemical targets")
    if not all(plan["target_axis"]) or len(plan["targets"])!=len(plan["target_axis"]):
        raise ValueError("Incomplete frozen target plan")
    return plan


def native_prior(ref,q,prior, *, names=("v1_pathway","hierarchical","adaptive","reaction_features")):
    plan=load_prior(prior,ref)
    records,genes,recipes=plan["targets"],plan["gene_axis"],plan["gpr_trees"]
    degree={int(k):v for k,v in plan["degree"].items()}
    x,y,d=ref["x"],ref["y"],ref["donor"]
    picked=estimate_choices(x,y,d,records,genes,recipes,degree,names)
    view,alpha=choose_ridge(x,y,d,False)[0]
    norm=scale(y,False)
    _, fit=competitors(x,q["x"],transform(y,norm,False),d,view,alpha,records,genes,recipes,degree,3019)
    outs={}
    for method in names:
        choice=picked[method]
        values=fit[method][choice] if np.isscalar(choice) else fit[method][choice,:,np.arange(len(choice))].T
        outs[method]=values*norm[1]+norm[0]
    return outs


def fit_transform(x, view):
    z=rank_expression(x)[0] if view=="rank" else x
    available=np.isfinite(z).sum(0)>=.60*len(z)
    means=np.nanmean(z[:,available],axis=0,dtype=np.float64)
    scale_=np.nanstd(z[:,available],axis=0,dtype=np.float64)
    varying=scale_>1e-4
    keep=np.flatnonzero(available)[varying]
    if not len(keep):
        raise ValueError("No usable genes after frozen training preprocessing")
    mean,sd=means[varying],scale_[varying]
    raw=np.nan_to_num((z[:,keep]-mean)/sd,nan=0).clip(-6,6).astype(np.float32)
    return raw,keep,mean,sd


def coef_fit(a,y,d,alpha,features_by_term,weights):
    n=len(y)
    groups=[(np.arange(a.shape[1]),1./a.shape[1])]
    groups += [(np.asarray(c), weight/len(c)) for c,weight in zip(features_by_term,weights,strict=True)
               if weight and len(c)>0]
    gram=sum(a[:,cols]@a[:,cols].T*factor for cols,factor in groups).astype(float)
    donor_weights=_source_weights(np.repeat("source",n),d)
    gram.flat[::n+1] += alpha/donor_weights
    sol=solve(gram,np.column_stack([y,np.ones(n)]),assume_a="pos",check_finite=False)
    b=sol[:,0].sum()/sol[:,1].sum()
    dual=sol[:,0]-b*sol[:,1]
    coefficients=np.zeros(a.shape[1],dtype=float)
    for cols,w in groups:
        coefficients[cols]+=w*(a[:,cols].T@dual)
    return coefficients,b


def freeze(ref,prior,out):
    plan=load_prior(prior,ref)
    x,y,d=ref["x"],ref["y"],ref["donor"]
    names=("v1_pathway","hierarchical","adaptive")
    selected=estimate_choices(x,y,d,plan["targets"],plan["gene_axis"],plan["gpr_trees"],
        {int(k):v for k,v in plan["degree"].items()},names)
    (view,alpha),_=choose_ridge(x,y,d,False)
    a,axis,mu,sigma=fit_transform(x,view)
    local=loci(plan["targets"],axis)
    target_mu,target_sigma=scale(y,False)
    transformed=transform(y,(target_mu,target_sigma),False)
    cols, methods, coef, offsets = [],("ridge",*names),[],[]
    for j in range(len(ref["targets"])):
        mask=np.isfinite(transformed[:,j])
        if len(set(d[mask]))<8:
            continue
        cols.append(j)
        for name in methods:
            opts=selected.get(name,0)
            option=opts if np.isscalar(opts) else opts[j]
            neighborhood=local[j]
            if name=="ridge" or len(local[j][0])<2:
                w=(0.,0.,0.)
            elif name=="v1_pathway":
                w=(0.,0.,configurations()[name][option][0])
            else:
                w=configurations()[name][option]
            c,b=coef_fit(a[mask],transformed[mask,j],d[mask],alpha,neighborhood,w)
            coef.append(c*target_sigma[j])
            offsets.append(b*target_sigma[j]+target_mu[j])
    if not cols:
        raise ValueError("No prediction targets meet the donor floor")
    np.savez_compressed(out,methods=np.array(methods),all_genes=ref["genes"],fitting_donors=np.unique(d),
        view=np.array(view),axis=axis,mean=mu,sd=sigma,units=ref["rna_units"],
        targets=ref["targets"][cols], assay_units=ref["assay_units"],
        coef=np.asarray(coef).reshape(len(cols),len(methods),len(axis)),
        offsets=np.asarray(offsets).reshape(len(cols),len(methods)))
    return {"sha256":file_digest(out),"training_donors":len(set(d)),"targets":len(cols),
            "weights_selected_using_fit_only":True,"source_sha256":file_digest(Path(__file__))}


def predict_frozen(model,q):
    with np.load(model,allow_pickle=False) as f:
        if set(f["fitting_donors"]) & set(q["donor"]):
            raise ValueError("A frozen model fitting donor occurs in query")
        if not np.array_equal(f["all_genes"],q["genes"]) or str(f["units"])!=str(q["rna_units"]):
            raise ValueError("Frozen inference requires original feature axis and units")
        raw=q["x"]
        if str(f["view"])=="rank":
            raw=rank_expression(raw)[0]
        z=np.nan_to_num((raw[:,f["axis"]]-f["mean"])/f["sd"],nan=0).clip(-6,6).astype(np.float32)
        scores=np.einsum("rg,tmg->rtm",z,f["coef"])+f["offsets"]
        return {str(key):scores[:,:,k] for k,key in enumerate(f["methods"])},f["targets"]


def fit_only_witness(release,scope,mapping,gem,out):
    """Exercise serialization and strict prediction on one fitting-only SKCM fold."""
    from metacompass.metabolic_gpr_v2 import rules_for
    from metacompass.metabolic_paper_evaluate import exact_roles, ridge_predict, score
    from metacompass.metabolic_published_protocol import protocol, read_mapping

    meta=read_mapping(mapping,scope)
    registry=gem/"processed/network_registry.json"
    if file_digest(registry)!=meta["registry_sha256"]:
        raise ValueError("The source GPR trees differ from their frozen chemical map")
    _,panels,folds=protocol(release,scope)
    panel=next(p for p in panels if p.name=="PDC000740_HILIC_Negative")
    select=folds[0][panel.fit_rows]
    refs=meta["panels"][panel.name]
    # Internal assay coordinates are deliberately not certified external chemical identities.
    targets=[f"{panel.name}:{i}" for i in panel.targets]
    axis=np.array(meta["gene_axis"])
    extra={"genes":axis,"rna_units":np.array("v1.2 frozen scale")}
    ref=extra|{"x":panel.x_fit[~select],"y":panel.y_fit[~select],"donor":panel.fit_donors[~select],
               "sample":panel.fit_rows[~select].astype(str),"targets":np.array(targets),
               "assay_units":np.array("v1.2 assay units")}
    q=extra|{"x":panel.x_fit[select],"donor":panel.fit_donors[select],
             "sample":panel.fit_rows[select].astype(str),"study":np.repeat("CPTAC-SKCM",select.sum())}
    exact_roles(ref["donor"],[],q["donor"])
    out.mkdir(parents=True,exist_ok=False)
    prior=out/"training-prior.json"
    json_write(prior,{"target_axis":targets,"gene_axis":axis.tolist(),"targets":refs,
               "gpr_trees":rules_for(meta,json.loads(registry.read_text()))[panel.name],"degree":meta["gene_degree"]})
    model=out/"model.npz"
    seal=freeze(ref,prior,model)
    pred,target_axis=predict_frozen(model,q)
    target_lookup={k:i for i,k in enumerate(targets)}
    cols=[target_lookup[t] for t in target_axis]
    ridge,_=ridge_predict(ref,q)
    error=float(np.max(np.abs(ridge[:,cols]-pred["ridge"])))
    if not np.allclose(ridge[:,cols],pred["ridge"],rtol=2e-6,atol=5e-5):
        raise ValueError(f"Frozen Ridge does not reproduce its direct fitted predictor: {error}")
    shared={k:q[k] for k in ("donor","sample","study")}|{"targets":target_axis}
    results=score(shared|pred,shared|{"y":panel.y_fit[select][:,cols]},boot=128)
    json_write(out/"receipt.json",seal|{"scope":"fit-only internal serialization witness",
              "query_donors":len(set(q["donor"])),"donor_overlap":0,"protected_labels_read":0,
              "ridge_direct_max_absolute_error":error,"external_transfer_eligible":False,
              "methods":list(results["CPTAC-SKCM"].get("methods",{})),
              "query_targets_with_eight_donors":results["CPTAC-SKCM"]["targets"]})


def main():
    parser=argparse.ArgumentParser(description=fit_only_witness.__doc__)
    for name in ("release","scope","mapping","gem","out"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    os.umask(0o077)
    with threadpool_limits(4):
        fit_only_witness(**vars(parser.parse_args()))


if __name__=="__main__":
    main()
