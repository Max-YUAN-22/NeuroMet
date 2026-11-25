"""Nested-cohort clinical residual adaptation with frozen native protein representations."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.linalg import solve
from scipy.special import expit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from data_pipeline.compass_cohorts import binary_metrics
from data_pipeline.download import file_digest
from metacompass.architecture_clinical import MatchedReadout, make_feature_bank
from metacompass.architecture_evaluation import apply_projection, gene_basis
from metacompass.clinical_comparators import select_linear
from metacompass.clinical_optimization import inner_split
from metacompass.protein import seed_everything, write_json
from metacompass.sprint_evaluation import select_local, trained_models
from metacompass.sprint_tcga import projection
from metacompass.sprint_trans import predict
from metacompass.structured_clinical import bootstrap_counts, bootstrap_scores
from metacompass.training_runtime import atomic_save
from models.compass_adapter import resolve_device


VALID_ROUTES = ("raw","projected","distilled","fusion","conditioned")
RIDGE = (.5,2.,8.)
GAIN = (.75,2.,4.)


def group_weights(groups, balanced):
    if not balanced:
        return np.ones(len(groups))
    _,ix,n=np.unique(groups,return_inverse=True,return_counts=True)
    return len(groups)/(len(n)*n[ix])


def calibrator(scores, labels, groups, fit, query, choice, seed):
    if np.any(fit & query):
        raise ValueError("Clinical calibration query overlaps training patients")
    c,balanced=choice
    scaler=StandardScaler().fit(scores[fit])
    model=LogisticRegression(C=c,max_iter=1000,random_state=seed)
    model.fit(scaler.transform(scores[fit]),labels[fit],sample_weight=group_weights(groups[fit],balanced))
    record={"mean":torch.from_numpy(scaler.mean_),"scale":torch.from_numpy(scaler.scale_),
            "coef":torch.from_numpy(model.coef_),"intercept":torch.from_numpy(model.intercept_)}
    return model.decision_function(scaler.transform(scores[query])),record


def oof(scores,labels,groups,fit,choice,seed):
    output=np.full(len(labels),np.nan)
    for cohort in np.unique(groups[fit]):
        target=fit & (groups==cohort)
        output[target]=calibrator(scores,labels,groups,fit & ~target,target,choice,seed)[0]
    return output[fit]


def normalize_kernel(tokens,device):
    # Each feature is normalized from one patient only. The Gram matrix is label-free.
    v=tokens.flatten(1).to(device)
    v=torch.nn.functional.normalize(v,dim=1)
    return (v@v.T).cpu().numpy().astype(np.float64)


def kernel_residual(kernel, target, weights, fit, query, regularization):
    """Centered RKHS projection fit only to cohort-cross-fitted immune residuals."""
    x=kernel[np.ix_(fit,fit)]
    z=kernel[np.ix_(query,fit)]
    row=x.mean(0)
    center=x-row[:,None]-row[None,:]+row.mean()
    cross=z-z.mean(1,keepdims=True)-row+row.mean()
    s=weights**.5
    gram=center*s*s[:,None]
    dual=solve(gram+regularization*np.eye(len(s)),s*target,assume_a="pos")*s
    return cross@dual,{"dual":torch.from_numpy(dual),"fit_index":torch.from_numpy(np.flatnonzero(fit)),
                        "fit_kernel_column_mean":torch.from_numpy(row),"fit_kernel_mean":float(row.mean())}


def performance(labels,predictions):
    d=binary_metrics(labels,expit(predictions))
    return .5*(d["auroc"]+d["auprc_average_precision"])


def inner_blocks(groups, outer_fit):
    blocks=[]
    for g in sorted(set(groups[outer_fit])):
        val=(groups==g)&outer_fit
        blocks.append((outer_fit&~val,val))
    return blocks


def select_base(scores,labels,groups,fit,cfg):
    blocks=inner_blocks(groups,fit)
    rows=[]
    for balance in (True,False):
        for c in (.03,.1,.3,1.):
            setting=(c,balance)
            values=[performance(labels[v],calibrator(scores,labels,groups,t,v,setting,cfg["seed"])[0])
                    for t,v in blocks]
            rows.append({"c":c,"balanced":balance,"selection":float(np.mean(values))})
    best=max(rows,key=lambda r:r["selection"])
    return (best["c"],best["balanced"]),blocks,rows


def head_search(kernels,allowed,scores,labels,groups,fit,test,base_choice,blocks,base_test,cfg):
    inner=[]
    for t,v in blocks:
        baseline,_=calibrator(scores,labels,groups,t,v,base_choice,cfg["seed"])
        target=labels[t]-expit(oof(scores,labels,groups,t,base_choice,cfg["seed"]))
        inner.append((t,v,baseline,target))
    baseline=float(np.mean([performance(labels[v],b) for _,v,b,_ in inner]))
    rows=[{"route":"none","lambda":0.,"gain":0.,"selection":baseline}]
    for name in allowed:
        for strength in RIDGE:
            responses=[]
            for t,v,b,y in inner:
                value,_=kernel_residual(kernels[name],y,group_weights(groups[t],True),t,v,strength)
                responses.append((labels[v],b,value))
            for amount in GAIN:
                macro=float(np.mean([performance(yy,p+amount*d) for yy,p,d in responses]))
                rows.append({"route":name,"lambda":strength,"gain":amount,"selection":macro})
    selected=max(rows,key=lambda r:r["selection"])
    if not selected["gain"]:
        return base_test,selected,rows,{}
    delta,saved=kernel_residual(kernels[selected["route"]],labels[fit]-expit(
        oof(scores,labels,groups,fit,base_choice,cfg["seed"])),group_weights(groups[fit],True),
        fit,test,selected["lambda"])
    return base_test+selected["gain"]*delta,selected,rows,saved


def historical_predictions(bank, scores, test, held, history, chosen, device):
    result={}
    base=history[held]["immune"]
    p=(scores[test]-base["center"].numpy())/base["scale"].numpy()
    offset=torch.as_tensor((p@base["coef"].numpy().T).ravel()+float(base["intercept"].item()),dtype=torch.float32)
    for seed in (3019,7133):
        key=f"pr12/historical_paired_{seed}"
        for family, route in (("historical",chosen[(held,key)]), ("historical_projected","projected")):
            values,_=bank[key,route]
            state=history[held][key+"/"+route]
            raw=apply_projection(values[test],state["projection"],16)
            token=((raw-state["center"])/state["scale"]).to(device)
            model=MatchedReadout(16,32,token.shape[1]).to(device)
            model.load_state_dict(state["head"])
            with torch.no_grad():
                output=model(offset.to(device),token).cpu().numpy()
            result[f"{family}_{seed}"]=expit(output)
    return result


def provider(reference,search,cfg,legacy,*,old):
    result=trained_models(search,old)
    runs=json.loads((reference/"model_runs.json").read_text())
    for seed in (3019,7133):
        key=f"historical_paired_{seed}"
        path=reference/f"{key}.pt"
        result.append({"settings":{**cfg["default"],"family":"historical","foundation":"frozen"},
            "source":"pr12","supervision":"paired","seed":seed,"id":key,"path":path,"sha256":runs[key]["sha256"]})
    return result


def auxiliary_bank(primary,storage,masks,*,root,config,seed):
    trans,tm=select_local(root/"trans-pdac",root/"trans-pdac-refined","trans.pt",config)
    tcga,cm=select_local(root/"tcga/pdac",root/"tcga-refined/pdac","transfer.pt",config)
    if storage["meta"]["sources"]!=tm["sources"] or storage["meta"]["sources"]!=cm["sources"]:
        raise ValueError("Clinical protein transfer mismatches the declared CPTAC sources")
    basis=gene_basis(masks[-1],8,seed)
    result={"sparse":[],"tcga":[],"program":[]}
    for d in primary.values():
        sparse=predict(d["x"].numpy(),trans["index"].numpy(),trans["coef"].numpy())
        f=projection(d,storage,tcga["basis"])[:,:tcga["selected"]["components"]]
        y=torch.from_numpy(f@tcga["coef"].numpy())
        result["sparse"].append(torch.einsum("bg,pgc->bpc",torch.from_numpy(sparse),basis))
        result["tcga"].append(torch.einsum("bg,pgc->bpc",y[:,:-7],basis))
        result["program"].append(y[:,-7:,None])
    return {("auxiliary",k):(torch.cat(v),{"source":"cptac_transfer"}) for k,v in result.items()}, {
        "sparse_sha256":tm["checkpoint_sha256"],"tcga_sha256":cm["checkpoint_sha256"]}


def run(root,foundation,reference,search,old,output,config,device):
    from functools import partial

    output.mkdir(parents=True,exist_ok=False)
    clinical_config = root/"configs/structured_clinical.json"
    cfg=json.loads(clinical_config.read_text())|json.loads(config.read_text())
    cfg.update(search_sha256=file_digest(config),default={"width":128,"layers":2,"dropout":.1})
    device=resolve_device(device)
    seed_everything(cfg["seed"],cfg["threads"])
    bank,scores,groups,labels,metadata=make_feature_bank(root,foundation,reference,search,cfg,device,False,
        partial(provider,old=old),{"raw","projected","distilled","fusion","residual","program"},
        auxiliary=partial(auxiliary_bank,root=search.parent,config=config,seed=cfg["seed"]))
    history_path=root/"artifacts/architecture-optimization/clinical/heads.pt"
    history=torch.load(history_path,map_location="cpu",weights_only=True)
    history_manifest=json.loads((history_path.parent/"run.json").read_text())
    if file_digest(history_path)!=history_manifest["checkpoint_sha256"]:
        raise ValueError("Historical clinical checkpoint mismatch")
    chosen_frame=pd.read_csv(history_path.parent/"selection.csv")
    chosen={(r.cohort,r.model):r.selected_route for r in chosen_frame.itertuples(index=False)}
    original=pd.read_csv(history_path.parent/"metrics.csv")
    wide=f'sprint/student_paired_{cfg["seed"]}'
    rna=f'sprint/student_rna_{cfg["seed"]}'
    immune_kernel=normalize_kernel(torch.from_numpy(scores).float()[:,None,:],device)
    methods={}
    for model in (wide,rna):
        method={k:normalize_kernel(bank[model,k][0],device) for k in ("raw","projected","distilled")}
        method["fusion"]=.5*(method["raw"]+method["projected"])
        method["conditioned"]=method["projected"]*immune_kernel
        if model==wide:
            method.update({k:normalize_kernel(bank[model,k][0],device) for k in ("residual","program")})
            method["tcga_trans"] = .5*normalize_kernel(bank["auxiliary","tcga"][0],device) + .5*normalize_kernel(bank["auxiliary","sparse"][0],device)
            method["multi_source"] = .5*method["projected"] + .5*method["tcga_trans"]
            method["tcga_program"] = normalize_kernel(bank["auxiliary","program"][0],device)
        methods[model]=method
    points,search_rows,locks,trace,states={},[],[],[],{}
    for j,held in enumerate(cfg["primary_cohorts"]):
        test=groups==held
        fit=~test
        choice, blocks, base_search=select_base(scores,labels,groups,fit,cfg)
        for r in base_search:
            search_rows.append({"held":held,"method":"immune_grid",**r})
        base,immune=calibrator(scores,labels,groups,fit,test,choice,cfg["seed"])
        state={"immune":immune,"base_choice":list(choice)}
        matched_fit,matched_dev=inner_split(fit,labels,groups,cfg|{"seed":202411})
        s=StandardScaler().fit(scores[matched_fit])
        allx=s.transform(scores)
        model,_=select_linear(allx,labels,matched_fit,matched_dev,groups,cfg["matched_grid"],202411)
        preds={"nested_immune":expit(base),"pr14_immune":expit(model.decision_function(allx[test]))}
        route_experiments = (
            ("student_paired",wide,VALID_ROUTES),
            ("student_rna",rna,VALID_ROUTES),
            ("protein_routes",wide,(*VALID_ROUTES,"program","residual","tcga_trans","multi_source","tcga_program")),
            ("raw_paired",wide,("raw",)),
            ("raw_rna",rna,("raw",)),
            ("native_paired",wide,("projected",)),
            ("native_rna",rna,("projected",)),
            ("decoded_paired",wide,("program","residual")),
            ("fusion_paired",wide,("fusion","conditioned")),
            ("fusion_rna",rna,("fusion","conditioned")),
        )
        for label,key,route in route_experiments:
            logits,winner,rows,saved=head_search(methods[key],route,scores,labels,groups,fit,test,
                                                 choice,blocks,base,cfg)
            preds[label]=expit(logits)
            state[label]={**winner,**saved}
            locks.append({"held":held,"method":label,**winner})
            search_rows.extend({"held":held,"method":label,**row} for row in rows)
        states[held]=state
        # Model and route choices are on disk before any outer label is scored.
        pd.DataFrame(locks).to_csv(output/"locked_choices.csv",index=False)
        preds.update(historical_predictions(bank,scores,test,held,history,chosen,device))
        y=labels[test]
        for seed in (3019,7133):
            orig=original[(original.cohort==held)&(original.key==f"pr12/historical_paired_{seed}")&
                          (original.route=="dev_selected")].iloc[0]
            check=binary_metrics(y,preds[f"historical_{seed}"])
            if abs(check["auroc"]-orig.auroc)>1e-3 or abs(check["auprc_average_precision"]-orig.auprc_average_precision)>1e-3:
                raise ValueError(f"Historical strong control replay changed for {held} seed {seed}")
        weight=bootstrap_counts(y,cfg["seed"]+j,cfg["bootstrap_replicates"])
        boot={k:bootstrap_scores(y,p,weight) for k,p in preds.items()}
        metrics={k:binary_metrics(y,p) | {"brier":float(((p-y)**2).mean())} for k,p in preds.items()}
        for label, family in (("strong_history","historical"), ("strong_history_auroc","historical_projected")):
            hist_keys=[f"{family}_{seed}" for seed in (3019,7133)]
            boot[label]=np.mean([boot[k] for k in hist_keys],axis=0)
            metrics[label]={k:float(np.mean([metrics[s][k] for s in hist_keys]))
                            for k in ("auroc","auprc_average_precision","brier","n","n_positive")}
        points[held]=(metrics,boot)
        ranks = rankdata(preds["nested_immune"])
        for key, v in metrics.items():
            diagnosis = {}
            if key in preds:
                diagnosis["median_rank_shift"] = float(np.median(np.abs(rankdata(preds[key])-ranks)))
            trace.append({"held": held, "method": key, **v, **diagnosis})
        pd.DataFrame(trace).to_csv(output/"by_cohort.csv",index=False)
        print("LOCO",held,"complete",flush=True)
    pd.DataFrame(search_rows).to_csv(output/"development.csv",index=False)
    endpoints=("auroc","auprc_average_precision")
    rows=[]
    for key in next(iter(points.values()))[0]:
        point=np.array([[m[key][metric] for metric in endpoints] for m,_ in points.values()]).mean(0)
        brier=np.mean([m[key]["brier"] for m,_ in points.values()])
        draws=np.mean([boot[key] for _,boot in points.values()],axis=0)
        for control in ("strong_history","strong_history_auroc","nested_immune","pr14_immune","student_rna"):
            cmp=np.array([[m[control][v] for v in endpoints] for m,_ in points.values()]).mean(0)
            ref=np.mean([boot[control] for _,boot in points.values()],axis=0)
            lo,hi=np.quantile(draws-ref,[.025,.975],axis=0)
            rows.append({"method":key,"reference":control,"auroc":point[0],"auprc":point[1],"brier":float(brier),
                         "auroc_delta":point[0]-cmp[0],"auprc_delta":point[1]-cmp[1],
                         "auroc_lo":lo[0],"auroc_hi":hi[0],"auprc_lo":lo[1],"auprc_hi":hi[1]})
    pd.DataFrame(rows).to_csv(output/"macro.csv",index=False)
    save=output/"heads.pt"
    atomic_save(states,save)
    write_json(output/"run.json",{**metadata,"search_sha256":file_digest(config),"device":device,
        "heads_sha256":file_digest(save),"historical_heads_sha256":file_digest(history_path),
        "clinical_config_sha256": file_digest(clinical_config), "torch": str(torch.__version__),
        "status":"retrospective_reanalysis"})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("foundation","reference","search","old","output","config"):
        p.add_argument("--"+key,required=True,type=Path)
    p.add_argument("--device",default="auto")
    a=p.parse_args()
    run(Path(__file__).resolve().parents[1],a.foundation,a.reference,a.search,a.old,a.output,a.config,a.device)
