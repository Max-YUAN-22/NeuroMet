"""Matched-capacity clinical ablations with train-only feature and route selection."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from scipy.stats import rankdata, spearmanr
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F

from data_pipeline.clinical_research import load_clinical
from data_pipeline.compass_cohorts import binary_metrics
from data_pipeline.download import file_digest
from data_pipeline.research import registry_at
from metacompass.architecture_evaluation import (CORE_ROUTES, PRED_ROUTES, apply_projection, collect,
                                               fit_projection, gene_basis, load_spec, specifications)
from metacompass.clinical_comparators import select_linear
from metacompass.clinical_optimization import inner_split
from metacompass.clinical_research import frozen_compass_features, validate_cohorts
from metacompass.foundation import inputs, load_foundation
from metacompass.protein import seed_everything, write_json
from metacompass.reference_benchmark import build_panels, require_same_panel
from metacompass.structured_clinical import boot_delta, bootstrap_counts, bootstrap_scores
from metacompass.structured_training import rna_tokens
from metacompass.training_runtime import atomic_save, scheduler_for, snapshot
from models.compass_adapter import CompassAdapter, resolve_device


class MatchedReadout(nn.Module):
    """Every route is evaluated with the same additive pathway head."""
    def __init__(self, features, width, paths):
        super().__init__()
        self.projection = nn.Linear(features,width,bias=False)
        self.readout = nn.Parameter(torch.zeros(paths,width))

    def forward(self, base, z):
        delta=(F.gelu(self.projection(z))*self.readout).sum(dim=(1,2))/z.shape[1]**.5
        return base+delta


def prepare_features(x, fit, width, seed, native=False):
    p=None if native else fit_projection(x[fit],width,seed)
    if not native:
        x=apply_projection(x,p,width)
    center=x[fit].mean(0)
    scale=x[fit].std(0,unbiased=False).clamp_min(.05)
    return (x-center)/scale, {"projection":p,"center":center,"scale":scale}


def macro_weights(groups, device):
    _,indices,counts=np.unique(groups,return_inverse=True,return_counts=True)
    return torch.as_tensor(1/(len(counts)*counts[indices]),dtype=torch.float32,device=device)


def fit_readout(base, x, labels, groups, fit, dev, test, cfg, device, seed):
    seed_everything(seed,cfg["threads"])
    native=cfg.get("native_readout",False)
    x,transform=prepare_features(x,fit,cfg["readout_width"],cfg["selection_seed"],native)
    rank=cfg["structured_head_width"]
    if native:
        rank=min(rank, cfg["clinical_head_budget"]//(x.shape[-1]+x.shape[1]))
        if rank<1:
            raise ValueError("Head budget cannot retain the feature axis")
    model=MatchedReadout(x.shape[-1],rank,x.shape[1]).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=cfg["lr"],weight_decay=cfg["weight_decay"])
    schedule=scheduler_for(opt,cfg)

    def subset(ix):
        return (base[ix].to(device),x[ix].to(device),
                torch.as_tensor(labels[ix],dtype=torch.float32,device=device),macro_weights(groups[ix],device))

    start, valid=subset(fit),subset(dev)

    def cost(part, penalty):
        off,xx,y,w=part
        logits=model(off,xx)
        terms=F.binary_cross_entropy_with_logits(logits,y,reduction="none")
        return ((terms+penalty*(logits-off).square())*w).sum()

    with torch.no_grad():
        best=float(cost(valid,0))
    state,selected,curve=snapshot(model),0,[{"epoch":0,"dev_bce":best}]
    for epoch in range(1,cfg["epochs"]+1):
        opt.zero_grad(set_to_none=True)
        loss=cost(start,cfg["residual_l2"])
        loss.backward()
        gradient=torch.nn.utils.clip_grad_norm_(model.parameters(),3.,error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            val=float(cost(valid,0))
        if not np.isfinite(val):
            raise ValueError("Nonfinite development clinical score")
        if val<best-cfg["min_delta"]:
            best,selected,state=val,epoch,snapshot(model)
        curve.append({"epoch":epoch,"fit_loss":float(loss.detach()),"dev_bce":val,"gradient":float(gradient),
                      "lr":opt.param_groups[0]["lr"]})
        schedule.step(val)
        if epoch>=cfg["min_epochs"] and epoch-selected>=cfg["patience"]:
            break
    model.load_state_dict(state)
    off,z=base[test].to(device),x[test].to(device).detach().requires_grad_(True)
    external=model(off,z)
    gradient,=torch.autograd.grad(external.sum(),(z,))
    info={"dev_bce":best,"selected_epoch":selected,"updates":len(curve)-1,
          "parameters":sum(p.numel() for p in model.parameters()),
          "median_abs_logit_correction":float((external-off).detach().abs().median()),
          "median_token_gradient":float(gradient.flatten(1).norm(dim=1).median())}
    return external.detach().cpu().numpy(),info,{**transform,"head":state,"native":native,"rank":rank},curve


def make_feature_bank(root, foundation, reference, search, cfg, device, legacy,
                      spec_provider=specifications, route_set=None, auxiliary=None):
    registry,digest=registry_at(root)
    genes,paths,masks,graph,provenance=build_panels(root,registry)
    storage=torch.load(reference/"preprocessing.pt",weights_only=True,map_location="cpu")
    require_same_panel(storage["meta"],provenance)
    if (storage["meta"]["cancer"]!=cfg["clinical_reference_fold"] or
            storage["meta"]["foundation_sha256"]!=file_digest(foundation)):
        raise ValueError("Unexpected clinical transfer fold")
    if not legacy:
        fit_record=json.loads((search/"provenance.json").read_text())
        if fit_record["config_sha256"]!=cfg["search_sha256"]:
            raise ValueError("Clinical checkpoint selection did not use expected protocol")
    exposure=torch.load(foundation,weights_only=True,map_location="cpu")
    tower=load_foundation(exposure,registry,digest,device).eval().requires_grad_(False)
    compass=CompassAdapter(root/"data/raw",root/"configs/compass.json","pt",device)
    names=cfg["primary_cohorts"]
    cohorts={n:load_clinical(n,root/"data/raw",compass.genes,registry,root/"configs") for n in names}
    validate_cohorts(cohorts)
    history=root/"artifacts/structured-interaction"
    hist_meta=torch.load(history/"cptac/architecture.pt",weights_only=True,map_location="cpu")
    hist_path=root/"artifacts/mac-training/stage-a-wide/metabolic_foundation.pt"
    if hist_meta["metadata"]["foundation_sha256"]!=file_digest(hist_path):
        raise ValueError("Historical checkpoint or Foundation differs")
    old=torch.load(hist_path,weights_only=True,map_location="cpu")
    old_tower=load_foundation(old,registry,digest,device).eval().requires_grad_(False)
    hist_weights={"paired":history/"cptac/student_structured_128.pt","rna":history/"joint/student_rna_control.pt"}
    model_specs=spec_provider(reference,search,cfg,legacy)
    for mode,path in hist_weights.items():
        model_specs.append({"settings":{**cfg["default"],"family":"historical","foundation":"frozen"},
                           "source":"pr10","supervision":mode,"seed":cfg["seed"],"id":"structured_"+mode,
                           "path":path,"sha256":file_digest(path)})
    # Memoize frozen inputs, consumed by all ablations without clinical labels.
    primary, historic, scores, groups, labels, input_hashes={}, {}, [], [], [], {}
    study_count=len(storage["meta"]["counts"]["train"])
    for name,cohort in cohorts.items():
        expr=cohort.expression.reindex(columns=genes).to_numpy(dtype=np.float32)
        src=hashlib.sha256(np.ascontiguousarray(expr).tobytes())
        src.update(np.asarray(cohort.labels,dtype=np.int8).tobytes())
        input_hashes[name]=src.hexdigest()
        x,seen=inputs(expr,storage["center"],storage["scale"])
        raw,prefix=rna_tokens(tower,exposure,expr,masks[-1],24,device,with_prefix=True)
        primary[name]={"x":x,"seen":seen,"rna":raw,"rna_prefix":prefix}
        historic[name]={**primary[name],"rna":rna_tokens(old_tower,old,expr,masks[-1],24,device)}
        s,_=frozen_compass_features(compass,cohort,16,history/"clinical_compass")
        scores.append(s.drop(columns="CANCER").to_numpy())
        groups.extend([name]*len(s))
        labels.extend(cohort.labels)
    # Each path retains only these prespecified reporting representations.
    basis=gene_basis(masks[-1],cfg["readout_width"],cfg["seed"]).to(device)
    bank,hashes,shapes={}, {}, {}
    for spec in model_specs:
        data=historic if spec["source"]=="pr10" else primary
        n=hist_meta["studies"] if spec["source"]=="pr10" else study_count
        net=load_spec(spec,graph,tower,n,masks,device)
        paired=spec["supervision"]=="paired"
        label={k:spec[k] for k in ("source","id","seed","supervision")}
        label["family"]=spec["settings"]["family"]
        features={route:[] for route in (*CORE_ROUTES,*(PRED_ROUTES if paired else ()))
                  if route_set is None or route in route_set or (spec["source"]=="pr10" and route=="distilled")}
        key=spec["source"]+"/"+spec["id"]
        for d in data.values():
            extraction=collect(net,d,device,paired,basis,batch=24)
            for route in features:
                features[route].append(extraction[route])
        for route,value in features.items():
            values=torch.cat(value)
            bank[key,route]=(values,label)
            shapes[key+"/"+route]=list(values.shape)
        hashes[key]=spec["sha256"]
    extras={}
    if auxiliary is not None:
        extra_bank,extras=auxiliary(primary,storage,masks)
        if extra_bank.keys() & bank.keys():
            raise ValueError("Duplicate clinical feature name")
        bank.update(extra_bank)
    metadata={**provenance,"compass_sha256":compass.sha256,"cohort_data_sha256":input_hashes,
              "cptac_foundation_sha256":file_digest(foundation),"pr10_foundation_sha256":file_digest(hist_path),
              "weights_sha256":hashes,"feature_shapes":shapes}
    if extras:
        metadata["auxiliary_features"]=extras
    return bank,np.concatenate(scores),np.asarray(groups),np.asarray(labels),metadata


def metric(y,p,base):
    return {**binary_metrics(y,p),"brier":float(((p-y)**2).mean()),
            "rank_correlation":float(spearmanr(p,base).statistic),
            "rank_shift_median":float(np.median(np.abs(rankdata(p)-rankdata(base))))}


def run(root, foundation, reference, search, output, config, device, legacy=False, *,
        native=False, spec_provider=specifications, route_set=None, retain_predictions=False):
    output.mkdir(parents=True,exist_ok=False)
    device=resolve_device(device)
    original=root/"configs/structured_clinical.json"
    clinical=json.loads(original.read_text())
    cfg={**clinical,**json.loads(config.read_text()),"selection_seed":clinical["seed"],
         "search_sha256":file_digest(config),"epochs":100,"min_epochs":15,"patience":12}
    cfg["native_readout"]=native
    cfg.setdefault("default", {"width":128,"layers":2,"dropout":.1})
    seed_everything(cfg["seed"],cfg["threads"])
    bank,scores,groups,labels,metadata=make_feature_bank(root,foundation,reference,search,cfg,device,legacy,
                                                       spec_provider,route_set)
    metrics,contrasts,curves,diagnostics,selected,states=[],[],[],[],[],{}
    macro={}
    held_predictions={}
    for index,n in enumerate(cfg["primary_cohorts"]):
        test=groups==n
        fit,dev=inner_split(~test,labels,groups,{**cfg,"seed":cfg["selection_seed"]})
        normalization=StandardScaler().fit(scores[fit])
        x=normalization.transform(scores)
        immune,selection=select_linear(x,labels,fit,dev,groups,cfg["matched_grid"],cfg["selection_seed"])
        base=torch.as_tensor(immune.decision_function(x),dtype=torch.float32)
        states[n]={"immune":{"coef":torch.from_numpy(immune.coef_),"scale":torch.from_numpy(normalization.scale_),
                             "intercept":torch.from_numpy(immune.intercept_),"center":torch.from_numpy(normalization.mean_),
                             **selection}}
        predictions,training_metrics={},{}
        for (key,route),(values,label) in bank.items():
            y,fitstat,state,trace=fit_readout(base,values,labels,groups,fit,dev,test,cfg,device,label["seed"])
            predictions[key,route]=expit(y)
            training_metrics[key,route]=fitstat["dev_bce"]
            entry={**label,"key":key,"route":route,"cohort":n}
            diagnostics.append({**entry,**fitstat})
            curves.extend({**entry,**step} for step in trace)
            states[n][key+"/"+route]=state
        # Route selection reads development BCE only. Outer response labels enter below.
        for key in sorted({key for key,_ in bank}):
            options=[(loss,route) for (k,route),loss in training_metrics.items() if k==key]
            val,chosen=min(options,key=lambda r:(r[0],CORE_ROUTES.index(r[1]) if r[1] in CORE_ROUTES else 10,r[1]))
            selected.append({"cohort":n,"model":key,"selected_route":chosen,"development_bce":val})
            predictions[key,"dev_selected"]=predictions[key,chosen]
        immune_key=("immune","none")
        predictions[immune_key]=expit(base[test].numpy())
        ytest=labels[test]
        if retain_predictions:
            held_predictions[n] = {"labels":torch.from_numpy(ytest),
                                   "scores":{f"{key}/{route}":torch.from_numpy(score)
                                             for (key,route),score in predictions.items()}}
        weights=bootstrap_counts(ytest,cfg["selection_seed"]+index,cfg["bootstrap_replicates"])
        bootstrap={k:bootstrap_scores(ytest,p,weights) for k,p in predictions.items()}
        points={k:metric(ytest,p,predictions[immune_key]) for k,p in predictions.items()}
        for (key,route),p in predictions.items():
            model_label=bank.get((key,"raw"),(None,{"source":"compass","id":"immune","supervision":"rna","seed":cfg["seed"],
                                                   "family":"immune"}))[1]
            combined={"cohort":n,"key":key,"route":route,**model_label,**points[key,route]}
            metrics.append(combined)
            refs={"immune":immune_key}
            if route!="raw" and (key,"raw") in bank:
                refs["raw_same_model"]=(key,"raw")
            if (key,route) != ("pr10/structured_paired","distilled"):
                refs["pr10_distilled"]=("pr10/structured_paired","distilled")
            rna_key=key.replace("_paired","_rna")
            if model_label["supervision"]=="paired" and (rna_key,route) in predictions:
                refs["rna_same_recipe"]=(rna_key,route)
            if model_label["source"]=="optimized":
                archive=("pr12/"+model_label["id"],route)
                if archive in predictions:
                    refs["same_family_pr12"]=archive
            if model_label["source"]=="foundation_control":
                frozen=("foundation_control/frozen_paired_"+str(model_label["seed"]),route)
                if frozen in predictions:
                    refs["frozen_foundation"]=frozen
            for kind,ref in refs.items():
                if (key,route)==ref:
                    continue
                point=points[ref]
                diff=bootstrap[key,route]-bootstrap[ref]
                macro.setdefault((key,route,kind),[]).append(diff)
                contrasts.append({**combined,"comparison":kind,"reference_key":ref[0],"reference_route":ref[1],
                                  "auroc_delta":combined["auroc"]-point["auroc"],
                                  "ap_delta":combined["auprc_average_precision"]-point["auprc_average_precision"],
                                  **boot_delta(bootstrap[key,route],bootstrap[ref])})
        for k,v in (("metrics",metrics),("contrasts",contrasts),("curves",curves),("diagnostics",diagnostics),("selection",selected)):
            pd.DataFrame(v).to_csv(output/f"{k}.csv",index=False)
        print(n,"complete",flush=True)
    rows=[]
    for (key,route,kind),parts in macro.items():
        lo,hi=np.quantile(np.mean(parts,axis=0),[.025,.975],axis=0)
        rows.append({"key":key,"route":route,"comparison":kind,"folds":len(parts),
                     "auroc_lo":lo[0],"auroc_hi":hi[0],"ap_lo":lo[1],"ap_hi":hi[1]})
    pd.DataFrame(rows).to_csv(output/"macro_intervals.csv",index=False)
    saved=output/"heads.pt"
    atomic_save(states,saved)
    prediction_manifest={}
    if retain_predictions:
        score_path=output/"predictions.local.pt"
        atomic_save(held_predictions,score_path)
        prediction_manifest["prediction_sha256"]=file_digest(score_path)
    write_json(output/"run.json",{**metadata,**prediction_manifest,"search_sha256":file_digest(config),
        "clinical_sha256":file_digest(original),"effective_config":cfg,
        "checkpoint_sha256":file_digest(saved),"device":device,"status":"retrospective_reanalysis"})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("foundation","reference","search","output","config"):
        p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--device",default="auto")
    p.add_argument("--legacy",action="store_true")
    a=p.parse_args()
    run(Path(__file__).resolve().parents[1],a.foundation,a.reference,a.search,a.output,a.config,a.device,a.legacy)
