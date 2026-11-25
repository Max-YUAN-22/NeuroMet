"""Learn published Tahoe transcriptional responses relative to same-line, same-plate DMSO."""
import argparse
import ast
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import re
import time

import numpy as np
import pandas as pd
from scipy.stats import rankdata
import torch
import torch.nn.functional as F

from data_pipeline.download import file_digest
from metacompass.v8_data import exact_alias, name_key
from metacompass.v8_optimization import internal_donor_mask
from metacompass.v71_data import json_write
from metacompass.v71_train import atomic_save
from metacompass.v8_perturb import scalar_metrics
from metacompass.v8_train import autocast
from models.metabolic_v8 import GeneStream, MetabolicStates, Transition, V8Config

RELEASE="c7963cf334bec0683225d41c9586d900ca6303a2"


def treatment(value):
    test=ast.literal_eval(value)
    if not isinstance(test,list) or len(test)!=1:
        return None
    name,dose,unit=test[0]
    if not isinstance(name,str) or name=="DMSO_TF" or unit!="uM" or not np.isfinite(dose) or dose<=0:
        return None
    return name,float(dose)


def transfer_holdout(lines,axis_file,cell_lines,depmap_models,include_inner=False,protected_registry=None):
    catalog=pd.read_csv(depmap_models,usecols=["ModelID","PatientID","RRID"],dtype=str)
    tahoe=pd.read_parquet(cell_lines,columns=["Cell_ID_DepMap","Cell_ID_Cellosaur"]).dropna()
    tahoe=tahoe.rename(columns={"Cell_ID_DepMap":"ModelID"})
    published=exact_alias(tahoe,"Cell_ID_Cellosaur",name_key)
    depmap=exact_alias(catalog,"RRID",name_key)
    models=catalog.set_index("ModelID").PatientID.to_dict()
    split_path=axis_file.parent/"split.npz"
    if file_digest(split_path)!=json.loads(axis_file.read_text())["sha256"]["split.npz"]:
        raise ValueError("Downstream split receipt does not match the prepared corpus")
    with np.load(split_path,allow_pickle=False) as split:
        donors,outer=split["donor"],split["held"]
        excluded=outer|internal_donor_mask(donors,outer) if include_inner else outer
        held_donors=set(donors[excluded])
    if protected_registry is not None:
        held_donors.update(pd.read_csv(protected_registry,dtype=str)["donor_sha256"])
    identities={}
    overlap,unresolved=set(),set()
    for line in lines:
        choices={mapping[name_key(line)] for mapping in (published,depmap) if name_key(line) in mapping}
        if len(choices)!=1 or next(iter(choices)) not in models:
            unresolved.add(line)
            identities[line]=line
            continue
        model=next(iter(choices))
        patient=models[model]
        donor="depmap/"+patient if pd.notna(patient) else "unresolved/"+model
        identities[line]=donor
        if hashlib.sha256(donor.encode()).hexdigest() in held_donors:
            overlap.add(line)
    return identities,overlap,unresolved


def prepare(plates,controls,samples,axis_file,annotation,out,seed=3019,cell_lines=None,depmap_models=None,
            exclude_inner=False,protected_registry=None,panel_held_plates=()):
    import pyarrow.dataset as ds
    import pyarrow.parquet as pq

    axis=json.loads(axis_file.read_text())["bulk_axis"]
    index={g:k for k,g in enumerate(axis)}
    raw_annotations=pd.read_csv(annotation,dtype=str).dropna(subset=["ensid","gene_name"])
    pairs=raw_annotations[["gene_name","ensid"]].drop_duplicates()
    unique=pairs[~pairs.gene_name.duplicated(keep=False)].set_index("gene_name").ensid
    candidates=set(pq.ParquetFile(plates[0]).schema_arrow.names)-{"cell_line","treatment"}
    for path in plates[1:]:
        candidates&=set(pq.ParquetFile(path).schema_arrow.names)
    panel=sorted(g for g in candidates if g in unique and unique[g] in index)
    if len(panel)<512:
        raise ValueError("Too few confirmed symbols on the RNA axis")
    meta=pq.read_table(samples,columns=["sample","plate","drugname_drugconc"]).to_pandas()
    meta["response_key"]=meta.drugname_drugconc.map(treatment)
    track={(int(row.plate.removeprefix("plate")),row.response_key) for row in meta.itertuples()
           if row.response_key is not None}
    inputs=[]
    for path in plates:
        number=int(re.search(r"plate(\d+)",path.name)[1])
        record=pq.read_table(path,columns=["cell_line","treatment",*panel]).to_pandas()
        record["plate"]=number
        record["response_key"]=record.treatment.map(treatment)
        record=record.loc[[(number,key) in track for key in record.response_key]].copy()
        inputs.append(record)
    pool=pd.concat(inputs,ignore_index=True)
    if pool.duplicated(subset=["cell_line","plate","response_key"]).any():
        raise ValueError("Published response rows contain duplicate line-plate-treatment conditions")
    selected_plates=sorted(pool.plate.unique().tolist())
    table=ds.dataset(controls,format="parquet").to_table(
        columns=["cell_line","plate","feature","ref_mean","ref_n_cells"],
        filter=ds.field("plate").isin(selected_plates)&ds.field("feature").isin(panel)
    ).to_pandas()
    if table.duplicated(subset=["cell_line","plate","feature"]).any():
        raise ValueError("DMSO reference is not unique at line, plate and gene")
    ref=table.pivot(index=["cell_line","plate"],columns="feature",values="ref_mean").reindex(columns=panel)
    ctrl_n=table.groupby(["cell_line","plate"]).ref_n_cells.min().reindex(ref.index)
    known_pin=(np.isfinite(ref).all(1)&(ref>=0).all(1)&(ctrl_n>=30)).to_numpy()
    ref=ref.iloc[np.flatnonzero(known_pin)]
    ctrl_n=ctrl_n.iloc[np.flatnonzero(known_pin)]
    idx=ref.index.get_indexer(pd.MultiIndex.from_frame(pool[["cell_line","plate"]]))
    keep=idx>=0
    started=len(pool)
    pool=pool.loc[keep].reset_index(drop=True)
    condition=idx[keep]
    y=pool[panel].to_numpy(np.float32)
    lines=pool.cell_line.to_numpy(dtype=str)
    identities={line:line for line in set(lines)}
    overlap,unresolved=set(),set()
    transfer_contract=None
    if cell_lines is not None:
        identities,overlap,unresolved=transfer_holdout(set(lines),axis_file,cell_lines,depmap_models,exclude_inner,protected_registry)
        transfer_contract=file_digest(axis_file)
    hold_lines={line for line in set(lines)
                if hashlib.sha256(f"tahoe-held-line/{seed}/{line}".encode()).digest()[0]<51}
    hold_groups={identities[line] for line in hold_lines|overlap|unresolved}
    hold_lines={line for line,identity in identities.items() if identity in hold_groups}
    held=np.isin(lines,list(hold_lines))
    compounds=np.array([name for name,_ in pool.response_key],dtype=str)
    dose=np.array([c for _,c in pool.response_key],dtype=np.float32)
    train_keys=set((n,c) for n,c in zip(compounds[~held],dose[~held],strict=True))
    eligible=np.array([(n,c) in train_keys for n,c in zip(compounds,dose,strict=True)])
    y=y[eligible]
    if not np.isfinite(y).all():
        raise ValueError("Nonfinite published response values")
    r=held[eligible]
    panel_fit = ~r & ~np.isin(pool.plate.to_numpy()[eligible], panel_held_plates)
    if not panel_fit.any():
        raise ValueError("No conditions are eligible for fitting the perturbation response panel")
    chosen=np.argsort(-y[panel_fit].std(0),kind="stable")[:512]
    out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/"conditions.npz",base=np.log1p(ref.to_numpy(np.float32)),axes=np.array([index[unique[g]] for g in panel]),
                        y=y[:,chosen],response_axis=np.array([index[unique[panel[j]]] for j in chosen]),
                        condition=condition[eligible],compound=compounds[eligible],dose=dose[eligible],line=lines[eligible],
                        plate=pool.plate.to_numpy(np.int64)[eligible],held=r,vocabulary=np.array(axis))
    receipt={"release":RELEASE,"plates":selected_plates,"records_with_treatment_metadata":started,
             "records_matched_to_same_line_and_plate_vehicle":int(keep.sum()),"matched_vehicle_contexts":len(ref),
             "distinct_vehicle_cell_counts_by_context_median":float(ctrl_n.median()),
             "fitting_conditions":int((~r).sum()),"held_conditions":int(r.sum()),
             "fitting_cell_lines":len(set(lines[eligible][~r])),"held_cell_lines":len(set(lines[eligible][r])),
             "fitting_compounds":len(set(compounds[eligible][~r])),"doses_uM":sorted(set(float(x) for x in dose)),
             "base_genes":len(panel),"trained_response_genes":len(chosen),
             "response_units":"published linear normalized mean(treated) - mean(same-line same-plate DMSO)",
             "replicate_resolution":"one published line-plate-treatment delta; individual cells/replicates unavailable",
             "split":"held cell lines; known compound-dose combinations",
             "downstream_prepared_sha256":transfer_contract,"downstream_held_cell_lines":len(overlap),
             "downstream_exclusion":"inner-and-outer" if exclude_inner else "outer" if transfer_contract else None,
             "excluded_unresolved_cell_lines":len(unresolved),
             "sha256":{path.name:file_digest(path) for path in [*plates,controls,samples]}}
    if panel_held_plates:
        receipt["response_panel_excluded_plates"]=list(panel_held_plates)
    if protected_registry is not None:
        receipt["protected_registry_sha256"]=file_digest(protected_registry)
    json_write(out/"coverage.json",receipt)
    return receipt


def offsets(y,compound,dose,line,held):
    y_training=y[~held]
    keys=list(zip(compound,dose,strict=True))
    means={}
    by_line={}
    for i in np.flatnonzero(~held):
        k=keys[i]
        for mapping,key in ((means,k),(by_line,(k,line[i]))):
            if key not in mapping:
                mapping[key]=[np.zeros(y.shape[1],np.float64),0]
            mapping[key][0][:]+=y[i]
            mapping[key][1]+=1
    default=y_training.mean(0)
    out=np.empty_like(y)
    for i,k in enumerate(keys):
        value,count=means.get(k,(default,1))
        if not held[i]:
            subtotal,subcount=by_line[(k,line[i])]
            if count>subcount:
                value,count=value-subtotal,count-subcount
            else:
                own=line[~held]==line[i]
                total=y_training[~own]
                value,count=total.sum(0),len(total)
        out[i]=value/max(count,1)
    return out


def ridge_control_reference(path):
    from sklearn.decomposition import PCA

    with np.load(path,allow_pickle=False) as archive:
        expression,context,y,compound,dose,line,held=(archive[name] for name in
            ("base","condition","y","compound","dose","line","held"))
    fit,hold=np.flatnonzero(~held),np.flatnonzero(held)
    levels={key:i for i,key in enumerate(sorted(set(zip(compound,dose,strict=True))))}
    keys=np.array([levels[key] for key in zip(compound,dose,strict=True)])
    inner=np.array([hashlib.sha256(f"ridge-calibrate/{name}".encode()).digest()[0]<64 for name in line])
    penalties=(.02,.1,.5,2.)

    def predict(training,query):
        available=np.unique(context[training])
        pca=PCA(n_components=min(16,len(available)-1,expression.shape[1]),whiten=True,random_state=3019)
        pca.fit(expression[available])
        x=pca.transform(expression)[context]
        mean_y=np.zeros((len(levels),y.shape[1]),np.float32)
        mean_x=np.zeros((len(levels),x.shape[1]),np.float32)
        counts=np.bincount(keys[training],minlength=len(levels))
        for group in np.flatnonzero(counts):
            rows=training[keys[training]==group]
            mean_y[group]=y[rows].mean(0)
            mean_x[group]=x[rows].mean(0)
        query=query[counts[keys[query]]>0]
        x-=mean_x[keys]
        cross=x[training].T
        residual=y[training]-mean_y[keys[training]]
        gram=cross@x[training]
        rhs=cross@residual
        baseline=mean_y[keys[query]]
        eye=np.eye(gram.shape[0])
        estimates={"mean":baseline}
        for penalty in penalties:
            weights=np.linalg.solve(gram+penalty*len(training)*eye,rhs)
            estimates[str(penalty)]=baseline+x[query]@weights
        return estimates,query

    nested,query=predict(fit[~inner[fit]],fit[inner[fit]])
    inner_scores={key:scalar_metrics(pred,y[query]) for key,pred in nested.items()}
    choice=min(inner_scores,key=lambda key:inner_scores[key]["rmse"])
    estimates,query=predict(fit,hold)
    difference=((estimates[choice]-y[query])**2-(estimates["mean"]-y[query])**2).mean(1)
    by_line=np.array([difference[line[query]==name].mean() for name in sorted(set(line[query]))])
    rng=np.random.default_rng(174)
    draws=rng.choice(by_line,(2000,len(by_line)),replace=True).mean(1)
    return {"inner_validation_lines":len(set(line[fit[inner[fit]]])),"inner_scored_conditions":len(nested["mean"]),
            "selected_penalty":choice,"inner":inner_scores,"held_scored_conditions":len(query),
            "held":{"mean":scalar_metrics(estimates["mean"],y[query]),
                    "selected":scalar_metrics(estimates[choice],y[query])},
            "paired_line_macro_delta_MSE_ci95":np.quantile(draws,[.025,.975]).tolist()}


def train(path,out,cfg,device,updates,batch,seed):
    with np.load(path,allow_pickle=False) as f:
        a={k:f[k] for k in f.files}
    coverage=path.parent/"coverage.json"
    transfer_contract=json.loads(coverage.read_text()) if coverage.is_file() else {}
    fit,held=np.flatnonzero(~a["held"]),np.flatnonzero(a["held"])
    rng=np.random.default_rng(seed)
    torch.manual_seed(seed)
    gs=GeneStream(len(a["vocabulary"]),cfg.width,1).to(device)
    states=MetabolicStates(cfg).to(device)
    transition=Transition(cfg,outputs=a["y"].shape[1]).to(device)
    compounds,drugs=np.unique(a["compound"],return_inverse=True)
    embed=torch.nn.Embedding(len(compounds),cfg.width).to(device)
    model=torch.nn.ModuleDict({"gene":gs,"latent":states,"transition":transition,"drug":embed})
    opt=torch.optim.AdamW(model.parameters(),lr=.00035,weight_decay=.02)
    base_rank=2*rankdata(a["base"],axis=1).astype(np.float32)/(a["base"].shape[1]+1)-1
    axis=torch.as_tensor(a["axes"],device=device)
    center=offsets(a["y"],a["compound"],a["dose"],a["line"],a["held"])
    spread=np.maximum((a["y"][fit]-center[fit]).std(0),.002)
    progress,losses,queue,seen=[],[],[],set()
    start=time.monotonic()
    if device.type=="cuda":
        torch.cuda.reset_peak_memory_stats()

    def forward(rows):
        context,rel=np.unique(a["condition"][rows],return_inverse=True)
        x=torch.as_tensor(a["base"][context],device=device)
        rank=torch.as_tensor(base_rank[context],device=device)
        valid=torch.ones_like(x,dtype=torch.bool)
        z=states(gs(x,rank,torch.zeros_like(x),valid,indices=axis),valid)[torch.as_tensor(rel,device=device)]
        drug=embed(torch.as_tensor(drugs[rows],device=device))
        exp=np.column_stack((np.ones(len(rows),np.float32),np.log10(a["dose"][rows]),
                             np.zeros(len(rows),np.float32),np.zeros(len(rows),np.float32)))
        return transition(z,drug,torch.as_tensor(exp,device=device))

    for step in range(updates):
        if not queue:
            order=rng.permutation(fit)
            queue=list(reversed([order[i:i+batch] for i in range(0,len(order),batch)]))
        rows=queue.pop()
        v=torch.as_tensor((a["y"][rows]-center[rows])/spread,device=device)
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"]=.00035*min(1.,(step+1)/80)*(.15+.85*(1+math.cos(math.pi*step/updates))/2)
        with autocast(device):
            pred,sigma=forward(rows)
            point=F.smooth_l1_loss(pred.float(),v,reduction="none")*torch.exp(-sigma.float())+.5*sigma.float()
            loss=point.mean()+.15*(1-F.cosine_similarity(pred.float(),v)).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
        opt.step()
        losses.append(float(loss.detach()))
        seen.update(rows.tolist())
        if (step+1)%400==0 or step+1==updates:
            model.eval()
            with torch.inference_mode(),autocast(device):
                predictions=np.concatenate([forward(rows)[0].float().cpu().numpy() for rows in
                    np.array_split(held,math.ceil(len(held)/batch))])
            model.train()
            predicted=center[held]+predictions*spread
            row={"step":step+1,"training_objective":float(np.mean(losses)),
                 "fitting_conditions_seen":len(seen),"elapsed_seconds":time.monotonic()-start,
                 "held_cell_line_response":scalar_metrics(predicted,a["y"][held]),
                 "residual_direction":scalar_metrics(predicted-center[held],a["y"][held]-center[held])["row_cosine"]}
            progress.append(row)
            losses.clear()
            print(row,flush=True)
            atomic_save({"axis":a["vocabulary"].tolist(),"config":asdict(cfg),
                "downstream_prepared_sha256":transfer_contract.get("downstream_prepared_sha256"),
                "downstream_exclusion":transfer_contract.get("downstream_exclusion"),
                "gene":{k:v.cpu() for k,v in gs.state_dict().items()},
                "latent":{k:v.cpu() for k,v in states.state_dict().items()},
                "transition":{k:v.cpu() for k,v in transition.state_dict().items()},
                "drug":{k:v.cpu() for k,v in embed.state_dict().items()},"compound_axis":compounds.tolist(),
                "response_axis":a["response_axis"].tolist(),"response_scale":torch.from_numpy(spread)},out/"perturbation.pt")
            report={"history":progress,"baseline":{"treatment_dose_mean":scalar_metrics(center[held],a["y"][held]),
                     "zero_delta":scalar_metrics(np.zeros_like(a["y"][held]),a["y"][held])},
                     "seed":seed,"device":str(device),"config":asdict(cfg),
                     "parameter_count":sum(p.numel() for p in model.parameters()),
                     "peak_allocated_mib":torch.cuda.max_memory_allocated()/2**20 if device.type=="cuda" else None}
            json_write(out/"learning.json",report)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    p=sub.add_parser("prepare")
    for n in ("controls","samples","axis","annotation","out"):
        p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("plates",type=Path,nargs="+")
    p.add_argument("--cell-lines",type=Path)
    p.add_argument("--depmap-models",type=Path)
    p.add_argument("--exclude-inner",action="store_true")
    p.add_argument("--protected-registry",type=Path)
    p.add_argument("--panel-held-plates",type=int,nargs="+",default=[])
    p=sub.add_parser("train")
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--device",default="cuda")
    p.add_argument("--width",type=int,default=192)
    p.add_argument("--heads",type=int,default=6)
    p.add_argument("--latents",type=int,default=128)
    p.add_argument("--blocks",type=int,default=4)
    p.add_argument("--ffn-ratio",type=int,default=4)
    p.add_argument("--dropout",type=float,default=0.)
    p.add_argument("--batch",type=int,default=32)
    p.add_argument("--updates",type=int,default=2500)
    p.add_argument("--threads",type=int,default=6)
    p.add_argument("--seed",type=int,default=3019)
    p=sub.add_parser("baseline")
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    cfg=parser.parse_args()
    if cfg.command=="prepare":
        if (cfg.cell_lines is None)!=(cfg.depmap_models is None):
            parser.error("Transfer preparation requires both Tahoe and DepMap cell-line metadata")
        if (cfg.exclude_inner or cfg.protected_registry) and cfg.cell_lines is None:
            parser.error("Inner exclusion requires the Tahoe and DepMap crosswalk")
        value=prepare(cfg.plates,cfg.controls,cfg.samples,cfg.axis,cfg.annotation,cfg.out,
                      cell_lines=cfg.cell_lines,depmap_models=cfg.depmap_models,exclude_inner=cfg.exclude_inner,
                      protected_registry=cfg.protected_registry,panel_held_plates=cfg.panel_held_plates)
    elif cfg.command=="train":
        torch.set_num_threads(cfg.threads)
        cfg.out.mkdir(parents=True,exist_ok=True)
        value=train(cfg.input,cfg.out,V8Config(cfg.width,cfg.latents,cfg.heads,2,cfg.blocks,
                    ffn_ratio=cfg.ffn_ratio,dropout=cfg.dropout),torch.device(cfg.device),
                    cfg.updates,cfg.batch,cfg.seed)
    else:
        value=ridge_control_reference(cfg.input)
        json_write(cfg.out,value)
    print(json.dumps(value,indent=2))

if __name__=="__main__":
    main()
