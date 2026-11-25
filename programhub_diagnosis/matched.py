"""Fit a small RNA MLP on the archived metabolism-only fit-monitor sampling tape."""
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

from course_benchmark.inputs import check_axes, read_npz
from course_benchmark.run import write_table
from metacompass.metabolic_program_train import Settings, masked_objective, optimizer_for, schedule_for
from metacompass.v71_train import correlation
from metacompass.v8_train import selection_scores
from programhub_diagnosis.archived import MODELS, describe, parser
from programhub_diagnosis.replay import CPU, check_data, directory, fit_data, sampled_batches, snapshot

WIDTH = 64
STEPS = 2000
INTERVAL = 250
RAW_MLP = "Matched RNA MLP"
PCA_MLP = "PCA RNA MLP"


class RNA_MLP(nn.Module):
    def __init__(self, data, settings, projection=None):
        super().__init__()
        width=data.x.shape[1] if projection is None else len(projection.components_)
        self.trunk=nn.Sequential(nn.Linear(width,WIDTH),nn.GELU(),nn.Dropout(settings.dropout))
        if projection is not None:
            self.register_buffer("rna_center",torch.from_numpy(projection.mean_.astype(np.float32)))
            weights=projection.components_/np.sqrt(projection.explained_variance_[:,None])
            self.register_buffer("rna_projection",torch.from_numpy(weights.astype(np.float32)))
        panels=[p for task in ("abundance","lipid") for p in data.by_task[task]]
        self.heads=nn.ModuleDict({p.label:nn.Linear(WIDTH,len(p.eligible)) for p in panels})
        self.col={p.label:{int(target):i for i,target in enumerate(p.eligible)} for p in panels}

    def forward(self, x, panel, columns):
        if hasattr(self,"rna_projection"):
            x=F.linear(x-self.rna_center,self.rna_projection)
        head=self.heads[panel]
        indexes=[self.col[panel][int(c)] for c in columns]
        return F.linear(self.trunk(x),head.weight[indexes],head.bias[indexes])


def rna_values(data,rows):
    x, seen=data.rna(rows, CPU)
    return ((x-torch.from_numpy(data.mean))/torch.from_numpy(data.std)).masked_fill(~seen,0.)


@torch.inference_mode()
def predict(model,data,p,positions):
    result=np.full((len(positions),len(p.probes)),np.nan,np.float32)
    use=np.isin(p.probes,p.eligible)
    if not use.any() or p.label not in model.heads:
        return result
    for i in range(0,len(positions),32):
        z=model(rna_values(data,p.rows[positions[i:i+32]]),p.label,p.probes[use])
        result[i:i+len(z),use]=z.numpy()
    return result


def validation(model,data,panels):
    scores={"abundance":[],"lipid":[]}
    losses={"abundance":[],"lipid":[]}
    for name,p in panels.items():
        y=p.y[np.ix_(p.monitor,p.probes)]
        estimate=predict(model,data,p,p.monitor)
        rho=correlation(y,estimate)["rho"]
        if rho is not None:
            scores[p.task].append(rho)
        valid=np.isfinite(y)&np.isfinite(estimate)
        use=valid.sum(0)>=8
        delta=np.where(valid,np.abs(y-estimate),0.)
        if use.any():
            losses[p.task].append(float(np.mean(np.where(delta<1,.5*delta**2,delta-.5)[:,use].sum(0)/valid[:,use].sum(0))))
    v=selection_scores({k:np.mean(x) for k,x in scores.items() if x})
    return v | {f"{k}_huber":float(np.mean(x)) if x else None for k,x in losses.items()}


def paths(name,private,out):
    prefix="matched_mlp" if name==RAW_MLP else "pca_mlp"
    return private/f"{prefix}.pt",out/f"{prefix}.json",out/("mlp_learning_curves.tsv" if name==RAW_MLP else "pca_learning_curves.tsv")


def train(data,root,private,out,model,panels,settings,name):
    source=directory(root,"ProgramHub Direct")
    c=snapshot(source/"best.pt")["contract"]
    check_data(data,c)
    tape_path = source/"sampling.jsonl"
    opt=optimizer_for(model,settings,"posttrain","frozen")
    schedule=schedule_for(opt,c["budget"],settings.warmup)
    best=None
    history=[]
    window=[]
    clock=time.monotonic()
    total=0
    exposed_donors=set()
    repeat_weights={}
    for panel in data.assays.values():
        _, inverse, count = np.unique(data.donor[panel.rows[panel.fit]],return_inverse=True,return_counts=True)
        weight=np.ones(len(panel.rows),dtype=np.float32)
        weight[panel.fit]/=count[inverse]
        repeat_weights[panel.label]=weight
    for step,(p,rows,cols,valid) in enumerate(sampled_batches(data,tape_path,STEPS)):
        y=p.y[np.ix_(rows,cols)]
        total+=int(valid.sum())
        exposed_donors.update(data.donor[p.rows[rows[valid.any(1)]]])
        opt.zero_grad(set_to_none=True)
        z=model(rna_values(data,p.rows[rows]),p.label,cols)
        loss,point,_=masked_objective(z,torch.from_numpy(y),torch.from_numpy(repeat_weights[p.label][rows]),
                                      settings.ranking_weight)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        schedule.step()
        window.append(float(point))
        if (step+1)%INTERVAL:
            continue
        model.eval()
        v=validation(model,data,panels)
        model.train()
        history.append({"model":name,"step":step+1,"train_huber":float(np.mean(window)),
                        "monitor_metabolite":v["metabolite"],"monitor_lipid":v["lipid"],
                        "monitor_huber_metabolite":v["abundance_huber"],"monitor_huber_lipid":v["lipid_huber"],
                        "finite_training_exposures":total})
        window.clear()
        if v["metabolism"] is not None and (best is None or v["metabolism"]>best[0]):
            best=(v["metabolism"],step+1,{k:value.detach().clone() for k,value in model.state_dict().items()})
        print(step+1,v["metabolism"],flush=True)
    if best is None:
        raise ValueError("No validation step returned both metabolic endpoints")
    model.load_state_dict(best[2])
    model.eval()
    torch.save({"model":best[2],"step":best[1],"seed":3019,"input_sha":data.input_sha},
               paths(name,private,out)[0])
    write_table(paths(name,private,out)[2],history)
    report={"parameters":sum(p.numel() for p in model.parameters()),"hidden":WIDTH,"seed":3019,
            "selected_update":best[1],"updates_trained":STEPS,"train_label_exposures_at_final":total,
            "train_label_exposures_at_checkpoint":history[best[1]//INTERVAL-1]["finite_training_exposures"],
            "distinct_supervised_groups":len(exposed_donors), "inverse_within_panel_donor_repeat_weight":True,
            "trained_seconds":time.monotonic()-clock,"shared_monitor_only_selection":True,
            "fixed_projection_rank":32 if name==PCA_MLP else None}
    paths(name,private,out)[1].write_text(json.dumps(report,indent=2)+"\n")


def run(data,root,private,out,regrade=False):
    c=snapshot(directory(root,"ProgramHub Direct")/"best.pt")["contract"]
    settings=Settings(**c["settings"])
    panels={name:data.assays[name] for name in data.contract["metabolism_development_panels"]}
    # One fixed low-rank sensitivity to the raw MLP collapse.
    # Its PCA layer uses only profiles with metabolic training labels.
    supported=[]
    for p in panels.values():
        valid=np.isfinite(p.y[np.ix_(p.fit,p.eligible)]).any(1)
        supported.extend(p.rows[p.fit[valid]])
    training_rows=np.unique(supported)
    assert data.support[training_rows].all()
    projection=PCA(n_components=32,whiten=True,svd_solver="randomized",random_state=3019)
    projection.fit(rna_values(data,training_rows).numpy())
    models={}
    for name,view in ((RAW_MLP,None),(PCA_MLP,projection)):
        torch.manual_seed(3019)
        model=RNA_MLP(data,settings,view)
        checkpoint=paths(name,private,out)[0]
        if not regrade or not checkpoint.exists():
            train(data,root,private,out,model,panels,settings,name)
        saved=snapshot(checkpoint)
        if saved["input_sha"] != data.input_sha:
            raise ValueError("MLP checkpoint uses different input data")
        model.load_state_dict(saved["model"],strict=True)
        models[name]=model.eval()
    fields=[]; accounting=[]
    for label,p in panels.items():
        saved=read_npz(private/f"fit-monitor-{label}.npz")
        combined=np.r_[p.fit,p.monitor]
        check_axes(saved,rows=p.rows[combined],targets=p.probes)
        for scope,positions,sl in (("train",p.fit,slice(None,len(p.fit))),("internal_monitor",p.monitor,slice(len(p.fit),None))):
            donors=data.donor[p.rows[positions]]
            preds={k:saved[k][sl] for k in ("Ridge",*MODELS)}
            preds.update({name:predict(model,data,p,positions) for name,model in models.items()})
            key="CPTAC-SKCM" if p.label.startswith(("PDC000739","PDC000740","PDC000741")) else p.label
            rows=describe(p.y[np.ix_(positions,p.probes)],preds,donors,
                          {"scope":scope,"panel":label,"study":key,
                           "task":"metabolite" if p.task=="abundance" else p.task,
                           "units":"support-standardized assay"},p.probes)
            fields.extend(rows)
            accounting.append({"scope":scope,"panel":label,"distinct_donors":len(set(donors)),"profiles":len(donors),
                               "scoreable_targets":len(rows)//len(preds),
                               "finite_labels":int(np.isfinite(p.y[np.ix_(positions,p.probes)]).sum())})
    write_table(out/"matched_targets.tsv.gz",fields)
    write_table(out/"matched_panel_support.tsv",accounting)


if __name__=="__main__":
    p=parser(__doc__)
    p.add_argument("--gem",type=Path,required=True)
    p.add_argument("--private",type=Path,required=True)
    p.add_argument("--regrade",action="store_true")
    a=p.parse_args()
    torch.set_num_threads(5)
    with threadpool_limits(4):
        data=fit_data(a.release,a.scope,a.gem,a.archive)
        run(data,a.archive,a.private,a.out,a.regrade)
