"""Fit sparse trans-RNA Ridge corrections, using only CPTAC development pairs."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from data_pipeline.download import file_digest
from metacompass.architecture_search import prepare_development_targets
from metacompass.cancer_generalization import pathway_rank_inputs, vector_spearman
from metacompass.protein import seed_everything, write_json
from metacompass.reference_benchmark import prepare
from metacompass.structured_training import module_values
from metacompass.training_runtime import atomic_save


def centered_features(x, seen):
    mean = (x * seen).sum(0) / seen.sum(0).clip(1)
    return np.where(seen, x-mean, 0)


def training_matrices(training):
    """Give each study equal weight for trans-target discovery and within-study fit."""
    rna, residual, weights, cross = [], [], [], []
    for data in training.values():
        x = centered_features(data["x"].numpy(), data["seen"].numpy())
        y = data["residual"].numpy()
        observed = np.isfinite(y)
        y_centered = centered_features(np.nan_to_num(y),observed)
        x_scale = np.sqrt((x*x).sum(0))
        y_scale = np.sqrt((y_centered*y_centered).sum(0))
        covariance = (x.T @ y_centered) / (x_scale[:,None] * y_scale[None,:]).clip(1e-6)
        covariance *= ((observed.sum(0) >= 10) & (y_scale > 1e-5))[None,:]
        cross.append(covariance)
        rna.append(x)
        residual.append(np.where(observed,y_centered,np.nan))
        weights.append(np.full(len(x),1/len(x),dtype=np.float32))
    # Require both direction and effect size to survive cross-study averaging.
    shared=np.stack(cross).mean(0)
    np.fill_diagonal(shared,0)
    eligibility=np.isfinite(np.concatenate(residual)).sum(0)>=10
    return np.concatenate(rna),np.concatenate(residual),np.concatenate(weights),shared,eligibility


def discover(shared, neighbors):
    priorities=np.abs(shared.T).copy()
    np.fill_diagonal(priorities,-np.inf)
    if not 0 < neighbors < len(priorities):
        raise ValueError("Neighbor count must fit the fixed RNA panel")
    ids=np.argpartition(priorities,-neighbors,axis=1)[:,-neighbors:]
    return np.sort(ids,axis=-1)


def fit_groupwise(x,y,w,index,penalties):
    """Reuse one masked normal matrix per protein across all regularization candidates."""
    result={float(p):[] for p in penalties}
    n = x.shape[1]
    for ids in np.array_split(np.arange(n),int(np.ceil(n/64))):
        panel = x[:,index[ids]].transpose(1,0,2)
        measured = np.isfinite(y[:,ids].T)
        weight=measured*w
        mass=weight.sum(axis=1).clip(1e-8)
        offset=(weight[...,None]*panel).sum(1)/mass[:,None]
        target=np.nan_to_num(y[:,ids].T)
        mean=(target*weight).sum(1)/mass
        delta=panel-offset[:,None,:]
        total=weight[...,None]*delta
        xt=delta.transpose(0,2,1)
        gram=xt@total
        rhs=(xt@((target-mean[:,None])*weight)[...,None])
        eye=np.eye(index.shape[-1],dtype=np.float32)
        for p in penalties:
            value=np.linalg.solve(gram+float(p)*eye[None],rhs).squeeze(-1)
            result[float(p)].append(value)
    return {p:np.concatenate(shards).astype(np.float32) for p,shards in result.items()}


def predict(x, index, conductance):
    blocks=[]
    for ids in np.array_split(np.arange(len(index)),int(np.ceil(len(index)/128))):
        blocks.append(np.einsum("bgk,gk->bg", x[:,index[ids]], conductance[ids], optimize=True))
    return np.concatenate(blocks,axis=1)


def gene_program(y, membership):
    return module_values(torch.from_numpy(np.ascontiguousarray(y)).float(),membership).numpy()


def targets(data,membership):
    matrix=data["protein"].numpy()
    programs,_=pathway_rank_inputs(matrix,[],membership.numpy().astype(int),.5)
    return matrix,programs[0]


def score(protein_target,program_target,abundance,program):
    rho,support=vector_spearman(protein_target,[abundance],10)
    r,p=vector_spearman(program_target,[program],10)
    valid=rho[np.isfinite(rho)]
    measured=r[np.isfinite(r)]
    return (float(valid.mean()) if len(valid) else np.nan,
            float(measured.mean()) if len(measured) else np.nan,
            int(len(valid)),int(len(measured)))


def evaluate(fit,names,validation,membership,scales,weights):
    observed={n:targets(validation[n],membership) for n in names}
    y={n:validation[n]["cis"].numpy() for n in names}
    rows=[]
    for scale in scales:
        per_study=[]
        for n in names:
            result=y[n] + scale*fit[n]
            per_study.append(score(*observed[n],result,gene_program(result,membership)))
        point=np.nanmean(per_study,axis=0)
        rows.append({"scale":scale,"gene":float(point[0]),"program":float(point[1]),
                     "selection":float(point[0]*weights["gene"]+point[1]*weights["program"])})
    return rows


def train(root,fold,foundation,reference,output,config,refinement=None):
    output.mkdir(parents=True,exist_ok=False)
    cfg=json.loads(config.read_text())
    if refinement is not None:
        cfg.update(json.loads(refinement.read_text()))
    seed_everything(cfg["seed"],cfg["threads"])
    prior=torch.load(reference/"preprocessing.pt",map_location="cpu",weights_only=True)
    if prior["meta"]["cancer"]!=fold:
        raise ValueError("Reference and fold differ")
    data,paths,masks,_,meta=prepare(root,output,prior["cfg"],fold,foundation,"cpu",prior,
                                   development_only=True,include_tokens=False)
    if data["test"]:
        raise ValueError("Outer protein values cannot enter trans HPO")
    prepare_development_targets(data,masks[-1],prior["cfg"])
    x,y,w,covariance,eligible=training_matrices(data["train"])
    names=tuple(data["validation"])
    members=masks[-1][-7:]
    penalties=cfg["trans_ridge"]
    rows,candidates=[],{}
    baseline=evaluate({n:np.zeros_like(data["validation"][n]["cis"].numpy()) for n in names},
                      names,data["validation"],members,[0.0],cfg["selection_weights"])[0]
    for k in cfg["trans_neighbors"]:
        start=perf_counter()
        index=discover(covariance,k)
        grid=fit_groupwise(x,y,w,index,penalties)
        for ridge,coeff in grid.items():
            coeff[~eligible]=0
            pred={n:predict(data["validation"][n]["x"].numpy(),index,coeff) for n in names}
            for row in evaluate(pred,names,data["validation"],members,cfg["residual_scales"],cfg["selection_weights"]):
                rows.append({**row,"neighbors":k,"ridge":ridge,"elapsed_neighbors_seconds":perf_counter()-start})
            candidates[k,ridge]=(index,coeff)
        print(fold,k,len(rows),round(max(r["selection"] for r in rows),5),flush=True)
    top=max(rows,key=lambda r:r["selection"])
    idx,v=candidates[top["neighbors"],top["ridge"]]
    path=output/"trans.pt"
    atomic_save({"index":torch.from_numpy(idx),"coef":torch.from_numpy(v),"supported":torch.from_numpy(eligible)},path)
    pd.DataFrame(rows).to_csv(output/"development.csv",index=False)
    write_json(output/"selected.json",{**meta,"config_sha256":file_digest(config),"selection":top,
                                      "cis_reference":baseline,"checkpoint_sha256":file_digest(path),
                                      "refinement_sha256":file_digest(refinement) if refinement else None})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("foundation","reference","output","config"):
        p.add_argument("--"+key,required=True,type=Path)
    p.add_argument("--cancer",required=True,choices=("PDAC","GBM"))
    p.add_argument("--refinement",type=Path)
    a=p.parse_args()
    train(Path(__file__).resolve().parents[1],a.cancer,a.foundation,a.reference,a.output,a.config,a.refinement)
