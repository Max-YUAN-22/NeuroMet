"""Pretrain a tissue-balanced RNA factor basis and transfer it to CPTAC residuals."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from scipy.linalg import solve
from sklearn.utils.extmath import randomized_svd

from data_pipeline.download import file_digest
from data_pipeline.research import registry_at, study_eligible
from metacompass.architecture_search import prepare_development_targets
from metacompass.protein import seed_everything, write_json
from metacompass.reference_benchmark import build_panels, prepare
from metacompass.sprint_trans import centered_features, gene_program, score, targets
from metacompass.structured_tcga import balance_inputs
from metacompass.training_runtime import atomic_save


def prepare_basis(root, output, cfg):
    raw=root/"data/raw"
    genes,_,_,_,_=build_panels(root,registry_at(root)[0])
    existing=output/"basis.pt"
    proof_path=output/"basis.json"
    if existing.is_file():
        manifest=json.loads(proof_path.read_text())
        if file_digest(existing)!=manifest["sha256"]:
            raise ValueError("Unexpected pretrained RNA basis")
        return torch.load(existing,weights_only=True,map_location="cpu"),manifest
    rna,groups,hashes=balance_inputs(raw,study_eligible(root,raw),genes,None,cfg["seed"])
    excluded=("PAAD","GBM","LGG","UCEC","UCS")
    rows=~np.isin(groups,excluded)
    groups=groups[rows]
    if not rows.any():
        raise ValueError("No eligible RNA pretraining samples")
    x=np.log2(1+rna.loc[rows].reindex(columns=genes).to_numpy(dtype=np.float32))
    observed=np.isfinite(x)
    x=np.nan_to_num(x)
    names=np.unique(groups)
    within=x.copy()
    masses=np.empty(len(x),dtype=np.float32)
    for name in names:
        mask=groups==name
        within[mask]=centered_features(x[mask],observed[mask]).astype(np.float32)
        masses[mask]=(len(groups)/(len(names)*mask.sum()))**.5
    deviation=np.sqrt((within**2).mean(0)).clip(.15).astype(np.float32)
    v=masses[:,None]*within/deviation
    singular=cfg.get("rna_pretrain_components",192)
    _,sigma,axes=randomized_svd(v,n_components=singular,n_iter=4,random_state=cfg["seed"])
    global_mean=(x*observed).sum(0)/observed.sum(0).clip(1)
    matrix=np.ascontiguousarray(axes.T,dtype=np.float32)
    state={"axes":torch.from_numpy(matrix),"mean":torch.from_numpy(global_mean).float(),
           "std":torch.from_numpy(deviation),"observed":torch.from_numpy(observed.any(0))}
    atomic_save(state,existing)
    manifest={"sha256":file_digest(existing),"sources":hashes,"excluded_cancer_codes":list(excluded),
              "train_cases":int(rows.sum()),"excluded_by_cancer":int((~rows).sum()),
              "blocking_policy":"Exclude CPTAC case IDs before RNA fitting",
              "counts":{str(n):int((groups==n).sum()) for n in names},
              "genes_mapped":int(observed.any(0).sum()),
              "rna_components":singular,"first_singular_value":float(sigma[0])}
    write_json(proof_path,manifest)
    print("TCGA",manifest["train_cases"],"tumors",len(names),"cancer groups",flush=True)
    return state,manifest


def projection(data,storage,basis):
    source=data["x"]*storage["scale"]+storage["center"]
    present=data["seen"] & basis["observed"]
    shaped=((source-basis["mean"])/basis["std"]).masked_fill(~present,0)
    return (shaped @ basis["axes"]).numpy()


def design(training,storage,basis,membership):
    triples=[]
    for d in training.values():
        x=projection(d,storage,basis)
        x=x-x.mean(0)
        prog=targets(d,membership)[1]
        out=np.concatenate([d["residual"].numpy(),prog],axis=1)
        measured=np.isfinite(out)
        z=centered_features(np.nan_to_num(out),measured).astype(np.float32)
        triples.append((x,np.where(measured,z,np.nan),np.full(len(x),1/len(x),dtype=np.float32)))
    return [np.concatenate(cols) for cols in zip(*triples,strict=True)]


def train_fold(root,fold,foundation,reference,output,cfg,basis,basis_manifest,config,refinement=None):
    output.mkdir(parents=True,exist_ok=False)
    storage=torch.load(reference/"preprocessing.pt",weights_only=True,map_location="cpu")
    if storage["meta"]["cancer"]!=fold:
        raise ValueError("Reference fold mismatch")
    data,_,masks,_,meta=prepare(root,output,storage["cfg"],fold,foundation,"cpu",storage,
                               development_only=True,include_tokens=False)
    prepare_development_targets(data,masks[-1],storage["cfg"])
    membership=masks[-1][-7:]
    names=list(data["validation"])
    rows=[]
    normalizers={}
    x,y,weight=design(data["train"],storage,basis,membership)
    support=(np.isfinite(y)*weight[:,None]).sum(0)/weight.sum()
    valid=support>=.1
    y=np.nan_to_num(y)/support.clip(.2)[None,:]**.5
    q={n:projection(data["validation"][n],storage,basis) for n in names}
    truth={n:targets(data["validation"][n],membership) for n in names}
    for k in cfg.get("rna_transfer_components",(32,96,192)):
        start=perf_counter()
        z=x[:,:k]
        scale=np.sqrt((weight[:,None]*z**2).sum(0)/weight.sum()).clip(.1)
        z=z/scale
        left=z.T@(z*weight[:,None])
        right=z.T@(y*weight[:,None])
        for penalty in cfg.get("rna_transfer_penalties",(.5,2.,8.)):
            coef=solve(left+penalty*np.eye(k,dtype=np.float32),right,assume_a="pos")/scale[:,None]
            coef[:,~valid]=0
            normalizers[k,penalty]=coef
            effects={n:q[n][:,:k]@coef for n in names}
            for amount in (.5,1.0,1.5,2.0):
                for program_weight in (0,.5,1.):
                    observations=[]
                    for n in names:
                        result=data["validation"][n]["cis"].numpy()+amount*effects[n][:,:-7]
                        p=(1-program_weight)*gene_program(result,membership)+program_weight*effects[n][:,-7:]
                        observations.append(score(*truth[n],result,p))
                    point=np.nanmean(observations,axis=0)
                    rows.append({"components":k,"penalty":penalty,"scale":amount,"program_mix":program_weight,
                                 "gene":float(point[0]),"program":float(point[1]),
                                 "selection":float(cfg["selection_weights"]["gene"]*point[0]+cfg["selection_weights"]["program"]*point[1]),
                                 "seconds":perf_counter()-start})
        print(fold,k,round(max(z["selection"] for z in rows),5),flush=True)
    choice=max(rows,key=lambda z:z["selection"])
    path=output/"transfer.pt"
    atomic_save({"basis":basis,"coef":torch.from_numpy(normalizers[choice["components"],choice["penalty"]]),
                 "selected":choice},path)
    pd.DataFrame(rows).to_csv(output/"development.csv",index=False)
    write_json(output/"selected.json",{**meta,"selection":choice,"config_sha256":file_digest(config),
                                      "tcga_pretraining":basis_manifest,"checkpoint_sha256":file_digest(path),
                                      "refinement_sha256":file_digest(refinement) if refinement else None})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("output","config"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--refinement",type=Path)
    a=p.parse_args()
    root=Path(__file__).resolve().parents[1]
    cfg=json.loads(a.config.read_text())
    if a.refinement is not None:
        cfg.update(json.loads(a.refinement.read_text()))
    seed_everything(cfg["seed"],cfg["threads"])
    a.output.mkdir(parents=True,exist_ok=True)
    basis,proof=prepare_basis(root,a.output,cfg)
    for cancer in ("PDAC","GBM"):
        name=cancer.lower()
        train_fold(root,cancer,root/f"artifacts/generalization/{name}/foundation/metabolic_foundation.pt",
                   root/f"artifacts/reference-architectures/{name}",a.output/name,cfg,basis,proof,a.config,a.refinement)


if __name__=="__main__":
    main()
