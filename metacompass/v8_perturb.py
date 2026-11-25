"""Aggregate measured human cell-line counts and train matched-control RNA response models."""
import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import re
import time

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import rankdata
import torch
import torch.nn.functional as F

from data_pipeline.download import file_digest
from metacompass.v71_data import json_write
from metacompass.v71_train import atomic_save
from metacompass.v8_train import autocast
from models.metabolic_v8 import GeneStream, MetabolicStates, Transition, V8Config


def values(obj):
    """Decode AnnData dataframe and categorical encodings without loading expression."""
    if hasattr(obj,"keys"):
        return values(obj["categories"])[obj["codes"][:].clip(0)]
    data=obj[:]
    return data.astype(str) if data.dtype.kind in "OSU" else data


def indexed(group):
    index=group.attrs.get("_index","_index")
    return values(group[index])


def expression_blocks(x, size=1024):
    if hasattr(x,"keys"):
        if x.attrs.get("encoding-type") not in {"csr_matrix",b"csr_matrix"}:
            raise ValueError("Streamed counts require row-oriented CSR input")
        n,g=map(int,x.attrs["shape"])
        pointer=x["indptr"][:]
        for start in range(0,n,size):
            end=min(n,start+size)
            a,b=pointer[start],pointer[end]
            yield start,sparse.csr_matrix((x["data"][a:b],x["indices"][a:b],pointer[start:end+1]-a),(end-start,g))
    else:
        for start in range(0,x.shape[0],size):
            yield start,sparse.csr_matrix(x[start:start+size])


def collect_counts(x, group, n_groups, cell_counts=None):
    sums=None
    for start,block in expression_blocks(x):
        codes=group[start:start+block.shape[0]]
        use=np.flatnonzero(codes>=0)
        if not len(use):
            continue
        active=block[use].astype(np.float64)
        if cell_counts is not None:
            n=cell_counts[start+use]
            active=active.multiply(n[:,None]).tocsr()
        counts=active.data
        if (not np.isfinite(counts).all() or (counts<0).any()
                or not np.allclose(counts,np.rint(counts),atol=.0002,rtol=1e-7)):
            raise ValueError("AnnData X does not recover integer counts under this source contract")
        active.data=np.rint(counts).astype(np.int64)
        assignment=sparse.csr_matrix((np.ones(len(use),np.int64),(codes[use],np.arange(len(use)))),
                                    shape=(n_groups,len(use)))
        update=assignment @ active
        sums=update if sums is None else sums+update
    if sums is None:
        raise ValueError("No retained count observations")
    return sums


def normalize_counts(counts):
    return np.log1p(counts*1.e6/np.maximum(1.,counts.sum(-1,keepdims=True)))


def held_gene(key,seed):
    return hashlib.sha256(f"meta-v8-perturb/{seed}/{key}".encode()).digest()[0]<51


def prepare(path, axis_file, annotation, out, target_col, batch_col, controls, genes_col=None,
            cell_counts=None, min_cells=8, seed=3019, author_means=False):
    import h5py

    original=pd.read_csv(annotation,dtype=str).dropna(subset=["gene_name","ensid"])
    pairs=original[["gene_name","ensid"]].drop_duplicates()
    symbols=pairs[~pairs.gene_name.duplicated(keep=False)].set_index("gene_name").ensid.to_dict()
    axis=json.loads(Path(axis_file).read_text())["bulk_axis"]
    lookup={gene:i for i,gene in enumerate(axis)}
    with h5py.File(path,"r") as f:
        obs,var=f["obs"],f["var"]
        targets=values(obs[target_col]).astype(str)
        batches=values(obs[batch_col]).astype(str) if batch_col else np.repeat("documented_pooled_screen",len(targets))
        row_cells=np.nan_to_num(values(obs[cell_counts]),nan=0.).astype(np.int64) if cell_counts else np.ones(len(targets),np.int64)
        if author_means and not cell_counts:
            raise ValueError("Author means require the author filtered-cell denominator")
        author_controls=values(obs["core_control"]).astype(bool) if author_means else None
        unfiltered=int(values(obs["num_cells_unfiltered"]).sum()) if author_means else None
        genes=values(var[genes_col]) if genes_col else indexed(var)
        gene_ids=[symbols.get(g,str(g).split(".")[0]) for g in genes]
        duplicated={g for g,n in pd.Series(gene_ids).value_counts().items() if n>1}
        selected=np.array([i for i,g in enumerate(gene_ids) if g in lookup and g not in duplicated])
        feature_positions=np.array([lookup[gene_ids[i]] for i in selected])
        groups={}
        inverse=np.full(len(targets),-1,dtype=np.int64)
        eligible_cells={}
        control_set={x.casefold() for x in controls}
        known_targets={}
        for row,(target,batch,n) in enumerate(zip(targets,batches,row_cells,strict=True)):
            control=target.casefold() in control_set
            gene=symbols.get(target,target.split(".")[0])
            if author_means:
                control=author_controls[row] and target.endswith("_non-targeting_non-targeting_non-targeting")
                match=re.search(r"(ENSG[0-9]{11})$",target)
                gene=match.group(1) if match else ""
            if n<=0 or (not control and gene not in lookup):
                continue
            key=(batch,"__matched_control__" if control else gene)
            if key not in groups:
                groups[key]=len(groups)
            inverse[row]=groups[key]
            eligible_cells[key]=eligible_cells.get(key,0)+int(n)
            if not control:
                known_targets[gene]=target
        summed=collect_counts(f["X"],inverse,len(groups),row_cells if author_means else None)
    records, control_groups, sizes=[],{},[]
    for (context,target),i in groups.items():
        matching=(context,"__matched_control__")
        if target==matching[1] or matching not in groups:
            continue
        n,m=eligible_cells[(context,target)],eligible_cells[matching]
        if min(n,m)<min_cells:
            continue
        control_groups.setdefault(context,len(control_groups))
        records.append((i,context,target))
        sizes.append((n,m))
    if not records:
        raise ValueError("No conditions match screen controls with the requested count threshold")
    all_values=normalize_counts(summed.toarray().astype(np.float32))
    base=np.stack([all_values[groups[(k,"__matched_control__")],selected] for k in control_groups])
    condition=np.array([control_groups[k] for _,k,_ in records],np.int64)
    post=np.stack([all_values[i,selected] for i,_,_ in records])
    target=np.array([lookup[g] for _,_,g in records],np.int64)
    reserved=np.array([held_gene(g,seed) for _,_,g in records])
    if not reserved.any() or reserved.all():
        raise ValueError("No valid target-disjoint split")
    difference=post-base[condition]
    # Select variable response genes using training conditions only.
    chosen=np.argsort(-difference[~reserved].std(0),kind="stable")[:512]
    y=difference[:,chosen]
    response_axis=feature_positions[chosen]
    own=target[:,None]==response_axis
    y[own]=np.nan
    out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/"conditions.npz",base=base,axes=feature_positions,condition=condition,target=target,
                        held=reserved,y=y,response_axis=response_axis,cells=np.asarray(sizes),vocabulary=np.asarray(axis))
    receipt={"input":Path(path).name,"sha256":file_digest(path),"source_rows":len(targets),
             "source_cells":int(row_cells.sum()) if cell_counts else None,
             "source_unfiltered_cells":unfiltered,
             "condition_cell_counts_available":cell_counts is not None,
             "measured_noncontrol_records":len(records),"unique_targets":len(set(target)),
             "fit_conditions":int((~reserved).sum()),"held_conditions":int(reserved.sum()),
             "fit_targets":int(len(set(target[~reserved]))),"held_targets":int(len(set(target[reserved]))),
             "matched_control_groups":len(control_groups),"transcriptomic_features":len(selected),
             "response_genes_fitted":len(chosen),"response_units":"difference of ln(1 + pseudobulk CPM)",
             "intervention":"single-target measured human cell-line CRISPRi","design_batch_field":batch_col,
             "target_symbol_field":target_col,"direct_cis_excluded":True,
             "author_averages_reconstructed_as_cell_weighted_counts":author_means}
    json_write(out/"conditions.json",receipt)
    return receipt


def scalar_metrics(pred,y):
    present=np.isfinite(y)
    d=np.where(present,y,0.)
    p=np.where(present,pred,0.)
    denom=(np.square(d).sum(1)*np.square(p).sum(1))**.5
    sims=np.divide((d*p).sum(1),denom,out=np.zeros(len(y)),where=denom>1e-8)
    return {"rmse":float(np.sqrt((np.square(d-p)).sum()/present.sum())),
            "row_cosine":float(sims.mean()),
            "signed_nonzero_accuracy":float(((np.sign(d)==np.sign(p))&present&(abs(d)>.10)).sum()/
                                           max(1,(present&(abs(d)>.10)).sum()))}


def coexpression_reference(directory, vocabulary, dimensions=48):
    manifest=json.loads((directory/"manifest.json").read_text())
    if manifest["bulk_axis"]!=vocabulary:
        raise ValueError("Perturbation and RNA-reference gene axes differ")
    with np.load(directory/"split.npz",allow_pickle=False) as f:
        fit=np.flatnonzero(~f["held"])
    matrix=np.load(directory/"bulk.npy",mmap_mode="r")
    projection=np.random.default_rng(1337).standard_normal((len(fit),dimensions)).astype(np.float32)
    result=np.zeros((len(vocabulary),dimensions),np.float32)
    for start in range(0,len(result),512):
        x=matrix[fit,start:start+512]
        n=np.isfinite(x).sum(0).clip(1)
        location=np.nansum(x,axis=0)/n
        x=np.where(np.isfinite(x),x-location,0.).astype(np.float32)
        scale=np.sqrt(np.square(x).sum(0)/n).clip(.01)
        result[start:start+x.shape[1]]=(((x/scale).astype(np.float32).T @ projection)/
                                        np.sqrt(len(fit))).astype(np.float32)
    return result


def train(infile,out,config,device,updates,batch,seed,rna_reference=None):
    rng=np.random.default_rng(seed)
    torch.manual_seed(seed)
    with np.load(infile,allow_pickle=False) as p:
        data={k:p[k] for k in p.files}
    held=data["held"]
    fit,query=np.flatnonzero(~held),np.flatnonzero(held)
    baseline=np.where(np.isfinite(data["y"][fit]),data["y"][fit],0.).sum(0)/np.isfinite(data["y"][fit]).sum(0).clip(1)
    n_genes=len(data["vocabulary"])
    width=data["base"].shape[1]
    positions=torch.as_tensor(data["axes"],device=device)
    gs=GeneStream(n_genes,config.width,1).to(device)
    ms=MetabolicStates(config).to(device)
    transition=Transition(config,outputs=data["y"].shape[1]).to(device)
    combination=torch.nn.ModuleDict({"gene":gs,"latent":ms,"transition":transition})
    anchor=None
    if rna_reference is not None:
        from sklearn.linear_model import Ridge
        descriptor=coexpression_reference(rna_reference,data["vocabulary"].tolist())
        anchor=torch.from_numpy(descriptor).to(device)
        combination["anchor"]=torch.nn.Sequential(torch.nn.Linear(descriptor.shape[1],config.width),
            torch.nn.LayerNorm(config.width)).to(device)
        fit_target=data["y"][fit]
        regression=Ridge(alpha=40.).fit(descriptor[data["target"][fit]],np.where(np.isfinite(fit_target),fit_target,baseline))
        ridge=regression.predict(descriptor[data["target"][query]])
    prior=torch.as_tensor(baseline,device=device,dtype=torch.float32)
    opt=torch.optim.AdamW(combination.parameters(),lr=.0006,weight_decay=.02)
    measured_base = np.isfinite(data["base"])
    if measured_base.all():
        basic=rankdata(data["base"],axis=1).astype(np.float32)/(width+1)
    else:
        raw_rank = rankdata(data["base"],axis=1,nan_policy="omit").astype(np.float32)
        basic = np.where(measured_base, raw_rank/(measured_base.sum(1,keepdims=True)+1), .5).astype(np.float32)
    history, visits, since_training=[],set(),[]
    start=time.monotonic()
    index=[]
    ydev=data["y"][query]

    def predict(part):
        conditions=data["condition"][part]
        unique,repeated=np.unique(conditions,return_inverse=True)
        vals=torch.as_tensor(np.nan_to_num(data["base"][unique]),device=device)
        rank=torch.as_tensor(2*basic[unique]-1,device=device)
        seen=torch.as_tensor(measured_base[unique],device=device)
        dynamic=gs(vals,rank,torch.zeros_like(vals),seen,indices=positions)
        z=ms(dynamic,seen)[torch.as_tensor(repeated,device=device)]
        ids=torch.as_tensor(data["target"][part],device=device)
        target=(gs.identities(ids) if anchor is None else combination["anchor"](anchor[ids]))
        design=z.new_zeros((len(part),4))
        design[:,0]=1.
        delta,scale=transition(z,target,design)
        return (delta,scale) if anchor is None else (prior+.5*delta,scale)

    for step in range(updates):
        if not index:
            rows=rng.permutation(fit)
            index=list(reversed([rows[i:i+batch] for i in range(0,len(rows),batch)]))
        part=index.pop()
        target=torch.as_tensor(data["y"][part],device=device)
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"]=.0006*min(1.,(step+1)/40)*(.2+.8*(1+math.cos(math.pi*step/updates))/2)
        with autocast(device):
            p,scale=predict(part)
            measured=torch.isfinite(target)
            truth=torch.where(measured,target,0.).float()
            p=p.float()*measured
            H=F.smooth_l1_loss(p,truth,reduction="none")*torch.exp(-scale.float())+.5*scale
            loss=(H*measured).sum()/measured.sum().clamp_min(1)+.2*(1-F.cosine_similarity(p,truth)).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(combination.parameters(),2.,error_if_nonfinite=True)
        opt.step()
        visits.update(part.tolist())
        since_training.append(float(loss.detach()))
        if (step+1)%200==0 or step+1==updates:
            combination.eval()
            with torch.inference_mode(),autocast(device):
                forecast=np.concatenate([predict(rows)[0].float().cpu().numpy()
                                         for rows in np.array_split(query,math.ceil(len(query)/batch))])
            combination.train()
            entry={"updates":step+1,"objective":float(np.mean(since_training)),
                   "actual_fit_conditions_seen":len(visits),"seconds":time.monotonic()-start,
                   "held_target_metrics":scalar_metrics(forecast,ydev)}
            since_training.clear()
            history.append(entry)
            print(entry,flush=True)
            atomic_save({"config":asdict(config),"axis":data["vocabulary"].tolist(),
                         "gene":{k:v.cpu() for k,v in gs.state_dict().items()},
                         "latent":{k:v.cpu() for k,v in ms.state_dict().items()},
                         "transition":{k:v.cpu() for k,v in transition.state_dict().items()},
                         "target_conditioner":{k:v.cpu() for k,v in combination["anchor"].state_dict().items()} if anchor is not None else None,
                         "target_descriptor":anchor.cpu() if anchor is not None else None,
                         "response_offset":prior.cpu() if anchor is not None else None,
                         "response_axis":data["response_axis"].tolist()},out/"perturbation.pt")
            baselines={"zero_change":scalar_metrics(np.zeros_like(ydev),ydev),
                       "training_mean_change":scalar_metrics(np.broadcast_to(baseline,ydev.shape),ydev)}
            if anchor is not None:
                baselines["coexpression_ridge"]=scalar_metrics(ridge,ydev)
            json_write(out/"learning.json",{"history":history,"baselines":baselines,"device":str(device),
                "rna_coexpression_fit_only":rna_reference is not None,
                "seed":seed,"parameters":{part:sum(p.numel() for p in mod.parameters()) for part,mod in combination.items()}})
    return history


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    build=sub.add_parser("prepare")
    for key in ("input","axis","annotation","out"):
        build.add_argument("--"+key,required=True,type=Path)
    build.add_argument("--target-column",required=True)
    build.add_argument("--control",action="append",required=True)
    build.add_argument("--batch-column")
    build.add_argument("--gene-column")
    build.add_argument("--cell-count-column")
    build.add_argument("--min-cells",type=int,default=8)
    build.add_argument("--replogle-author-averages",action="store_true")
    run=sub.add_parser("train")
    run.add_argument("--input",type=Path,required=True)
    run.add_argument("--out",type=Path,required=True)
    run.add_argument("--device",default="cpu")
    run.add_argument("--updates",type=int,default=1400)
    run.add_argument("--batch",type=int,default=16)
    run.add_argument("--threads",type=int,default=6)
    run.add_argument("--seed",type=int,default=3019)
    run.add_argument("--rna-reference",type=Path,help="Use training-fold coexpression descriptors and a mean-centered response")
    cfg=p.parse_args()
    if cfg.command=="prepare":
        print(json.dumps(prepare(cfg.input,cfg.axis,cfg.annotation,cfg.out,cfg.target_column,
            cfg.batch_column,cfg.control,cfg.gene_column,cfg.cell_count_column,cfg.min_cells,
            author_means=cfg.replogle_author_averages),indent=2))
    else:
        torch.set_num_threads(cfg.threads)
        cfg.out.mkdir(parents=True,exist_ok=True)
        train(cfg.input,cfg.out,V8Config(64,32,4,2,2),torch.device(cfg.device),cfg.updates,cfg.batch,cfg.seed,
              cfg.rna_reference)


if __name__=="__main__":
    main()
