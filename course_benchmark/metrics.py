"""Common-support target scores and paired donor-block intervals."""
from collections import defaultdict
from dataclasses import dataclass, replace

import numpy as np
from scipy.stats import t

from metacompass.metabolic_program_compare import WeightedRanks, donor_draws

MIN_DONORS=8


@dataclass
class Panel:
    name: str
    study: str
    task: str
    donors: np.ndarray
    targets: np.ndarray
    verified: np.ndarray
    values: np.ndarray
    predictions: dict
    assay_units: bool=False
    bootstrap_donors: np.ndarray | None=None


def collapse_donors(panel):
    """Aggregate forecast and truth over the same measured, model-supported specimens."""
    profiles, mask=paired_values(panel)
    donors,index=np.unique(panel.donors,return_inverse=True)
    data=np.full((len(donors),profiles.shape[1],profiles.shape[2]),np.nan)
    for i in range(len(donors)):
        subset=profiles[index==i]
        measured=mask[index==i].any(0)
        if measured.any():
            data[i,measured]=np.nanmedian(subset[:,measured],axis=0)
    return replace(panel,donors=donors,values=data[:,:,0],
                   bootstrap_donors=None, predictions=dict(zip(panel.predictions,np.moveaxis(data[:,:,1:],2,0),strict=True)))


def paired_values(panel):
    shape=(len(panel.donors),len(panel.targets))
    values=np.stack([panel.values,*panel.predictions.values()],axis=-1)
    if values.shape[:2]!=shape or np.isinf(values).any() or (panel.donors=="").any():
        raise ValueError(f"Incompatible coordinates or nonfinite encoding in {panel.name}")
    observed=np.isfinite(values).all(-1)
    return np.where(observed[:,:,None],values,np.nan),observed


def support(panel, truth, observed, verified):
    _,key=np.unique(panel.donors,return_inverse=True)
    linked=np.zeros((key.max()+1,len(panel.targets)),bool)
    np.logical_or.at(linked,key,observed)
    with np.errstate(invalid="ignore"):
        high=np.where(observed,truth,-np.inf).max(0)
        low=np.where(observed,truth,np.inf).min(0)
    return (linked.sum(0)>=MIN_DONORS)&(high>low)&(panel.verified if verified else True)


def bh(p):
    p=np.asarray(p)
    order=np.argsort(p)
    q=np.minimum.accumulate((p[order]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1]
    out=np.empty_like(p)
    out[order]=np.minimum(q,1)
    return out


def two_sided_rank_p(n,rho):
    stat=rho*np.sqrt(max(0,n-2)/max(1e-15,1-rho*rho))
    p=2*t.sf(abs(stat),n-2)
    return p


def panel_result(panel, draws, *, reference, chemically_verified, infer_bh):
    values,observed=paired_values(panel)
    keep=support(panel,values[:,:,0],observed,chemically_verified)
    if not keep.any():
        return [],{}
    y=values[:,keep,0]
    valid=observed[:,keep]
    predict={m:values[:,keep,j+1] for j,m in enumerate(panel.predictions)}
    target_rank=WeightedRanks(y,valid)
    method_ranks={m:WeightedRanks(z,valid) for m,z in predict.items()}
    point=target_rank.normalized(valid[None])
    effects={m:[] for m in predict}
    for start in range(0,len(draws),32):
        mass=draws[start:start+32,:,None]*valid[None]
        actual=target_rank.normalized(mass)
        anchor=method_ranks[reference].normalized(mass)
        for m,ranks in method_ranks.items():
            effect = np.zeros(len(mass)) if m == reference else (actual*(ranks.normalized(mass)-anchor)).sum(1).mean(1)
            effects[m].append(effect)
    delta={m:np.concatenate(v) for m,v in effects.items() if v}
    rows=[]
    for m,ranks in method_ranks.items():
        rhos=(point*ranks.normalized(valid[None])).sum(1)[0]
        for i,(target,rho) in enumerate(zip(panel.targets[keep],rhos,strict=True)):
            mask=valid[:,i]
            a,b=y[mask,i],predict[m][mask,i]
            rho=float(np.clip(rho,-1,1))
            row={"panel":panel.name,"study":panel.study,"task":panel.task,"method":m,"target":str(target),
                 "rho":rho,"n":int(mask.sum()),"donors":len(set(panel.donors[mask])),
                 "p":float(two_sided_rank_p(len(a),rho)) if infer_bh else None}
            if panel.assay_units:
                row.update(pearson=float(np.corrcoef(a,b)[0,1]) if np.ptp(b)>0 else None,
                           mae=float(np.abs(a-b).mean()),r2=float(1-((a-b)**2).sum()/((a-a.mean())**2).sum()))
            rows.append(row)
    return rows,delta


def mean(values):
    return float(np.mean(values)) if len(values) else None


def evaluate(panels, *, reference="Ridge", boot=2000, infer_bh=True, extra_pairs=()):
    clusters = {}
    for p in panels:
        block = p.donors if p.bootstrap_donors is None else p.bootstrap_donors
        if block.shape != p.donors.shape or (block == "").any():
            raise ValueError(f"Invalid bootstrap donor axis in {p.name}")
        clusters[p.name] = block
    draws,_=donor_draws(clusters,{p.name:p.study for p in panels},boot,3019)
    out={"targets":[],"studies":[],"macro":[],"contrasts":[]}
    for endpoint in ("all","verified"):
        groups=defaultdict(list)
        effects=defaultdict(list)
        for panel in panels:
            rows,delta=panel_result(panel,draws[panel.name],reference=reference,
                               chemically_verified=endpoint=="verified",infer_bh=infer_bh)
            count={m:sum(r["method"]==m for r in rows) for m in panel.predictions}
            for row in rows:
                row["endpoint"]=endpoint
                groups[row["study"],row["task"],row["method"]].append(row)
            for m,values in delta.items():
                effects[panel.study,panel.task,m].append((values,count[m]))
        macro=defaultdict(list)
        macro_boot=defaultdict(list)
        for (study,task,m),r in groups.items():
            ref=groups[study,task,reference]
            values=[v["rho"] for v in r]
            adj=bh([v["p"] for v in r]) if infer_bh else [None]*len(r)
            for item,q in zip(r,adj,strict=True):
                item["q"]=None if q is None else float(q)
            assisted=effects[study,task,m]
            effect=np.average([v for v,n in assisted],weights=[n for v,n in assisted],axis=0) if assisted else []
            point={"endpoint":endpoint,"study":study,"task":task,"method":m,
                   "mean_rho":mean(values),"median_rho":float(np.median(values)),
                   "targets":len(values),"observations":sum(v["n"] for v in r),
                   "positive_bh_fraction":mean([v["rho"]>0 and v["q"]<.1 for v in r]) if infer_bh else None,
                   "paired_delta":mean(values)-mean([v["rho"] for v in ref]),
                   "paired_ci95":np.quantile(effect,[.025,.975]).tolist() if len(effect) else None}
            out["studies"].append(point)
            out["targets"].extend(r)
            macro[task,m].append(point)
            if len(effect):
                macro_boot[task,m].append(effect)
        for (task,m),stats in macro.items():
            fx=macro_boot[task,m]
            summary={"endpoint":endpoint,"task":task,"method":m,"studies":len(stats),
                     "targets":sum(r["targets"] for r in stats),"observations":sum(r["observations"] for r in stats),
                     "paired_ci95":np.quantile(np.mean(fx,axis=0),[.025,.975]).tolist() if fx else None}
            for metric in ("mean_rho","median_rho","positive_bh_fraction","paired_delta"):
                summary[metric]=mean([r[metric] for r in stats if r[metric] is not None])
            out["macro"].append(summary)
        for model, comparator in extra_pairs:
            for task in sorted({p.task for p in panels}):
                for study in (*sorted({p.study for p in panels if p.task==task}), "study_macro"):
                    if study == "study_macro":
                        a,b=macro[task,model],macro[task,comparator]
                        x,y=macro_boot[task,model],macro_boot[task,comparator]
                    else:
                        points={r["method"]:r for r in out["studies"] if r["endpoint"]==endpoint
                                and r["task"]==task and r["study"]==study}
                        if model not in points or comparator not in points:
                            continue
                        a,b=[points[model]],[points[comparator]]
                        grouped=[effects[study,task,m] for m in (model,comparator)]
                        x,y=([np.average([v for v,n in g],weights=[n for v,n in g],axis=0)] if g else [] for g in grouped)
                    if not a or not b:
                        continue
                    delta = np.mean([r["mean_rho"] for r in a])-np.mean([r["mean_rho"] for r in b])
                    ci = np.quantile(np.mean(x,axis=0)-np.mean(y,axis=0),[.025,.975]).tolist() if x and y else None
                    out["contrasts"].append({"endpoint":endpoint,"study":study,"task":task,"method":model,
                        "reference":comparator,"paired_delta":float(delta),"paired_ci95":ci,
                        "targets":sum(r["targets"] for r in a),"observations":sum(r["observations"] for r in a)})
    return out
