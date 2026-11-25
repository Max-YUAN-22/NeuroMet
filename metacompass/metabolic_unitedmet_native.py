"""Run frozen UnitedMet rotations through separate blinded prediction and scoring jobs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from threadpoolctl import threadpool_limits

from metacompass.metabolic_external_audit import RENAL
from metacompass.metabolic_formal_residual import choose_ridge, grouped_splits, scale, transform
from metacompass.metabolic_paper_evaluate import exact_roles, ridge_predict, score
from metacompass.metabolic_paper_gpr import native_prior
from metacompass.v6_baselines import features, kernel_predict, kernels
from metacompass.v71_data import json_write
from metacompass.v71_train import correlation

SCOPES = ("paper_specimen", "strict_donor")
def cohort_packets(folder):
    packets = {}
    for study in RENAL:
        path = folder/f"{study}.rna-only.npz"
        with np.load(path,allow_pickle=False) as f:
            if set(f.files) != {"x","genes","study","sample","donor","target_axis","assay_header_member"}:
                raise ValueError("RNA-only packet has an unexpected payload")
            packets[study] = dict(f)
    axis = packets["CPTAC"]
    if any(not np.array_equal(pkt[k],axis[k]) for k in ("genes","target_axis") for pkt in packets.values()):
        raise ValueError("The author RNA or assay axes are inconsistent")
    return packets


def native_rows(packets, query, scope):
    if scope == "paper_specimen":
        return {study:np.ones(len(p["sample"]),bool) for study,p in packets.items()}
    q = set(packets[query]["donor"])-{""}
    use = {study:np.array([bool(d) and (study==query or d not in q) for d in p["donor"]])
           for study,p in packets.items()}
    exact_roles([d for study,p in packets.items() if study!=query for d in p["donor"][use[study]]],[],q)
    return use


def get_raw_assay(path, packet, author_link):
    columns = list(packet["target_axis"][packet["assay_header_member"]])
    frame = pd.read_csv(path,index_col=0,usecols=lambda c: c in columns or c in ("Unnamed: 0","MetabID"))
    by_met = {v:hashlib.sha256(k.encode()).hexdigest() for k,v in author_link.items()}
    ids = [by_met[k] for k in frame.index.astype(str)]
    if len(ids) != len(set(ids)) or set(ids)!=set(packet["sample"]):
        raise ValueError("Source RNA/assay specimen membership differs")
    if set(frame.columns)!=set(columns):
        raise ValueError("Source target axis differs from its frozen header")
    frame.index=ids
    return frame.reindex(index=packet["sample"],columns=packet["target_axis"]).to_numpy(dtype=float)


def fit_unitedmet(packets, measurements, query, settings):
    import pyro
    import torch
    from Performance_Benchmarking.scripts.data_processing import tic_normalization_across
    from Performance_Benchmarking.scripts.pyro_model import generate_pyro_data, run_pyro_svi, pyro_posterior

    cohort_sizes = [len(p["x"]) for p in packets.values()]
    b = np.repeat(np.arange(len(RENAL)),cohort_sizes)
    edges = np.r_[0,np.cumsum(cohort_sizes)]
    query_idx = tuple(RENAL).index(query)
    q = packets[query]
    if set(measurements) != set(packets) - {query}:
        raise ValueError("Provide exactly the three reference assays; query outcomes must stay absent")
    ref_present = np.isfinite(np.vstack(list(measurements.values()))).any(0)
    support = ref_present & q["assay_header_member"]
    width = len(support)
    values = [
        np.full((len(p["x"]),width),np.nan) if study==query else
        tic_normalization_across(measurements[study],np.zeros(len(p["x"]),dtype=int))
        for study,p in packets.items()
    ]
    y = np.vstack(values)
    active = np.isfinite(y).any(0)
    axis = np.column_stack([y[:,active],np.vstack([p["x"] for p in packets.values()])])
    n, j, k, obs, orders, _, _ = generate_pyro_data(axis,settings["latent_dimension"],len(RENAL),b)
    if np.any(obs[query_idx,:int(active.sum())]):
        raise ValueError("Query outcomes reached the UnitedMet likelihood")
    if not support.any():
        raise ValueError("No reference-supported query targets")
    pyro.clear_param_store()
    torch.manual_seed(settings["seed"])
    w,ws,h,hs,loss = run_pyro_svi(n,j,k,len(RENAL),edges[:-1],edges[1:],obs,orders,
                                n_steps=settings["max_steps"],lr=settings["learning_rate"])
    with tempfile.TemporaryDirectory() as tmp:
        # The author's posterior subsets by the length of met_names, ignoring the
        # index values. Generate the full active assay axis and select by position.
        names=q["target_axis"][active].tolist()
        _,mean,_ = pyro_posterior(w,ws,h,hs,len(RENAL),edges[:-1],edges[1:],False,names,tmp,
                                  settings["seed"],num_samples=settings["posterior_draws"])
    matrix = np.full((len(q["sample"]),width),np.nan)
    matrix[:,support] = -mean[edges[query_idx]:edges[query_idx+1],:][:,support[active]]
    if not np.isfinite(matrix[:,support]).all() or not np.isfinite(loss).all():
        raise ValueError("Nonfinite SVI forecast or evidence bound")
    return matrix,{"settings":settings,"updates":len(loss),"loss":list(map(float,loss)),
                   "scored_candidate_targets":int(support.sum()),"query_observed_feature_terms":int(
                        (obs[query_idx,:int(active.sum())]>0).sum())}


def reference_ranks(raw):
    from Performance_Benchmarking.scripts.data_processing import tic_normalization_across
    y=tic_normalization_across(raw,np.zeros(len(raw),dtype=int))
    finite=np.isfinite(y)
    n=finite.sum(0)
    return (rankdata(y,axis=0,nan_policy="omit")-.5)/np.maximum(n,1)


def metaridge_rna(ref,q,anchor):
    """Existing MetaRidge view grid restricted to RNA rank/RBF views; no upstream features."""
    x,y,d = ref["x"],ref["y"],ref["donor"]
    reference=(anchor["view"],anchor["penalty"])
    scores={}
    extras=(("log","rank",.25),("log","rank",1.),("log","rbf",.25),("log","rbf",1.),
            ("rank","rbf",.25),("rank","rbf",1.))
    from metacompass.metabolic_formal_residual import RIDGE
    from metacompass.metabolic_fast import add_kernels

    def bank(x,v):
        raw,test,_=features(x,v,"log")
        a,b,_=features(x,v,"rank")
        return {"log":kernels(raw,test,"linear"),"rank":kernels(a,b,"linear"),
                "rbf":kernels(raw,test,"rbf")}

    def solve(gram, y, ids, strengths):
        return kernel_predict(*gram,y,np.repeat("reference",len(y)),ids,np.isfinite(y).sum(0)>=8,
                              strengths,minimum=8)

    for fit,val in grouped_splits(d,"unitedmet-metaridge-inner",count=3):
        kernels_=bank(x[fit],x[val])
        yy=y[fit]
        norm=scale(yy,False)
        train,truth=transform(yy,norm,False),transform(y[val],norm,False)
        local_anchor=choose_ridge(x[fit],yy,d[fit],False)[0]
        options=[("anchor","none",0.,local_anchor[0],(local_anchor[1],))]
        options += [(v,e,w,v,RIDGE) for v,e,w in extras]
        for key,extra,w,base,regs in options:
            original=kernels_[base]
            gram=add_kernels(original,kernels_[extra],w) if w else original
            for a,p in solve(gram,train,d[fit],regs).items():
                scores.setdefault((key,extra,w,a if w else 0.),[]).append(
                    correlation(truth,p,minimum=4)["rho"])
    usable=[(float(np.mean(v)),-k[2],k) for k,v in scores.items() if all(s is not None for s in v)]
    view,extra,weight,alpha=max(usable)[-1] if usable else ("anchor","none",0.,0.)
    if view=="anchor":
        view,alpha=reference
    view_bank=bank(x,q["x"])
    gram=add_kernels(view_bank[view],view_bank[extra],weight) if weight else view_bank[view]
    norm=scale(y,False)
    out=solve(gram,transform(y,norm,False),d,(alpha,))[alpha]*norm[1]+norm[0]
    return out,{"view":view,"auxiliary":extra,"weight":weight,"penalty":alpha}


def author_spearman(raw, forecast, targets):
    """Fig. 2 censoring and BH on the native specimen axis, without paired-model filtering."""
    from statsmodels.stats.multitest import multipletests
    from Performance_Benchmarking.scripts.data_processing import tic_normalization_across
    from Performance_Benchmarking.scripts.pyro_model import generate_pyro_data
    n=len(raw)
    y=tic_normalization_across(raw,np.zeros(n,dtype=int))
    _,_,_,observed,_,actual,_=generate_pyro_data(y,1,1,np.zeros(n,dtype=int))
    rows=[]
    for idx in np.flatnonzero(np.isfinite(forecast).all(0)&(observed[0]>0)):
        pred=np.argsort(np.argsort(-forecast[:,idx],kind="stable"),kind="stable")
        cap=int(observed[0,idx])
        a,b=actual[:,idx],np.minimum(pred,cap)
        if np.ptp(a)>0 and np.ptp(b)>0:
            rho,p=spearmanr(a,b)
            rows.append({"target":str(targets[idx]),"spearman":float(rho),"p":float(p),"observed":cap})
    if not rows:
        return {"targets":0,"per_target":[]}
    adjusted=multipletests([r["p"] for r in rows],method="fdr_bh")[1]
    for r,p in zip(rows,adjusted,strict=True):
        r["q"]=float(p)
    values=[r["spearman"] for r in rows]
    return {"targets":len(rows),"mean_spearman":float(np.mean(values)),"median_spearman":float(np.median(values)),
            "positive_bh_q_lt_0_1":sum(r["spearman"]>0 and r["q"]<.1 for r in rows),"per_target":rows}


def subset(packet, keep):
    return packet|{k:packet[k][keep] for k in ("x","sample","donor")}


def run_prediction(args, plan, packets, aliases):
    query=args.query
    selected=native_rows(packets,query,args.scope)
    sub={k:subset(p,selected[k]) for k,p in packets.items()}
    label={}
    for study in plan["rotations"][query]:
        if study==query:
            raise ValueError("The query study was listed as a reference")
        path=args.assays/f"matched_Harmonized_{RENAL[study]}.csv"
        label[study]=get_raw_assay(path,packets[study],aliases[study])[selected[study]]
    label={study:label[study] for study in RENAL if study!=query}
    q=sub[query]
    dest=args.outputs/args.scope/query
    dest.mkdir(parents=True,exist_ok=True)
    path=dest/"predictions.npz"
    if path.exists():
        raise FileExistsError(path)
    upstream=dest/"unitedmet.npz"
    curve=dest/"unitedmet.json"
    if upstream.exists() and curve.exists():
        with np.load(upstream,allow_pickle=False) as f:
            if not np.array_equal(f["sample"],q["sample"]) or not np.array_equal(f["targets"],q["target_axis"]):
                raise ValueError("Partial forecast does not match the RNA/query axis")
            u=f["predictions"]
        details=json.loads(curve.read_text())
        if details["settings"]!=plan["settings"][query]:
            raise ValueError("Partial forecast uses different model settings")
    else:
        print(f"{args.scope}/{query} UnitedMet fit",flush=True)
        u,details=fit_unitedmet(sub,label,query,plan["settings"][query])
        np.savez_compressed(upstream,predictions=u,sample=q["sample"],targets=q["target_axis"])
        json_write(curve,details)
        print(f"{args.scope}/{query} UnitedMet done, {details['updates']} updates",flush=True)
    reference=[p for k,p in sub.items() if k!=query]
    def group(p):
        return np.where(p["donor"]!="",p["donor"],p["sample"])
    ref={"x":np.log1p(np.vstack([p["x"] for p in reference])),
         "y":np.vstack([reference_ranks(v) for k,v in label.items() if k!=query]),
         "donor":np.concatenate([group(p) for p in reference]),
         "sample":np.concatenate([p["sample"] for p in reference]),"genes":q["genes"],
         "targets":q["target_axis"],"rna_units":np.array("log1p(TPM)")}
    xq={"x":np.log1p(q["x"]),"sample":q["sample"],"genes":q["genes"],"donor":group(q),
        "rna_units":ref["rna_units"]}
    print(f"{args.scope}/{query} Ridge, MetaRidge and GPR fits",flush=True)
    ridge,anchor=ridge_predict(ref,xq)
    meta,meta_config=metaridge_rna(ref,xq,anchor)
    gpr=native_prior(ref,xq,args.prior,names=("v1_pathway","hierarchical"))
    completed=dest/"predictions.tmp.npz"
    np.savez_compressed(completed, sample=q["sample"],donor=q["donor"],targets=q["target_axis"],
                        study=np.repeat(query,len(q["sample"])),ridge=ridge,unitedmet=u,metaridge_rna=meta,**gpr)
    json_write(dest/"training.json",{"native":details,"ridge":anchor,"metaridge_rna":meta_config,
        "reference_specimens":{k:len(p["sample"]) for k,p in sub.items() if k!=query},
        "query_specimens":len(q["sample"]),"query_metabolites_used_for_fit":False})
    completed.replace(path)


def run_score(args, plan, packets, aliases):
    root=args.outputs/args.scope
    # Do not open any outcomes until all eight RNA-only predictions exist.
    for scope in SCOPES:
        for query in RENAL:
            path=args.outputs/scope/query/"predictions.npz"
            if not path.is_file():
                raise FileNotFoundError(path)
    prior=json.loads(args.prior.read_text())
    mapped=np.array([len(r["direct"])>=2 for r in prior["targets"]])
    summary={}
    for query in RENAL:
        print(f"{args.scope}/{query} scoring frozen forecasts",flush=True)
        path=root/query/"predictions.npz"
        packet=packets[query]
        take=native_rows(packets,query,args.scope)[query]
        ypath=args.assays/f"matched_Harmonized_{RENAL[query]}.csv"
        raw=get_raw_assay(ypath,packet,aliases[query])[take]
        with np.load(path,allow_pickle=False) as f:
            pred=dict(f)
        if not np.array_equal(pred["sample"],packet["sample"][take]) or not np.array_equal(pred["targets"],packet["target_axis"]):
            raise ValueError("Outcome coordinates differ from sealed query")
        if args.scope=="paper_specimen":
            pred["donor"]=pred["sample"]  # Output is specimen-based. No donor CI is claimed.
        data={k:pred[k] for k in ("sample","donor","study","targets")}|{"y":raw}
        # Native report includes author-censored ranks. Fair comparisons use finite TIC labels;
        # rank order is identical to TIC and comparable within a single query cohort.
        truth=data|{"y":reference_ranks(raw)}
        if prior["target_axis"]!=pred["targets"].tolist():
            raise ValueError("Predeclared GPR endpoint axis changed")
        def endpoint(include):
            def take_columns(doc):
                return {k:(v[include] if k=="targets" else v[:,include] if v.ndim==2 else v)
                        for k,v in doc.items()}
            bootstrap=plan["bootstrap_draws"] if args.scope=="strict_donor" else 0
            result=score(take_columns(pred),take_columns(truth),boot=bootstrap,rank_only=True)[query]
            if args.scope=="paper_specimen":
                for method in result.get("methods",{}).values():
                    method.pop("paired_delta_mean_95",None)
            return result
        summary[query]={"author_fig2_censored_specimen_score":author_spearman(raw,pred["unitedmet"],pred["targets"]),
                        "common_support":endpoint(np.ones(len(mapped),bool)),
                        "gpr_mapped_common_support":endpoint(mapped)}
    path=root/"scored-once.json"
    with path.open("x") as f:
        json.dump(summary,f,allow_nan=False,indent=2)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("predict","score"))
    p.add_argument("--query",choices=tuple(RENAL))
    p.add_argument("--scope",choices=SCOPES,required=True)
    p.add_argument("--threads",type=int,default=4)
    for name in ("plan","inputs","assays","author-map","prior","outputs"):
        p.add_argument(f"--{name}",type=Path,required=True)
    a=p.parse_args()
    if a.stage=="predict" and a.query is None:
        p.error("Predict requires --query")
    os.umask(0o077)
    plan=json.loads(a.plan.read_text())
    for query in RENAL:
        if set(plan["rotations"][query])!=set(RENAL)-{query} or len(plan["rotations"][query])!=3:
            raise ValueError("Each query needs exactly the other three studies as references")
    if a.stage=="score" and (a.outputs/a.scope/"scored-once.json").exists():
        raise FileExistsError(a.outputs/a.scope/"scored-once.json")
    packets=cohort_packets(a.inputs)
    mapping=pd.read_csv(a.author_map,usecols=["sub_dir","RNAID","MetabID"])
    aliases={study:dict(zip(t["RNAID"],t["MetabID"],strict=True)) for study,t in mapping.groupby("sub_dir")}
    with threadpool_limits(a.threads):
        if a.stage=="predict":
            import torch
            torch.set_num_threads(a.threads)
            run_prediction(a,plan,packets,aliases)
        else:
            run_score(a,plan,packets,aliases)


if __name__=="__main__":
    main()
