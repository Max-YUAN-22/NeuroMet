"""Nested, study-separated rank prediction for measured metabolite abundances."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.stats import rankdata
from sklearn.decomposition import PCA
from sklearn.linear_model import ElasticNet

from data_pipeline.metabolic_v3 import case_id, json_file
from metacompass.unitedmet_reference import AUTHOR_REVISION, STUDIES, author_code, sha256


GRIDS = {
    "train_mean": [None],
    "single_gene": [None],
    "pathway": [16., 64.],
    "ridge": [2., 16., 64.],
    "elastic_net": [.025, .06],
    "xgboost": [45, 80],
    "mlp": [.01, .08],
    "frozen_foundation": [2., 16., 64.],
}
MIN_MEASURED = 8
MIN_REFERENCE_STUDIES = 2
RNG = 3019


class Data:
    def __init__(self, path):
        self.path = path
        self.samples = pd.read_csv(path / "sample_registry.local.csv")
        if set(self.samples["rna_unit"]) != {"TPM"}:
            raise ValueError("The UnitedMet benchmark expects unlogged TPM inputs")
        self.selected = self.samples.model_keep.to_numpy()
        self.x = np.load(path / "rna_tpm.npy", mmap_mode="r")
        self.genes = pd.read_csv(path / "gene_registry.csv").gene.tolist()
        metabolites = json.loads((path / "metabolite_registry.json").read_text())
        self.names = [row["author_name"] for row in metabolites]
        self.met_ids = [row["id"] for row in metabolites]
        if len(self.x) != len(self.samples) or self.x.shape[1] != len(self.genes):
            raise ValueError("Dataset and gene/sample axes differ")

    def indices(self, studies):
        return np.flatnonzero(self.selected & self.samples.study.isin(studies).to_numpy())

    def measured(self, study):
        row = self.samples.study.eq(study).to_numpy()
        with np.load(self.path / f"met_{study}.npz") as archive:
            y, observed = archive["y"], archive["observed"]
        if y.shape != (int(row.sum()), len(self.names)) or np.any(np.isfinite(y) != observed):
            raise ValueError("Raw metabolite measurements and observation mask disagree")
        units = set(self.samples.loc[row, "metabolite_unit"])
        if units != {"study_relative_signal"}:
            raise ValueError(f"Unsupported metabolite units in {study}: {units}")
        return y[self.selected[row]]

    def training(self, studies):
        blocks = [self.measured(s) for s in STUDIES if s in studies]
        # Each reference contributes a within-study supervised target on a common percentile scale.
        result = np.concatenate([percentiles(y) for y in blocks])
        supports = np.stack([np.isfinite(y).sum(0) for y in blocks])
        min_studies = MIN_REFERENCE_STUDIES
        fit = (supports.sum(0) >= MIN_MEASURED) & ((supports >= 3).sum(0) >= min_studies)
        return result, fit, supports


def percentiles(y):
    n = np.isfinite(y).sum(0)
    return ((rankdata(y, axis=0, nan_policy="omit") - .5) / n.clip(1)).astype(np.float32)


def verify_split(data, fit, query):
    left, right = data.samples.iloc[fit], data.samples.iloc[query]
    for column in ("sample_id", "case", "profile", "study"):
        if set(left[column]) & set(right[column]):
            raise ValueError(f"Train and query overlapping on {column}")
    return {"n_fit": len(fit), "n_query": len(query)}


def standardize(x, z):
    finite = np.isfinite(x)
    size = finite.sum(0).clip(1)
    center = np.nansum(x, axis=0) / size
    scale = np.sqrt(np.where(finite, np.square(x - center), 0).sum(0)/size)
    scale = np.maximum(scale, 1e-5)
    return tuple(np.where(np.isfinite(a), (a - center)/scale, 0).astype(np.float32) for a in (x,z))


def expression_view(data, fit, query, registry, embeddings, need_pca=True):
    x, z = np.log2(1 + data.x[fit]), np.log2(1 + data.x[query])
    seen = np.isfinite(x)
    size = seen.sum(0).clip(1)
    center = np.nansum(x, axis=0)/size
    var = np.where(seen, (x-center)**2, 0).sum(0)/size
    eligible = (seen.mean(0) >= .75) & (var > 1e-5)
    order = np.argsort(-np.where(eligible, var, -np.inf), kind="stable")
    chosen = order[eligible[order]][:1024]
    if len(chosen) < 4:
        raise ValueError("Insufficient train-supported genes")
    rna = standardize(x[:,chosen], z[:,chosen])
    paths = []
    indices = {name: i for i, name in enumerate(data.genes)}
    for path in registry["pathways"]:
        cols = [indices[g] for g in path["genes"] if g in indices and eligible[indices[g]]]
        if not cols:
            continue
        a, b = standardize(x[:,cols], z[:,cols])
        paths.append((a.mean(1),b.mean(1)))
    if not paths:
        raise ValueError("No predefined pathways have training expression support")
    features = {"rna":rna, "pathway":standardize(*[np.column_stack(v) for v in zip(*paths,strict=True)])}
    if need_pca:
        pca = PCA(n_components=min(48,len(fit)-1,len(chosen)), svd_solver="randomized", random_state=RNG)
        features["pca"] = standardize(pca.fit_transform(rna[0]), pca.transform(rna[1]))
    if embeddings is not None:
        features["frozen_foundation"] = standardize(embeddings[fit], embeddings[query])
    return features, [data.genes[i] for i in chosen]


def mean(y):
    return np.nansum(y, axis=0)/np.isfinite(y).sum(0).clip(1)


def mask_groups(y):
    groups = defaultdict(list)
    for i, mask in enumerate(np.isfinite(y).T):
        groups[mask.tobytes()].append(i)
    for cols in groups.values():
        yield np.isfinite(y[:, cols[0]]), cols


def ridge(x, q, y, strength):
    k = (x @ x.T / x.shape[1]).astype(np.float64)
    t = (q @ x.T / x.shape[1]).astype(np.float64)
    ans = np.empty((len(q), y.shape[1]), dtype=np.float32)
    for rows, cols in mask_groups(y):
        target = y[np.ix_(rows,cols)]
        pred = target.mean(0)
        block = k[np.ix_(rows,rows)]
        cross = t[:,rows]
        colmean = block.mean(0)
        centered = block-colmean[:,None]-colmean[None,:]+colmean.mean()
        qcenter = cross-cross.mean(1,keepdims=True)-colmean+colmean.mean()
        weight = solve(centered+(strength/len(rows))*np.eye(len(block)), target-pred, assume_a="pos")
        ans[:,cols] = qcenter@weight+pred
    return ans


def single_gene(x, q, y):
    ans = np.empty((len(q),y.shape[1]),dtype=np.float32)
    for rows, cols in mask_groups(y):
        location = x[rows].mean(0)
        features = x[rows]-location
        target = y[np.ix_(rows,cols)]
        y_mean = target.mean(0)
        covariance = features.T @ (target-y_mean)
        variance = (features**2).sum(0).clip(1e-6)
        chosen = np.argmax(np.abs(covariance)/np.sqrt(variance)[:,None],axis=0)
        slope = covariance[chosen, np.arange(len(cols))]/variance[chosen]
        ans[:,cols] = (q[:,chosen]-location[chosen])*slope+y_mean
    return ans


def mlp(x, q, y, decay, device):
    import torch
    from torch import nn

    torch.manual_seed(RNG)
    net=nn.Sequential(nn.Linear(x.shape[1],64),nn.ReLU(),nn.Dropout(.15),nn.Linear(64,y.shape[1])).to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=decay)
    train=torch.from_numpy(x).to(device)
    obs=torch.from_numpy(np.isfinite(y)).to(device)
    truth=torch.from_numpy(np.nan_to_num(y,nan=0)).to(device)
    for _ in range(100):
        opt.zero_grad(set_to_none=True)
        output=net(train)
        loss=((output-truth).square()*obs).sum()/obs.sum()
        loss.backward()
        opt.step()
    net.eval()
    with torch.no_grad():
        return net(torch.from_numpy(q).to(device)).cpu().numpy()


def predict(method, param, features, y, device):
    if method == "train_mean":
        return np.broadcast_to(mean(y), (len(features["rna"][1]),y.shape[1])).copy()
    if method == "single_gene":
        return single_gene(*features["rna"],y)
    if method in {"ridge","pathway","frozen_foundation"}:
        return ridge(*features["rna" if method=="ridge" else method],y,param)
    x, q = features["pca"]
    if method == "mlp":
        return mlp(x,q,y,param,device)
    if method == "xgboost":
        from xgboost import XGBRegressor

        score=lambda: XGBRegressor(n_estimators=param,max_depth=2,learning_rate=.075,tree_method="hist",
                                   min_child_weight=4,subsample=.85,colsample_bytree=.8,n_jobs=1,random_state=RNG)
    else:
        score=lambda: ElasticNet(alpha=param,l1_ratio=.55,max_iter=2000,tol=.001)
    ans = np.empty((len(q),y.shape[1]),dtype=np.float32)
    for i, target in enumerate(y.T):
        valid = np.isfinite(target)
        ans[:,i] = score().fit(x[valid],target[valid]).predict(q)
    return ans


def rank_skill(truth, pred, minimum=MIN_MEASURED):
    observed = np.isfinite(truth)
    n = observed.sum(0)
    y = rankdata(truth,axis=0,nan_policy="omit")
    x = rankdata(np.where(observed,pred,np.nan),axis=0,nan_policy="omit")
    u, v = (np.where(observed,z-(n+1)/2,0) for z in (x,y))
    ss = (v**2).sum(0)
    denom = np.sqrt((u**2).sum(0)*ss)
    rho = np.divide((u*v).sum(0),denom,where=denom>0,out=np.zeros_like(denom))
    return np.where((n>=minimum)&(ss>0),rho,np.nan)


def scored(truth, prediction, support, data, held, method, lane):
    rho = rank_skill(truth, prediction)
    n = np.isfinite(truth).sum(0)
    ranks = percentiles(truth)
    error = np.where(np.isfinite(truth), np.clip(prediction,0,1)-ranks, 0)
    status = np.select([~support,n<MIN_MEASURED,~np.isfinite(rho)],["reference_support","held_support","constant_truth"],
                       default="scored")
    valid = status=="scored"
    return pd.DataFrame({
        "protocol":lane, "held_study":held, "model":method, "metabolite_id":data.met_ids, "metabolite":data.names,
        "held_measured":n, "status":status, "spearman":np.where(valid,rho,np.nan),
        "percentile_mae":np.where(valid,np.abs(error).sum(0)/n.clip(1),np.nan),
        "percentile_rmse":np.where(valid,np.sqrt((error**2).sum(0)/n.clip(1)),np.nan),
        "native_mae":np.nan, "native_rmse":np.nan,
    })


def bootstrap(truth, predictions, eligible, held, reference, replicates):
    rng=np.random.default_rng(RNG+STUDIES.index(held))
    metrics={name:[] for name in predictions}
    truth=truth[:,eligible]
    values={k:p[:,eligible] for k,p in predictions.items()}
    for _ in range(replicates):
        indices=rng.integers(0,len(truth),len(truth))
        y=truth[indices]
        for name,pred in values.items():
            metrics[name].append(float(np.nanmedian(rank_skill(y,pred[indices]))))
    base=np.asarray(metrics[reference]) if reference else None
    rows=[]
    for name, points in metrics.items():
        lo,hi=np.quantile(points,[.025,.975])
        dl,dh=np.quantile(np.asarray(points)-base,[.025,.975]) if base is not None else (np.nan,np.nan)
        rows.append({"held_study":held,"model":name,"rho_ci_lo":lo,"rho_ci_hi":hi,
                     "delta_ridge_ci_lo":dl,"delta_ridge_ci_hi":dh,"bootstrap_replicates":replicates})
    return rows


def foundation_features(root,data,checkpoint,registry,device):
    import torch

    from metacompass.foundation import inputs, load_foundation
    state=torch.load(checkpoint,map_location="cpu",weights_only=True)
    exposed={case_id(x) for x in state["exposed_patient_ids"]}
    sample_case = data.samples["case"].isin(exposed) | data.samples["RNAID"].map(case_id).isin(exposed)
    by_study={s:int(sample_case[data.samples.study.eq(s)].sum()) for s in STUDIES}
    if sample_case.any():
        raise ValueError(f"Foundation has known pretraining specimen overlap: {by_study}")
    tower=load_foundation(state,registry,sha256(root/"configs/research_registry.json"),device).eval().requires_grad_(False)
    index={name:i for i,name in enumerate(data.genes)}
    array=np.full((len(data.x),len(registry["genes"])), np.nan,dtype=np.float32)
    for j,gene in enumerate(registry["genes"]):
        if gene in index:
            array[:,j]=data.x[:,index[gene]]
    values, seen=inputs(array,state["rna_location"],state["rna_scale"])
    out=[]
    with torch.inference_mode():
        for a,b in zip(values.split(24),seen.split(24),strict=True):
            tokens=tower.encode(a.to(device),b.to(device))
            out.append(tokens.mean(1).cpu().numpy())
    return np.concatenate(out), {"checkpoint_sha256":sha256(checkpoint),"overlap_by_study":by_study,
                                 "audited_pretraining_identifiers":len(exposed),
                                 "mapped_checkpoint_genes":int(np.isfinite(array).any(0).sum()),
                                 "limitations":"Unresolved aliases cannot be ruled out for archival pretraining."}


def full_prediction(method, setting, features, y, eligible, device):
    result=np.full((len(features["rna"][1]),y.shape[1]),.5,dtype=np.float32)
    result[:,eligible]=predict(method,setting,features,y[:,eligible],device)
    if not np.isfinite(result).all():
        raise ValueError(f"Nonfinite predictions for {method}")
    return result


def run(data, output, config, embeddings, registry, device):
    output.mkdir(parents=True,exist_ok=False)
    results, development_rows, boots, locks, private = [], [], [], [], {}
    start=perf_counter()
    grid={m: options for m, options in GRIDS.items() if embeddings is not None or m!="frozen_foundation"}
    for held in STUDIES:
        development=[s for s in STUDIES if s!=held]
        trials=defaultdict(list)
        train_by_valid={}
        for valid in development:
            fit_studies=[s for s in development if s!=valid]
            fit, query=data.indices(fit_studies), data.indices([valid])
            verify_split(data,fit,query)
            features, _=expression_view(data,fit,query,registry,embeddings)
            y, supported, _=data.training(fit_studies)
            val=data.measured(valid)
            train_by_valid[valid]={"fit_studies":fit_studies,"n_fit":len(fit),"n_validation":len(query)}
            for method, settings in grid.items():
                for setting in settings:
                    tick=perf_counter()
                    p=full_prediction(method,setting,features,y,supported,device)
                    rho=rank_skill(val,p)
                    value=float(np.nanmedian(rho[supported]))
                    if not np.isfinite(value):
                        raise ValueError(f"No development metric for {method}, {held}/{valid}")
                    trials[method,setting].append(value)
                    development_rows.append({"held_study":held,"development_study":valid,"model":method,
                                     "hyperparameter":setting,"median_spearman":value,
                                     "scored":int(np.isfinite(rho[supported]).sum()),"seconds":perf_counter()-tick})
        fit, test=data.indices(development), data.indices([held])
        verify_split(data,fit,test)
        features, genes=expression_view(data,fit,test,registry,embeddings)
        y, support, study_support=data.training(development)
        choices={method:max(settings,key=lambda x:np.mean(trials[method,x])) for method,settings in grid.items()}
        lock={"held_study":held,"n_fit":len(fit),"n_test":len(test),"train_studies":development,
              "validation":train_by_valid,"settings":choices,"reference_metabolites":int(support.sum()),
              "feature_list_sha256":hashlib.sha256("\n".join(genes).encode()).hexdigest(),
              "inner_scores":{m:float(np.mean(trials[m,h])) for m,h in choices.items()}}
        locks.append(lock)
        json_file(output/"locks.json",locks)
        tip=data.samples.sample_id
        private[held]={"fit":tip.iloc[fit].tolist(),"test":tip.iloc[test].tolist(),
                       "validation":{s:tip.iloc[data.indices([s])].tolist() for s in development}}
        predictions={m:full_prediction(m,p,features,y,support,device) for m,p in choices.items()}
        np.savez_compressed(output/f"{held}.local.npz",**predictions)
        # The held outcome matrix is first accessed after the development lock and predictions.
        truth=data.measured(held)
        for method, p in predictions.items():
            block=scored(truth,p,support,data,held,method,"inductive")
            block["reference_measured"]=study_support.sum(0)
            block["reference_studies_measured"]=(study_support>=3).sum(0)
            results.append(block)
        eligible=support & np.isfinite(rank_skill(truth,predictions["ridge"]))
        boots.extend(bootstrap(truth,predictions,eligible,held,"ridge",config["bootstrap_replicates"]))
        print("Locked and evaluated", held, len(test), int(eligible.sum()),flush=True)
        pd.concat(results,ignore_index=True).to_csv(output/"per_metabolite.csv",index=False)
    json_file(output/"splits.local.json",private)
    pd.DataFrame(development_rows).to_csv(output/"development.csv",index=False)
    pd.DataFrame(boots).to_csv(output/"bootstrap.csv",index=False)
    json_file(output/"timing.json",{"seconds":perf_counter()-start,"split_sha256":sha256(output/"splits.local.json")})


def transductive(data, output, args, registry, config):
    """Upstream UnitedMet SVI with the target study's entire metabolite block masked."""
    import torch

    _, model, _, _=author_code(args.author)
    torch.set_num_threads(args.threads)
    output.mkdir(parents=True,exist_ok=False)
    complete=[]
    choices=[]
    intervals=[]
    for held in STUDIES:
        if args.held and held!=args.held:
            continue
        dev=[s for s in STUDIES if s!=held]
        fit, query=data.indices(dev),data.indices([held])
        verify_split(data,fit,query)
        features, features_genes=expression_view(data,fit,query,registry,None,need_pca=False)
        y, support, _=data.training(dev)
        one, two=features["rna"]
        joint=np.block([[y[:,support], one],[np.full((len(query),int(support.sum())),np.nan),two]])
        lengths=[len(data.indices([s])) for s in [*dev,held]]
        stop=np.cumsum(lengths)
        start=np.r_[0,stop[:-1]]
        batch=np.repeat(np.arange(len(stop)),lengths)
        dims=30
        n,j,k,n_obs,orders,_,_=model.generate_pyro_data(joint,dims,len(stop),batch)
        if n_obs[-1,:int(support.sum())].any():
            raise ValueError("Target metabolite labels reached transductive training")
        choices.append({"held_study":held,"protocol":"target_RNA_transductive_all_target_metabolites_masked",
                        "dimensions":dims,"steps":args.steps,"draws":args.draws,"target_RNA_rows":len(query),
                        "train_RNA_rows":len(fit),"input_genes":len(features_genes),"target_label_count":0,
                        "reference_metabolites":int(support.sum())})
        json_file(output/"locks.json",choices)
        w,w_s,h,h_s,loss=model.run_pyro_svi(n,j,k,len(stop),start,stop,n_obs,orders,args.steps,.001)
        names=np.asarray(data.names)[support].tolist()
        _,p,_=model.pyro_posterior(w,w_s,h,h_s,len(stop),start,stop,False,names,str(output),42,num_samples=args.draws)
        forecast=np.full((len(query),len(data.names)),.5,dtype=np.float32)
        forecast[:,support]=1-p[-len(query):]/len(query)
        pd.DataFrame({"step":np.arange(1,len(loss)+1),"elbo_loss":loss}).to_csv(output/f"{held}_learning.csv",index=False)
        choices[-1]["steps_run"]=len(loss)
        json_file(output/"locks.json",choices)
        # Score on the same tumor rows, support rule and endpoint as the inductive lane.
        truth=data.measured(held)
        np.savez_compressed(output/f"{held}.local.npz",unitedmet=forecast)
        eligible=support & np.isfinite(rank_skill(truth,forecast))
        intervals.extend(bootstrap(truth,{"unitedmet":forecast},eligible,held,None,config["bootstrap_replicates"]))
        complete.append(scored(truth,forecast,support,data,held,"unitedmet",
                               "target_RNA_transductive_all_target_metabolites_masked"))
        print(held,"UnitedMet transductive",round(float(complete[-1].spearman.median()),4),flush=True)
        pd.concat(complete,ignore_index=True).to_csv(output/"per_metabolite.csv",index=False)
        pd.DataFrame(intervals).to_csv(output/"bootstrap.csv",index=False)


if __name__=="__main__":
    import torch

    from models.compass_adapter import resolve_device

    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=Path("data/v3/processed"))
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--config",type=Path,default=Path("configs/metabolic_v3.json"))
    p.add_argument("--checkpoint",type=Path,default=Path("artifacts/mac-training/stage-a-wide/metabolic_foundation.pt"))
    p.add_argument("--without-foundation",action="store_true",help="Run the remaining baselines without an archival checkpoint")
    p.add_argument("--author",type=Path,default=Path("data/v3/author/UnitedMet"))
    p.add_argument("--device",default="auto")
    p.add_argument("--threads",type=int,default=3)
    p.add_argument("--transductive",action="store_true")
    p.add_argument("--steps",type=int,default=1000)
    p.add_argument("--draws",type=int,default=1000)
    p.add_argument("--held",choices=STUDIES)
    a=p.parse_args()
    torch.set_num_threads(a.threads)
    source=Data(a.data)
    cfg=json.loads(a.config.read_text())
    root=Path(__file__).resolve().parents[1]
    registry=json.loads((root/"configs/research_registry.json").read_text())
    device=resolve_device(a.device)
    if a.transductive:
        transductive(source,a.output,a,registry,cfg)
        provenance={"author_revision":AUTHOR_REVISION,
                    "target_RNA_exposure":True,"target_metabolite_exposure":False,"threads":a.threads}
    else:
        if a.without_foundation:
            value, provenance=None, {"frozen_foundation": "not_requested"}
        else:
            value, provenance=foundation_features(root,source,a.checkpoint,registry,device)
        run(source,a.output,cfg,value,registry,device)
        provenance.update(device=device,torch=str(torch.__version__),threads=a.threads,seed=RNG)
    json_file(a.output/"run.json",provenance | {"config_sha256":sha256(a.config),
                                              "data_inventory_sha256":sha256(a.data/"inventory.json")})
