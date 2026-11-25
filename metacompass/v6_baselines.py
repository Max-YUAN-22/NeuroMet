"""Inductive pooled and source-specific regression for heterogeneous metabolic studies."""

import argparse
from collections import defaultdict
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import solve
from sklearn.linear_model import ElasticNet

from data_pipeline.download import file_digest
from metacompass.v5_data import CAMP_DEVELOPMENT, CAMP_EXTERNAL, V5Data, rank_expression
from metacompass.v5_experiment import _assemble, _dev_cohorts, _source_weights, _support, correlations


STRENGTHS = (.05, 1., 8.)
SPARSE = (("lasso", .005, 1.), ("lasso", .025, 1.), ("elastic_net", .01, .25), ("elastic_net", .04, .25))


def features(train, query, view):
    """Select genes and scale from measured fit values before zero-imputing standardized inputs."""
    if view == "rank":
        train, _ = rank_expression(train)
        query, _ = rank_expression(query)
    count = np.isfinite(train).sum(0)
    keep = count >= .60 * len(train)
    mean = np.nanmean(train[:, keep], axis=0, dtype=np.float64)
    std = np.nanstd(train[:, keep], axis=0, dtype=np.float64)
    variable = std > 1e-4
    index = np.flatnonzero(keep)[variable]
    def apply(x):
        values = (x[:, index] - mean[variable]) / std[variable]
        return np.nan_to_num(values, nan=0.).clip(-6., 6.).astype(np.float32)
    return apply(train), apply(query), index


def kernels(train, query, kind):
    # Width normalized linear Gram and RBF share one regularization scale.
    width = train.shape[1]
    gram = (train @ train.T / width).astype(np.float64)
    cross = (query @ train.T / width).astype(np.float64)
    if kind == "rbf":
        tr_norm = gram.diagonal().copy()
        q_norm = np.square(query,dtype=np.float64).mean(1)
        gram = np.exp(-.5*np.maximum(tr_norm[:,None]+tr_norm[None,:]-2*gram,0))
        cross = np.exp(-.5*np.maximum(q_norm[:,None]+tr_norm[None,:]-2*cross,0))
    return gram, cross


def mask_groups(y, support, minimum):
    sets = defaultdict(list)
    for col in np.flatnonzero(support):
        rows = np.isfinite(y[:,col])
        if rows.sum() >= minimum:
            sets[rows.tobytes()].append(col)
    for mask, columns in sets.items():
        yield np.flatnonzero(np.frombuffer(mask, dtype=bool)), np.asarray(columns)


def kernel_predict(gram, cross, y, sources, groups, support, strengths, minimum=2):
    """Solve each exact label mask with a weighted unpenalized intercept."""
    pred = {a: np.full((len(cross),y.shape[1]),np.nan,np.float32) for a in strengths}
    for rows, cols in mask_groups(y, support, minimum):
        weights = _source_weights(sources[rows], groups[rows])
        k = gram[np.ix_(rows,rows)]
        # Solve both raw targets and an all-ones column to recover the intercept.
        rhs = np.column_stack([y[np.ix_(rows,cols)], np.ones(len(rows))])
        q = cross[:,rows]
        for strength in strengths:
            regularized = k.copy()
            regularized.flat[::len(rows)+1] += strength/weights
            dual = solve(regularized, rhs, assume_a="pos", check_finite=False, overwrite_a=True)
            intercept = dual[:,:-1].sum(0)/dual[:,-1].sum()
            dual_centered = dual[:,:-1] - dual[:,-1,None]*intercept
            pred[strength][:,cols] = q@dual_centered + intercept
    return pred


def sparse_predict(train, query, y, sources, groups, support, choices):
    pred = {(family,strength):np.zeros((len(query),y.shape[1]),np.float32)+.5
            for family,strength,_ in choices}
    for rows, columns in mask_groups(y,support,2):
        weights = _source_weights(sources[rows],groups[rows])
        x = train[rows]
        # Study-balanced supervised screen uses fitting donors only. Coordinate descent
        # then uses the same fixed panel for each penalty in this target's path.
        targets = y[np.ix_(rows,columns)]
        means = np.average(targets, axis=0, weights=weights)
        cov = x.T @ ((targets-means)*weights[:,None])
        best = np.argsort(-np.abs(cov),axis=0,kind="stable")[:min(192,x.shape[1])]
        for i,col in enumerate(columns):
            index = best[:,i]
            xi = x[:,index].astype(np.float64, order="F")
            for family,strength,ratio in choices:
                model = ElasticNet(alpha=strength, l1_ratio=ratio, max_iter=50000,
                                   tol=1e-4, selection="random", random_state=316, precompute=True)
                model.fit(xi,targets[:,i],sample_weight=weights)
                pred[family,strength][:,col] = model.predict(query[:,index])
    return pred


def wide_inputs(data, cohorts):
    """Align uncropped RNA to the measured DepMap symbols plus the metabolic vocabulary."""
    dev = data._ccle
    axis = sorted(set(dev.genes) | set(data.axis["genes"]))
    wide = []
    for cohort in cohorts:
        if cohort.name == "CCLE":
            rna = pd.DataFrame(np.log2(1 + dev.x), index=dev.samples.depmap_id, columns=dev.genes)
        elif cohort.name in (*CAMP_DEVELOPMENT, *CAMP_EXTERNAL, "GBM"):
            folder = data.camp_root / cohort.name
            ids = pd.read_csv(folder / "sample_registry.local.csv")
            names = pd.read_csv(folder / "gene_registry.csv").feature
            with np.load(folder / "rna.local.npz") as archive:
                x = archive["value"]
            if set(ids.rna_unit) == {"TPM"}:
                x = np.log2(1 + np.maximum(0,x))
            rna = pd.DataFrame(x, index=ids.sample_id, columns=names)
        elif all(str(i).startswith("IPOP:") for i in cohort.sample_ids):
            path = data.root.parent / "v6/source/ipop/Transcriptomics_VST_excl_3participants.csv"
            rna = pd.read_csv(path, index_col=0)
            genes = pd.read_csv("data/raw/compass_gene_map.csv", dtype=str)
            genes = genes.dropna(subset=["ensid","gene_name"])
            genes = genes.loc[~genes.ensid.duplicated(keep=False)].set_index("ensid").gene_name
            rna.columns = rna.columns.str.replace(r"\.[0-9]+$", "",regex=True).map(genes)
            rna.index = "IPOP:"+rna.index.astype(str)
        elif cohort.name == "FUSCC":
            from metacompass.v6_corpus_fuscc import LENGTHS, fuscc_expression
            rna = fuscc_expression(data)
            gtf = data.root.parent / "v6/source/fuscc" / LENGTHS
            annotation = pd.read_csv(gtf, sep="\t", comment="#", header=None, usecols=[8])[8]
            genes = pd.Series(annotation.str.extract(r'gene_name "([^"]+)"', expand=False).to_numpy(),
                              index=annotation.str.extract(r'gene_id "([^"]+)"',expand=False))
            rna.columns = rna.columns.map(genes)
        else:
            raise ValueError(f"No registered whole-transcriptome source for {cohort.name}")
        if rna.index.has_duplicates:
            raise ValueError(f"Repeated full-RNA sample ID for {cohort.name}")
        valid = ~rna.columns.duplicated(keep=False) & rna.columns.notna()
        wide.append(replace(cohort,x=rna.loc[cohort.sample_ids,valid].reindex(columns=axis).to_numpy(np.float32)))
    return wide


def expert_predict(train, queries, keys, view, support, options):
    q = np.concatenate([c.x for c in queries])
    totals = {strength:np.zeros((len(q),len(keys)),np.float64) for strength in options}
    participating = np.zeros(len(keys),dtype=int)
    panels = []
    for c in train:
        ax,bx,index = features(c.x,q,view)
        panels.append(dict(view=view,source=c.name,eligible_genes=len(index)))
        gram,cross = kernels(ax,bx,"linear")
        # Each expert uses all of its measured donors for an analyte.
        y = np.full((len(c.x),len(keys)),np.nan,np.float32)
        positions = {k:j for j,k in enumerate(keys)}
        y[:,[positions[k] for k in c.target_keys]] = c.y
        pred = kernel_predict(gram,cross,y,np.repeat(c.source,len(y)),c.lineage,support,options)
        available = np.isfinite(pred[options[0]][0])
        for strength,p in pred.items():
            totals[strength][:,available] += p[:,available]
        participating += available
    combined = {strength:np.divide(values,participating,out=np.full_like(values,.5),
                                   where=participating>0).astype(np.float32)
                for strength,values in totals.items()}
    return combined,panels


def run_fold(train, queries, keys, wide, selected=None):
    fit = _assemble(train, keys)
    x = np.concatenate([c.x for c in train])
    q = np.concatenate([c.x for c in queries])
    support = _support(fit["y"],fit["source"])[0]
    forecasts, panels = {}, []
    def strengths(family,view):
        if selected is None:
            return STRENGTHS
        return [float(v["strength"]) for k,v in selected.items() if k==family and v["view"]==view]
    for view in ("rank","native"):
        a,b,index = features(x,q,view)
        panels.append(dict(view=view,source="pooled",eligible_genes=len(index)))
        for family,kind in (("ridge","linear"),("kernel_rbf","rbf")):
            options = strengths(family,view)
            if options:
                gram,cross = kernels(a,b,kind)
                pred = kernel_predict(gram,cross,fit["y"],fit["source"],fit["group"],support,options)
                for strength,p in pred.items():
                    forecasts[family,view,strength] = np.where(np.isfinite(p),p,.5)
        options = ([row for row in SPARSE if selected is None or
                    (selected[row[0]]["view"]==view and selected[row[0]]["strength"]==row[1])]
                   if view=="rank" else [])
        if options:
            for (family,strength),p in sparse_predict(a,b,fit["y"],fit["source"],fit["group"],support,options).items():
                forecasts[family,view,strength] = p
        for family in ("source_ridge", "transcriptome_source_ridge"):
            options = strengths(family,view)
            if options:
                experts = train if family == "source_ridge" else [wide[c.name] for c in train]
                query = queries if family == "source_ridge" else [wide[c.name] for c in queries]
                preds, used = expert_predict(experts,query,keys,view,support,options)
                panels.extend(dict(family=family,**row) for row in used)
                for strength,prediction in preds.items():
                    forecasts[family,view,strength] = prediction
    return forecasts, panels, support


def stable_correlations(truth,predictions):
    scored = correlations(truth,predictions)
    observed = np.isfinite(truth)
    # Constant forecasts score zero on measurable, variable outcomes.
    maximum = np.where(observed,truth,-np.inf).max(0)
    minimum = np.where(observed,truth,np.inf).min(0)
    comparable = (observed.sum(0) >= 8) & (maximum > minimum)
    if not np.isfinite(predictions).all():
        raise ValueError("Missing baseline forecast")
    scored[comparable & ~np.isfinite(scored)] = 0
    return scored


def data_for_run(args):
    data = V5Data(args.data)
    cohorts = _dev_cohorts(data)
    if not args.existing_only:
        from metacompass.v6_corpus import load_extra
        cohorts.extend(load_extra(data))
    keys = sorted({k for c in cohorts for k in c.target_keys})
    return data, cohorts, keys


def donor_hash(ids):
    return hashlib.sha256("\n".join(map(str,ids)).encode()).hexdigest()


def training_hash(c):
    digest = hashlib.sha256()
    for values in (c.x,c.y):
        digest.update(np.ascontiguousarray(values,dtype="<f4").tobytes())
    digest.update(donor_hash(c.sample_ids).encode())
    digest.update(json.dumps(list(c.target_keys)).encode())
    digest.update(json.dumps([c.name,c.source,list(map(str,c.lineage))]).encode())
    return digest.hexdigest()


def develop(args):
    data, cohorts, keys = data_for_run(args)
    wide = {c.name:c for c in wide_inputs(data,cohorts)}
    summaries, details, panels = [], [], []
    mapping = data.graph_mapping()
    mapped = np.array([bool(mapping.get(k)) for k in keys])
    args.output.mkdir(parents=True,exist_ok=True)
    for held in CAMP_DEVELOPMENT:
        query = next(c for c in cohorts if c.name == held)
        train = [c for c in cohorts if c.name != held]
        forecasts, genes, support = run_fold(train,[query],keys,wide)
        truth = _assemble([query],keys)["y"]
        for row in genes:
            panels.append(dict(held=held,**row))
        for (family,view,strength),p in forecasts.items():
            corr = stable_correlations(truth,p)
            valid = support & np.isfinite(corr)
            summaries.append(dict(study=held,family=family,view=view,strength=strength,
                                  full=float(np.median(corr[valid])),mapped=float(np.median(corr[valid & mapped])),
                                  scored=int(valid.sum()),mapped_scored=int((valid & mapped).sum())))
            for col in np.flatnonzero(valid):
                details.append(dict(study=held,family=family,view=view,strength=strength,
                                    target=keys[col],rho=float(corr[col]),observations=int(np.isfinite(truth[:,col]).sum())))
        print("Completed baseline development fold", held, flush=True)
    scores = pd.DataFrame(summaries)
    scores.to_csv(args.output/"development.csv",index=False)
    pd.DataFrame(details).to_csv(args.output/"development_targets.csv.gz",index=False,
                                 compression={"method":"gzip","mtime":0})
    pd.DataFrame(panels).to_csv(args.output/"development_gene_counts.csv",index=False)
    macro = scores.groupby(["family","view","strength"],as_index=False)[["full","mapped"]].mean()
    macro.to_csv(args.output/"development_macro.csv",index=False)
    best = macro.sort_values(["full","view","strength"],ascending=[False,True,True]).drop_duplicates("family")
    record = dict(selection={r.family:dict(view=r.view,strength=r.strength,development_full=r.full)
                             for r in best.itertuples()},
                  fixed_training_hashes={c.name:training_hash(c) for c in cohorts},
                  wide_training_hashes={name:training_hash(c) for name,c in wide.items()},
                  key_sha256=donor_hash(keys), criterion="mean of four full-panel LOSO medians",
                  code_sha256=file_digest(Path(__file__)), existing_only=args.existing_only)
    (args.output/"selection.json").write_text(json.dumps(record,indent=2)+"\n")


def lock(args):
    data,cohorts,keys = data_for_run(args)
    selection = json.loads((args.output/"selection.json").read_text())
    if selection["fixed_training_hashes"] != {c.name:training_hash(c) for c in cohorts}:
        raise ValueError("Training cohorts differ from development")
    if selection["key_sha256"] != donor_hash(keys) or selection["code_sha256"] != file_digest(Path(__file__)):
        raise ValueError("Development targets or baseline implementation changed")
    queries = [data.camp(name,load_labels=False) for name in CAMP_EXTERNAL]
    from metacompass.v6_gbm import cohort as gbm_cohort
    queries.append(gbm_cohort(data,scoring=False))
    queries = [q for q in queries if len(q.x)]
    wide = {c.name:c for c in wide_inputs(data,cohorts+queries)}
    if {c.name:training_hash(wide[c.name]) for c in cohorts} != selection["wide_training_hashes"]:
        raise ValueError("Transcriptome-wide inputs differ from development")
    f, panels, support = run_fold(cohorts,queries,keys,wide,selection["selection"])
    arrays = {"keys":np.array(keys),"support":support}
    for query in queries:
        arrays[f"ids__{query.name}"] = np.asarray(query.sample_ids,dtype=str)
    for (family,_,_),p in f.items():
        pos = 0
        for query in queries:
            arrays[f"{family}__{query.name}"] = p[pos:pos+len(query.x)].copy()
            pos += len(query.x)
    np.savez_compressed(args.output/"forecasts.npz",**arrays)
    record = dict(selection_sha256=file_digest(args.output/"selection.json"),
                  forecasts_sha256=file_digest(args.output/"forecasts.npz"),
                  support=support.astype(int).tolist(), keys_sha256=donor_hash(keys),
                  query_sample_sha256={q.name:donor_hash(q.sample_ids) for q in queries},
                  query_sample_ids={q.name:list(map(str,q.sample_ids)) for q in queries},
                  training_hashes=selection["fixed_training_hashes"],gene_counts=panels)
    (args.output/"baseline_lock.json").write_text(json.dumps(record,indent=2)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["develop","lock"])
    p.add_argument("--data",type=Path,default=Path("data/v3"))
    p.add_argument("--output",type=Path,default=Path("artifacts/metabolic-v6/baselines"))
    p.add_argument("--existing-only",action="store_true",help="Exclude v6 additions for the initial screen.")
    args=p.parse_args()
    {"develop":develop, "lock":lock}[args.stage](args)
