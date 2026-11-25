"""Compare three GPR priors and matched controls using only original fitting donors."""
from collections import defaultdict
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from data_pipeline.download import file_digest
from metacompass.metabolic_formal_residual import choose_ridge, grouped_splits, scale, transform
from metacompass.metabolic_gpr_benchmark import degree_control, tuning_array
from metacompass.metabolic_gpr_v2_scoring import summarize
from metacompass.metabolic_published_protocol import protocol, read_mapping, save_predictions
from metacompass.v6_baselines import features, kernels, kernel_predict
from metacompass.v71_data import json_write

SEEDS = (3019, 3027, 3041)
# Direct enzymes, reaction neighborhood, and subsystem genes receive separate penalties.
HIERARCHY = ((0., 0., 0.), (.20, .05, .01), (.10, .10, .025), (.05, .05, .15))
MIXTURE = ((0., 0., 0.), (.10, 0., 0.), (.25, 0., 0.),
           (0., .10, 0.), (0., .25, 0.), (0., 0., .10), (0., 0., .25))
COMPONENTS = ("direct", "reaction", "pathway")


def rules_for(mapping, registry):
    recipes = {}
    for panel, records in mapping["panels"].items():
        recipes[panel] = [
            [(key, registry["reactions"][key]["gpr"]) for key in r["reactions"]
             if registry["reactions"][key]["gpr"]] for r in records]
    return recipes


def logic(tree, rna):
    if "gene" in tree:
        return rna.get(tree["gene"])
    operator, children = next(iter(tree.items()))
    if operator not in ("and", "or"):
        raise ValueError(f"Unexpected GPR gate {operator}")
    values = [logic(node, rna) for node in children]
    if operator == "and" and any(v is None for v in values):
        return None
    values = [v for v in values if v is not None]
    if not values:
        return None
    return (np.minimum.reduce(values) if operator == "and" else np.maximum.reduce(values))


def loci(records, kept):
    lookup = {g:i for i,g in enumerate(kept)}
    return [[np.array([lookup[g] for g in r[key] if g in lookup], dtype=int) for key in COMPONENTS]
            if len(r["direct"]) >= 2 else [np.array([], dtype=int)]*3 for r in records]


def local_components(a, b, cols):
    return [kernels(a[:, i], b[:, i], "linear") if len(i) else None for i in cols]


def reaction_features(x, q, kept, named_axis, recipes, feature_budget, graph_permutation=None):
    if not feature_budget or not recipes:
        return None, 0
    expr = np.concatenate((x, q))
    rows = {named_axis[g]: expr[:, k] for k,g in enumerate(kept)}
    if graph_permutation:
        rows = {k:rows[graph_permutation.get(k, k)] for k in rows}
    proxies = [logic(tree, rows) for _,tree in recipes]
    accepted = [z for z in proxies if z is not None]
    if not accepted:
        return None, 0
    joined = np.column_stack(accepted)
    fit = joined[:len(x)]
    mean, sd = fit.mean(0), fit.std(0)
    use = np.flatnonzero(sd > 1e-4)[:feature_budget]
    if not len(use):
        return None, 0
    joined = np.clip((joined[:,use]-mean[use])/sd[use], -6, 6).astype(np.float32)
    return kernels(joined[:len(x)], joined[len(x):], "linear"), len(use)


def peak_screen(a, y, d, count):
    observed = np.isfinite(y)
    _, inverse, freq = np.unique(d[observed], return_inverse=True, return_counts=True)
    w = 1./freq[inverse]
    vals = y[observed]
    scores = np.abs(a[observed].T @ ((vals-np.average(vals, weights=w))*w))
    return np.argsort(-scores, kind="stable")[:count]


def configurations():
    weights = ((0.,),(.10,),(.25,))
    return {"v1_pathway":weights, "hierarchical":HIERARCHY, "adaptive":MIXTURE,
            "reaction_features":weights, "reaction_raw_local":weights,
            "reaction_random_graph":weights, "matched_nonbiological":MIXTURE,
            "matched_random_graph":MIXTURE, "ordinary_local":weights}


def draw_generic(rows, visible, rng):
    """Exclude the annotated neighborhood and match the fold-visible cardinality."""
    matched = []
    for row in rows:
        source = np.intersect1d(visible, row)
        if not len(source):
            matched.append([])
            continue
        candidates = np.setdiff1d(visible, source)
        matched.append(rng.choice(candidates, len(source), replace=False).tolist())
    return matched


def competitors(x, q, y, donors, view, alpha, records, named_axis, recipes, degree, seed):
    a,b,kept = features(x,q,view)
    gram,cross = kernels(a,b,"linear")
    units = np.repeat("assay",len(y))
    support = np.isfinite(y).sum(0)>=8
    ridge = kernel_predict(gram,cross,y,units,donors,support,(alpha,),minimum=8)[alpha]
    candidates = configurations()
    result = {key:np.repeat(ridge[None],len(grid),axis=0) for key,grid in candidates.items()}
    mapping = loci(records,kept)
    raw = [[r[key] if len(r["direct"]) >= 2 else [] for r in records] for key in COMPONENTS]
    deg = [degree_control(row, degree, seed, candidates=kept) for row in raw]
    random = [draw_generic(row, kept, np.random.default_rng(seed+k)) for k,row in enumerate(raw)]
    rev = {g:i for i,g in enumerate(kept)}
    def indexes(row):
        return np.array([rev[g] for g in row],dtype=int)

    for j in np.flatnonzero(support):
        cols = mapping[j]
        if len(cols[0]) < 2:
            continue
        real = local_components(a,b,cols)
        matched = local_components(a,b,[indexes(row[j]) for row in deg])
        generic = local_components(a,b,[indexes(row[j]) for row in random])
        rx, count = reaction_features(a,b,kept,named_axis,recipes[j],len(cols[2]))
        # Preserve the actual GPR tree topology and replace each available
        # gene once per target. Repeated genes keep their shared substitution.
        used = [int(kept[i]) for i in cols[0]]
        selected = degree_control([used], degree, seed+7919, candidates=kept, paired=True)[0]
        substitution = {named_axis[i]:named_axis[j] for i,j in selected.items()}
        shuffled, _ = reaction_features(a,b,kept,named_axis,recipes[j],len(cols[2]),substitution)
        if count:
            raw_component = local_components(a,b,[peak_screen(a,y[:,j],donors,count)])[0]
        else:
            raw_component = None
        ordinary = local_components(a,b,[peak_screen(a,y[:,j],donors,len(cols[2]))])[0]
        compare = {
            "v1_pathway": [real[2]], "hierarchical":real, "adaptive":real,
            "reaction_features":[rx], "reaction_raw_local":[raw_component],
            "reaction_random_graph":[shuffled], "matched_nonbiological":generic,
            "matched_random_graph":matched, "ordinary_local":[ordinary],
        }
        for name, parts in compare.items():
            for k, weights in enumerate(candidates[name][1:],1):
                if not any(z is not None and w for z,w in zip(parts,weights,strict=True)):
                    continue
                g,c = gram.copy(),cross.copy()
                for z,w in zip(parts,weights,strict=True):
                    if z is not None and w:
                        g += w*z[0]
                        c += w*z[1]
                result[name][k,:,j] = kernel_predict(g,c,y[:,j,None],units,donors,np.ones(1,bool),
                                                    (alpha,),minimum=8)[alpha][:,0]
    return ridge,result


def choose(scores, per_target):
    s = np.stack(scores)
    n = np.isfinite(s).sum(0)
    avg = np.divide(np.nansum(s,axis=0), n, out=np.full(n.shape,np.nan), where=n>=2)
    common = np.isfinite(avg).all(0)
    if not common.any():
        return 0
    shared = avg[:, common].mean(1)
    if not per_target:
        return int(np.argmax(shared))
    # Shrink a target's inner score toward assay-wide estimates. All options
    # include zero increment and ties resolve toward stronger shrinkage.
    out = np.full(avg.shape[-1],int(np.argmax(shared)))
    out[common] = np.argmax(.75*shared[:,None]+.25*avg[:,common],axis=0)
    return out


def fit_panel(panel, folds, records, genes, recipes, degree):
    x,y,d = panel.x_fit,panel.y_fit,panel.fit_donors
    opts = configurations()
    predictions = {name:np.full(y.shape,np.nan,np.float32) for name in ("ridge",*opts)}
    by_seed = {s:{name:output.copy() for name,output in predictions.items()} for s in SEEDS}
    audit = []
    eligible = np.array([len(r["direct"])>=2 for r in records])
    for i, fold in enumerate(folds):
        test = fold[panel.fit_rows]
        train = ~test
        if not test.any():
            continue
        if set(d[test]) & set(d[train]):
            raise ValueError("A donor was assigned to training and query")
        view,alpha = choose_ridge(x[train],y[train],d[train],panel.inherited_transform)[0]
        for seed in SEEDS:
            selected = defaultdict(list)
            if eligible.any():
                for keep,val in grouped_splits(d[train],f"gpr-v2-train-only/{seed}"):
                    yy = y[train][keep]
                    norm = scale(yy,panel.inherited_transform)
                    view_inner,alpha_inner = choose_ridge(x[train][keep],yy,d[train][keep],panel.inherited_transform)[0]
                    _, candidates = competitors(x[train][keep],x[train][val],
                        transform(yy,norm,panel.inherited_transform),d[train][keep],view_inner,alpha_inner,
                        records,genes,recipes,degree,seed)
                    for key,value in candidates.items():
                        use = np.ones(len(eligible),bool) if key == "v1_pathway" else eligible
                        # Reproduce the v1 pathway weighting on matched outer folds using a separately fit baseline.
                        selected[key].append(tuning_array(transform(y[train][val],norm,panel.inherited_transform),value,use))
            norm = scale(y[train],panel.inherited_transform)
            ridge,candidates = competitors(x[train],x[test],
                transform(y[train],norm,panel.inherited_transform),d[train],view,alpha,
                records,genes,recipes,degree,seed)
            by_seed[seed]["ridge"][test] = ridge*norm[1]+norm[0]
            used = {}
            for name,candidate in candidates.items():
                choice = choose(selected[name],name in ("adaptive","matched_nonbiological","matched_random_graph")) if name in selected else 0
                picked = candidate[choice] if np.isscalar(choice) else candidate[choice,:,np.arange(len(choice))].T
                by_seed[seed][name][test] = picked*norm[1]+norm[0]
                used[name] = [int(choice)] if np.isscalar(choice) else np.bincount(choice,minlength=len(opts[name])).tolist()
            audit.append({"outer_fold":i,"seed":seed,"fit_donors":len(set(d[train])),
                          "query_donors":len(set(d[test])),"donor_overlap":0,
                          "ridge":{"view":view,"alpha":alpha},"weights":used})
    return by_seed,audit


def run(release,scope,mapping,gem,previous,out):
    os.umask(0o077)
    out.mkdir(parents=True,exist_ok=True)
    metadata = read_mapping(mapping,scope)
    by_panel = metadata["panels"]
    registry = gem/"processed/network_registry.json"
    if file_digest(registry)!=metadata["registry_sha256"]:
        raise ValueError("Reaction trees must come from the frozen mapping registry")
    recipes = rules_for(metadata,json.loads(registry.read_text()))
    degree = {int(g):int(n) for g,n in metadata["gene_degree"].items()}
    contract,panels,folds = protocol(release,scope)
    from metacompass.metabolic_published_compare import aligned
    receipts, pooled, seeds_by_panel = {},{},{}
    for panel in panels:
        records = by_panel[panel.name]
        if [r["target"] for r in records] != panel.targets.tolist():
            raise ValueError("The assay axis differs from the frozen chemistry")
        by_seed,receipts[panel.name] = fit_panel(panel,folds,records,metadata["gene_axis"],recipes[panel.name],degree)
        old = aligned(previous/"gpr-controlled"/f"{panel.name}.npz",panel,"pathway")
        metaridge = aligned(previous.parent/"round2-frozen-bulkformer-global"/f"{panel.name}.npz",panel,"episodic_mixture")
        merged = {k:np.mean([v[k] for v in by_seed.values()],axis=0) for k in by_seed[SEEDS[0]]}
        for m in (by_seed.values()):
            m.update(frozen_v1_pathway=old,metaridge=metaridge)
        merged.update(frozen_v1_pathway=old,metaridge=metaridge)
        pooled[panel.name],seeds_by_panel[panel.name] = merged,by_seed
        save_predictions(out,panel,merged,folds)
        print(panel.name,len(panel.fit_rows),int(sum(len(r["direct"])>=2 for r in records)),flush=True)
    result = summarize(contract,panels,pooled,seeds_by_panel,by_panel,SEEDS)
    result.update({"source_sha256":file_digest(Path(__file__)), "map_sha256":file_digest(mapping),
                   "scope_sha256":file_digest(scope/"contract.json"), "registry_sha256":file_digest(registry),
                   "nested_choice_grid":configurations(),"fold_receipts":receipts,
                   "prediction_file_sha256":{p.name:file_digest(out/f"{p.name}.npz") for p in panels}})
    json_write(out/"results.json",result)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("release","scope","mapping","gem","previous","out"):
        p.add_argument(f"--{arg}",type=Path,required=True)
    with threadpool_limits(4):
        run(**vars(p.parse_args()))


if __name__=="__main__":
    main()
