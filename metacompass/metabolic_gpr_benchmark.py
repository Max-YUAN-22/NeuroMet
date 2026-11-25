"""Nested donor validation of biological and degree-matched random local kernels."""
import argparse
import hashlib
import os
from pathlib import Path
import time

import numpy as np
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

from data_pipeline.download import file_digest
from metacompass.metabolic_formal_residual import choose_ridge, grouped_splits, scale, transform
from metacompass.metabolic_published_protocol import assessment, protocol, read_mapping, save_predictions
from metacompass.v6_baselines import features, kernel_predict, kernels
from metacompass.v71_data import json_write

WEIGHTS = (0., .1, .25)
CONTROL_SEEDS = (3019, 3027, 3041)


def degree_control(rows, degree, seed, candidates=None, *, paired=False):
    """Match cardinality and nearest GPR degree, excluding the true local genes."""
    rng = np.random.default_rng(seed)
    members = np.array(sorted(degree) if candidates is None else [i for i in candidates if i in degree])
    ranks = np.array([degree[g] for g in members])
    control = []
    for row in rows:
        pool = ~np.isin(members, row)
        outcome = []
        true = rng.permutation(np.intersect1d(row, members))
        for gene in true:
            distance = np.where(pool, np.abs(ranks - degree[gene]), np.inf)
            distance_min = distance.min()
            if not np.isfinite(distance_min):
                raise ValueError("Too few non-neighborhood genes for matched randomization")
            candidates = np.flatnonzero(distance == distance_min)
            index = rng.choice(candidates)
            pool[index] = False
            outcome.append(int(members[index]))
        control.append(dict(zip(map(int,true),outcome,strict=True)) if paired else sorted(outcome))
    return control


def paths(x, q, y, donors, view, alpha, neighborhoods, degree, salt):
    a, b, kept = features(x, q, view)
    units = np.repeat("single assay", len(y))
    gram, cross = kernels(a, b, "linear")
    valid = np.isfinite(y).sum(0) >= 8
    control = kernel_predict(gram, cross, y, units, donors, valid, (alpha,), minimum=8)[alpha]
    result = {}
    for mode, adjacency in neighborhoods.items():
        if "_random_" in mode:
            seed = int(mode.rsplit("_", 1)[-1])
            adjacency = degree_control(adjacency, degree, seed+salt, candidates=kept)
        predictions = [control.copy() for _ in WEIGHTS]
        for j in np.flatnonzero(valid):
            local_axis = np.flatnonzero(np.isin(kept, adjacency[j]))
            if len(local_axis) < 2:
                continue
            local, local_q = kernels(a[:, local_axis], b[:, local_axis], "linear")
            for k, w in enumerate(WEIGHTS[1:], 1):
                predictions[k][:, j] = kernel_predict(gram + w*local, cross + w*local_q, y[:, j, None],
                                          units, donors, np.ones(1, bool), (alpha,), minimum=8)[alpha][:, 0]
        result[mode] = np.stack(predictions)
    return control, result


def tuning_array(y, fitted, selection):
    present = np.isfinite(y)[None] & np.isfinite(fitted)
    truth, pred = (rankdata(np.where(present, a, np.nan), axis=1, nan_policy="omit")
                   for a in (y[None], fitted))
    center = (present.sum(1, keepdims=True) + 1) / 2
    truth, pred = (np.where(present, a-center, 0.) for a in (truth, pred))
    denom = (np.square(truth).sum(1)*np.square(pred).sum(1))**.5
    score = np.divide((truth*pred).sum(1), denom, out=np.zeros_like(denom), where=denom > 0)
    score[present.sum(1) < 4] = np.nan
    score[:, ~selection] = np.nan
    return score


def select(scores, target_conditioned):
    scores = np.stack(scores)
    available = np.isfinite(scores).sum(0)
    numer = np.nansum(scores, axis=0)
    means = np.divide(numer, available, out=np.full_like(numer, np.nan), where=available >= 2)
    comparable = np.isfinite(means).all(0)
    if not comparable.any():
        return 0
    panel = means[:, comparable].mean(1)
    if not target_conditioned:
        return int(np.argmax(panel))
    blend = np.broadcast_to(panel[:, None], means.shape).copy()
    blend[:, comparable] = .75*panel[:, None] + .25*means[:, comparable]
    return np.argmax(blend, axis=0)


def fit_panel(panel, folds, neighborhoods, degree, salt):
    names = [*neighborhoods, "direct_shrunk"] if "direct" in neighborhoods else list(neighborhoods)
    x, y, d = panel.x_fit, panel.y_fit, panel.fit_donors
    predictions = {k: np.full(y.shape, np.nan, np.float32) for k in ("ridge", *names)}
    choices = []
    active = {k: np.array([len(i) >= 2 for i in rows]) for k, rows in neighborhoods.items()}
    for num, fold in enumerate(folds):
        test = fold[panel.fit_rows]
        if not test.any():
            continue
        train = ~test
        if set(d[train]) & set(d[test]):
            raise ValueError("Outer donor overlap")
        view, alpha = choose_ridge(x[train], y[train], d[train], panel.inherited_transform)[0]
        scores = {key: [] for key in neighborhoods if active[key].any()}
        for keep, val in grouped_splits(d[train], "local-kernel-shrinkage-v1"):
            if not scores:
                break
            yy = y[train][keep]
            iview, ialpha = choose_ridge(x[train][keep], yy, d[train][keep], panel.inherited_transform)[0]
            center = scale(yy, panel.inherited_transform)
            z = transform(yy, center, panel.inherited_transform)
            truth = transform(y[train][val], center, panel.inherited_transform)
            _, estimates = paths(x[train][keep], x[train][val], z, d[train][keep],
                                 iview, ialpha, {k: neighborhoods[k] for k in scores}, degree, salt)
            for key, estimate in estimates.items():
                selection = np.ones(y.shape[1], bool) if key.startswith("legacy_") else active[key]
                scores[key].append(tuning_array(truth, estimate, selection))
        norm = scale(y[train], panel.inherited_transform)
        control, estimates = paths(x[train], x[test], transform(y[train], norm, panel.inherited_transform),
                                   d[train], view, alpha, neighborhoods, degree, salt)
        if "direct" in estimates:
            estimates["direct_shrunk"] = estimates["direct"]
        selected = {}
        for k, v in estimates.items():
            base = "direct" if k == "direct_shrunk" else k
            indices = select(scores[base], k == "direct_shrunk") if base in scores else 0
            chosen = v[indices] if np.isscalar(indices) else v[indices, :, np.arange(len(indices))].T
            predictions[k][test] = chosen*norm[1] + norm[0]
            selected[k] = (WEIGHTS[indices] if np.isscalar(indices) else
                           {str(w): int((indices == i).sum()) for i, w in enumerate(WEIGHTS)})
        predictions["ridge"][test] = control * norm[1] + norm[0]
        choices.append({"fold": num, "ridge_view": view, "ridge_penalty": alpha, "weights": selected})
    return predictions, choices


def compound_influence(result, mapping):
    """Report mapped-subset point sensitivity to removing every parent compound."""
    report = {}
    for method in ("direct", "reaction", "pathway", "direct_shrunk"):
        subset = result["methods"][method]["mapped"]["panels"]
        panels = {}
        for panel, values in subset.items():
            parents = {r["target"]:r["parent"] for r in mapping[panel]}
            panels[panel] = [(parents[r["index"]], r["model"]-r["ridge"]) for r in values["targets_detail"]]
        drop = {}
        for omitted in sorted({p for rows in panels.values() for p, _ in rows}):
            remaining = [[delta for parent, delta in rows if parent != omitted] for rows in panels.values()]
            drop[omitted] = float(np.mean([np.mean(panel) for panel in remaining if panel]))
        report[method] = {"leave_one_parent_out_delta":drop, "coordinates":sum(map(len,panels.values())),
                          "unique_parents":len(drop), "panel_deltas":{
                            key:float(np.mean([delta for _,delta in rows])) for key, rows in panels.items()}}
    return report


def audit_degree_matching(panels, folds, manifest, choices):
    degree = {int(g):int(n) for g, n in manifest["gene_degree"].items()}
    report = {mode:[] for mode in ("direct", "reaction", "pathway")}
    for p in panels:
        rows = manifest["panels"][p.name]
        salt = int.from_bytes(hashlib.sha256(p.name.encode()).digest()[:4], "little")
        for record in choices[p.name]:
            held = folds[record["fold"]][p.fit_rows]
            _, _, kept = features(p.x_fit[~held], p.x_fit[held], record["ridge_view"])
            allowed = [g for g in kept if g in degree]
            for mode, observed in report.items():
                structural = [r[mode] for r in rows if len(r["direct"]) >= 2]
                for seed in CONTROL_SEEDS:
                    randomized = degree_control(structural, degree, seed+salt, candidates=kept)
                    for true, random in zip(structural, randomized, strict=True):
                        a = np.sort([degree[g] for g in np.intersect1d(allowed, true)])
                        b = np.sort([degree[g] for g in random])
                        if len(a) != len(b):
                            raise ValueError("Random prior changed the fold-visible local cardinality")
                        observed.extend(np.abs(a-b).tolist())
    return {k:{"matched_gene_instances":len(v), "exact_degree_fraction":float(np.mean(np.array(v)==0)),
               "mean_absolute_degree_difference":float(np.mean(v))} for k,v in report.items() if v}


def run(release, scope, mapping, legacy, out):
    os.umask(0o077)
    out.mkdir(parents=True, exist_ok=True)
    manifest = read_mapping(mapping, scope)
    contract, panels, folds = protocol(release, scope)
    degree = {int(k): int(v) for k, v in manifest["gene_degree"].items()}
    all_predictions, all_choices = {}, {}
    for panel in panels:
        start = time.monotonic()
        rows = manifest["panels"][panel.name]
        if list(panel.targets) != [r["target"] for r in rows]:
            raise ValueError("Target order changed after freezing mapping")
        neighborhoods = {
            label: [r[label] if len(r["direct"]) >= 2 else [] for r in rows]
            for label in ("direct", "reaction", "pathway")
        }
        salt = int.from_bytes(hashlib.sha256(panel.name.encode()).digest()[:4], "little")
        for family in ("direct", "reaction", "pathway"):
            for seed in CONTROL_SEEDS:
                neighborhoods[f"{family}_random_{seed}"] = neighborhoods[family]
        predictions, choices = fit_panel(panel, folds, neighborhoods, degree, salt)
        with np.load(legacy / f"{panel.name}.npz", allow_pickle=False) as old:
            if not (np.array_equal(old["rows"], panel.fit_rows) and np.array_equal(old["targets"], panel.targets)
                    and np.allclose(predictions["ridge"], old["ridge"], equal_nan=True, rtol=1e-5, atol=1e-6)):
                raise ValueError(f"Historical local-kernel reference differs for {panel.name}")
            predictions["original"] = old["neighborhood"]
        save_predictions(out, panel, predictions, folds)
        all_predictions[panel.name], all_choices[panel.name] = predictions, choices
        print(panel.name, "seconds", round(time.monotonic()-start, 1), flush=True)
    result = assessment(contract, panels, all_predictions, manifest["panels"])
    result.update({"mapping_sha256": file_digest(mapping), "scope_sha256": file_digest(scope/"contract.json"),
                   "source_sha256": file_digest(Path(__file__)), "inner_selection": all_choices})
    json_write(out/"results.json", result)
    comparisons = {}
    for label in ("direct", "reaction", "pathway"):
        contrasts = {p.name: {label: all_predictions[p.name][label],
                     "ridge": np.mean([all_predictions[p.name][f"{label}_random_{s}"] for s in CONTROL_SEEDS], axis=0)}
                     for p in panels}
        report = assessment(contract, panels, contrasts, manifest["panels"])
        comparisons[label] = report["methods"][label]
    json_write(out/"matched_random_contrasts.json", {"control": "mean predictions of three fold-matched random priors",
               "result_field_ridge_refers_to": "matched random prior; both models share the identical global Ridge",
               "methods": comparisons})
    json_write(out/"compound_influence.json", compound_influence(result, manifest["panels"]))
    json_write(out/"degree_match_audit.json", audit_degree_matching(panels, folds, manifest, all_choices))


def legacy_controls(release, scope, mapping, legacy, out, gem):
    from metacompass.v8_train import Study

    os.umask(0o077)
    out.mkdir(parents=True, exist_ok=True)
    manifest = read_mapping(mapping, scope)
    contract, panels, folds = protocol(release, scope)
    study = Study(release/"prepared", gem, contract["evaluation_seed"], contract["evaluation_targets"],
                  added=release/"assays", panel_scope=contract["metabolism_development_panels"],
                  split="inner", separate_assays=True)
    by_panel = {p.label:p for p in study.slices}
    degree = {int(k):int(v) for k,v in manifest["gene_degree"].items()}
    aliases = [f"legacy_random_{seed}" for seed in CONTROL_SEEDS]
    compiled, choices = {}, {}
    for p in panels:
        anchors = by_panel[p.name].anchors[p.targets]
        neighborhoods = [sorted(set(row[row >= 0])) for row in anchors]
        active = [len(row)>=2 for row in neighborhoods]
        if active != [r["original_mapped"] for r in manifest["panels"][p.name]]:
            raise ValueError("Historic targets changed relative to the audited neighborhood map")
        salt = int.from_bytes(hashlib.sha256(p.name.encode()).digest()[:4], "little")
        predictions, choices[p.name] = fit_panel(p, folds, dict.fromkeys(aliases, neighborhoods), degree, salt)
        with np.load(legacy/f"{p.name}.npz", allow_pickle=False) as archive:
            if not np.allclose(archive["ridge"], predictions["ridge"], equal_nan=True):
                raise ValueError("Historic random priors use a different Ridge anchor")
            predictions["original"] = archive["neighborhood"]
        predictions["mean_random_prior"] = np.mean([predictions[k] for k in aliases],axis=0)
        save_predictions(out, p, predictions, folds)
        compiled[p.name] = predictions
    by_ridge = assessment(contract, panels, compiled, manifest["panels"], endpoints=("all","original_mapped"))
    direct = {p.name:{"original":compiled[p.name]["original"],"ridge":compiled[p.name]["mean_random_prior"]}
              for p in panels}
    contrasted = assessment(contract, panels, direct, manifest["panels"], endpoints=("all","original_mapped"))
    json_write(out/"results.json", {"source_sha256":file_digest(Path(__file__)), "inner_selection":choices,
         "versus_ridge":by_ridge,"versus_matched_random":contrasted,
         "result_field_ridge_in_matched_random_section": "mean predictions of three degree-matched random priors"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("release", "scope", "mapping", "legacy", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--legacy-control-gem", type=Path)
    args = parser.parse_args()
    with threadpool_limits(4):
        kwargs = vars(args)
        gem = kwargs.pop("legacy_control_gem")
        if gem is None:
            run(**kwargs)
        else:
            legacy_controls(**kwargs, gem=gem)


if __name__ == "__main__":
    main()
