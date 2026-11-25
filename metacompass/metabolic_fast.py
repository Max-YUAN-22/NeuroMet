"""Donor-cross-fitted fast predictors for the frozen v1.2 Track A task."""

import argparse
import csv
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
from scipy.stats import rankdata
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits
import torch
from torch import nn

from data_pipeline.download import file_digest
from metacompass.metabolic_formal_baselines import RIDGE, SEEDS, load_panels, mlp_paths, scale_targets, score
from metacompass.metabolic_formal_residual import choose_ridge, full_linear_span, grouped_splits, oof_ridge, scale, transform
from metacompass.metabolic_program_data import donor_partition
from metacompass.v5_experiment import _source_weights
from metacompass.v6_baselines import features, kernel_predict, kernels, mask_groups
from metacompass.v71_data import json_write
from metacompass.v71_train import correlation
from metacompass.v8_upstream import WEIGHTS


VIEWS = ("log", "rank")
WIDE_RIDGE = tuple(sorted(set(RIDGE) | set(np.logspace(-3, 3, 13).tolist())))
EXTRAS = (("rank", .25), ("rank", 1.), ("rbf", .25), ("rbf", 1.), ("frozen", .25),
          ("frozen", 1.), ("rank+frozen", .5), ("rbf+frozen", .5))
RANKS = (4, 8, 16, 32)
SHRINKAGE = (.25, .5, .75)
RESIDUAL_OPTIONS = (("raw", 4), ("raw", 8), ("frozen", 4), ("joint", 8))
GAINS = (0., .25, .5, 1.)
MIN_FIT = 8
FAMILIES = ("Ridge wide", "RRR", "Output shrinkage", "MetaRidge", "Low-rank residual")
D1_MIXTURES = (0., .25, 1.)
RBF_BANDWIDTH = (.125, .5, 2.)
D1_RANKS = (2, 4, 8, 16)
ADAPTIVE_STRENGTHS = (.005, .02, .05, .15, .5, 1., 3., 8., 25., 80.)
POOLING = (0., .01, .05, .20, 1., float("inf"))


def checked_cache(packet, cache, scope, cache_scope, panel_items):
    receipt = json.loads((cache / "completed.json").read_text())
    value_path = cache / "pooled.npy"
    if (receipt["input_sha256"] != file_digest(packet) or receipt["feature_sha256"] != file_digest(value_path)
            or receipt["weight_sha256"] != WEIGHTS or receipt["pooling"] != "mean-observed-v1"
            or receipt["upstream"]["trainable_parameters"] != 0):
        raise ValueError("Frozen RNA embedding receipt differs from the pinned inputs")
    probe_config = json.loads(cache_scope.read_text())
    config = json.loads(scope.read_text())
    for key in ("prepared_manifest_sha256", "donor_split_sha256", "evaluation_seed", "evaluation_targets",
                "metabolism_development_panels", "gene_limit"):
        if probe_config[key] != config[key]:
            raise ValueError(f"Frozen RNA embedding scope differs for {key}")
    with np.load(packet, allow_pickle=False) as source:
        rows = source["row"]
        packet_rna = source["x"]
        if (str(source["scope_sha256"]) != file_digest(cache_scope)
                or str(source["manifest_sha256"]) != panel_items[0][1][0]):
            raise ValueError("Frozen RNA embedding scope has changed")
    required = np.unique(np.concatenate([part for p, _ in panel_items for part in (p.fit_rows, p.dev_rows)]))
    values = np.load(value_path, mmap_mode="r")
    if (not np.array_equal(rows, required) or not np.array_equal(rows, np.load(cache / "rows.npy"))
            or not np.load(cache / "done.npy").all() or values.shape != (len(rows), receipt["width"])
            or not np.isfinite(values).all()):
        raise ValueError("Frozen RNA cache row axis, completion or feature dimensions do not agree")
    for panel, _ in panel_items:
        for axis, rna in ((panel.fit_rows, panel.x_fit), (panel.dev_rows, panel.x_dev)):
            if not np.array_equal(packet_rna[np.searchsorted(rows, axis)], rna, equal_nan=True):
                raise ValueError(f"Frozen RNA packet row values differ for {panel.name}")
    return values, rows, receipt


def solve_bank(gram, cross, y, donors, penalties):
    return kernel_predict(gram, cross, y, np.repeat("same assay", len(y)), donors,
                          np.isfinite(y).sum(0) >= MIN_FIT, penalties, minimum=MIN_FIT)


def verify_anchor(gram, cross, y, donors, penalty, production):
    """Compare the explicit KKT intercept solve and production Cholesky solve."""
    direct = np.full(y.shape[1], False)
    max_abs = 0.
    for rows, outputs in mask_groups(y, np.full(y.shape[1], True), MIN_FIT):
        d = len(rows)
        a = gram[np.ix_(rows, rows)].copy()
        a.flat[::d + 1] += penalty / _source_weights(np.repeat("same assay", d), donors[rows])
        queries = cross[:, rows]
        targets = y[np.ix_(rows, outputs)]
        ones = np.ones((d, 1))
        intercept_system = np.block([[a, ones], [ones.T, np.zeros((1, 1))]])
        estimate = np.linalg.solve(intercept_system, np.vstack((targets, np.zeros((1, len(outputs))))))
        primary = queries @ estimate[:-1] + estimate[-1]
        direct[outputs] = True
        alternate = np.linalg.solve(a, np.column_stack((targets, ones)))
        offset = alternate[:, :-1].sum(0) / alternate[:, -1].sum()
        other = queries @ (alternate[:, :-1] - alternate[:, -1, None] * offset) + offset
        max_abs = max(max_abs, float(np.max(np.abs(primary - other))))
        if not np.allclose(primary.astype(np.float32), production[:, outputs], atol=1e-7, rtol=1e-7):
            raise ValueError("Unpenalized KKT intercept differs from production float32 export")
    if max_abs >= 1e-8 or not np.array_equal(np.isfinite(production).all(0), direct):
        raise ValueError("Exact masked Ridge float64 equivalence bound or support failed")
    return max_abs


def add_kernels(anchor, extra, weight):
    if weight == 0:
        return anchor
    scale_factor = float(np.trace(extra[0]) / len(extra[0]))
    if not np.isfinite(scale_factor) or scale_factor <= 0:
        raise ValueError("Auxiliary kernel normalization needs positive fit trace")
    return tuple(a + weight * b / scale_factor for a, b in zip(anchor, extra, strict=True))


def feature_banks(x, q, hidden, hidden_q):
    n = len(x)
    result = {}
    for v in VIEWS:
        a, b, axis = features(x, q, v)
        k, cross = kernels(a, b, "linear")
        result[v] = (a, b, axis, (k, np.vstack((k, cross))))
    a, b, _ = result["log"][:3]
    raw_rbf = kernels(a, np.vstack((a, b)), "rbf")
    a, b, _ = features(hidden, hidden_q, "log")
    frozen = kernels(a, np.vstack((a, b)), "linear")
    return result, {"rbf": raw_rbf, "rank": result["rank"][3], "frozen": frozen}, n


def output_projection(fitted, query, donors, rank, strength):
    """Project centered fitted Ridge scores, retaining unavailable target axes."""
    if strength == 0:
        return query.copy()
    available = np.isfinite(fitted).all(0)
    result = query.copy()
    if not available.any():
        return result
    _, inverse, count = np.unique(donors, return_inverse=True, return_counts=True)
    weights = 1. / count[inverse]
    center = np.average(fitted[:, available], weights=weights, axis=0)
    _, _, vectors = np.linalg.svd((fitted[:, available] - center) * np.sqrt(weights[:, None]), full_matrices=False)
    if rank >= min(fitted.shape[0], int(available.sum())):
        return result
    vectors = vectors[:rank]
    centered_query = query[:, available] - center
    result[:, available] = ((1 - strength) * centered_query + strength * (centered_query @ vectors.T) @ vectors + center)
    return result


def tune_anchor(paths, wanted):
    eligible = [(float(np.mean(values)), (view, alpha)) for (view, alpha), values in paths.items()
                if alpha in wanted and all(value is not None for value in values)]
    if not eligible:
        raise ValueError("No usable Ridge hyperparameter grid point")
    return max(eligible)[1]


def residual_inputs(x, q, h, hq, kind, view):
    blocks = []
    for name in ({"joint": ("raw", "frozen"), "raw": ("raw",), "frozen": ("frozen",)}[kind]):
        a, b, _ = features(x, q, view) if name == "raw" else features(h, hq, "log")
        count = min(12, len(x) - 1, a.shape[1])
        pca = PCA(n_components=count, whiten=True, svd_solver="randomized", random_state=3019)
        blocks.append((pca.fit_transform(a), pca.transform(b)))
    return tuple(torch.from_numpy(np.ascontiguousarray(np.concatenate(parts, axis=1), dtype=np.float32))
                 for parts in zip(*blocks, strict=True))


def train_residual(train, query, residual, donors, rank, seeds):
    observed = np.isfinite(residual)
    keep = observed.sum(0) >= MIN_FIT
    if not keep.any():
        return np.zeros((len(seeds), len(query), residual.shape[1]), np.float32)
    _, reverse, repeats = np.unique(donors, return_inverse=True, return_counts=True)
    weights = torch.as_tensor(observed[:, keep] / repeats[reverse, None], dtype=torch.float32)
    target = torch.as_tensor(np.where(observed[:, keep], residual[:, keep], 0.), dtype=torch.float32)
    total = weights.sum(0).clamp_min(1)
    values = np.zeros((len(seeds), len(query), residual.shape[1]), np.float32)
    for i, seed in enumerate(seeds):
        torch.manual_seed(seed)
        model = nn.Sequential(nn.Linear(train.shape[1], 24), nn.GELU(), nn.Linear(24, rank),
                              nn.Linear(rank, int(keep.sum()), bias=False))
        nn.init.zeros_(model[-1].weight)
        with torch.inference_mode():
            if torch.count_nonzero(model(query)):
                raise ValueError("Residual head initialization must exactly recover Ridge")
        optimizer = torch.optim.AdamW(model.parameters(), lr=.005, weight_decay=.05)
        for _ in range(80):
            optimizer.zero_grad()
            objective = (((model(train) - target).square() * weights).sum(0) / total).mean()
            objective.backward()
            optimizer.step()
        with torch.inference_mode():
            values[i][:, keep] = model(query).numpy()
    return values


def fit_low_rank(train, query, y, donors, rank, penalty, seed, encode=False):
    """Fit finite-only penalized low-rank regression or return its learned RNA encoder."""
    observed = np.isfinite(y)
    keep = observed.sum(0) >= MIN_FIT
    t = torch.as_tensor(np.where(observed[:, keep], y[:, keep], 0.), dtype=torch.float32)
    weights = np.zeros(y.shape, np.float32)
    for rows, outputs in mask_groups(y, keep, MIN_FIT):
        weights[np.ix_(rows, outputs)] = _source_weights(np.repeat("same assay", len(rows)), donors[rows])[:, None]
    w = torch.from_numpy(weights[:, keep])
    if not keep.any():
        return (train.numpy(), query.numpy()) if encode else np.full((len(query), y.shape[1]), np.nan, np.float32)
    torch.manual_seed(seed)
    left = nn.Sequential(nn.Linear(train.shape[1], 24), nn.GELU(), nn.Linear(24, rank)) if encode else nn.Linear(train.shape[1], rank, bias=False)
    right = nn.Linear(rank, int(keep.sum()), bias=True)
    with torch.no_grad():
        right.bias.copy_((t * w).sum(0) / w.sum(0))
    optimizer = torch.optim.Adam([*left.parameters(), *right.parameters()], lr=.02)
    for _ in range(180):
        optimizer.zero_grad()
        loss = ((right(left(train)) - t).square() * w).sum()
        regularizer = right.weight.square().sum() + sum(p.square().sum() for p in left.parameters())
        objective = (loss + penalty * regularizer) / w.sum()
        objective.backward()
        optimizer.step()
    with torch.inference_mode():
        if encode:
            return left(train).numpy(), left(query).numpy()
        out = np.full((len(query), y.shape[1]), np.nan, np.float32)
        out[:, keep] = right(left(query)).numpy()
    return out


def d1_candidates(x, q, y, h, hq, donors, anchor_view, configs=None, seeds=(3019,)):
    """Run ADR D1 ablations on a fitting fold and its separate query RNA."""
    grid = {"Masked RRR": [(r, p) for r in D1_RANKS for p in RIDGE],
            "Raw RBF": [(gamma, a) for gamma in RBF_BANDWIDTH for a in RIDGE],
            "Raw + RBF": [(g, mix, a) for g in RBF_BANDWIDTH for mix in D1_MIXTURES[1:] for a in RIDGE],
            "Frozen BulkFormer Ridge": [(a,) for a in RIDGE],
            "Frozen BulkFormer MLP": [(32, .005), (64, .05)],
            "Learned RNA representation Ridge": [(a,) for a in RIDGE]}
    if configs is not None:
        grid = {method: [config] for method, config in configs.items()}
    a, b, _ = features(x, q, anchor_view)
    gram = kernels(a, b, "linear")
    raw_t, raw_q = map(torch.from_numpy, full_linear_span(a, b))
    result = {name: {} for name in grid}
    for rank, penalty in grid["Masked RRR"]:
        result["Masked RRR"][rank, penalty] = [fit_low_rank(raw_t, raw_q, y, donors, rank, penalty, seed) for seed in seeds]

    fit_diag = gram[0].diagonal()
    query_diag = np.square(b, dtype=np.float64).mean(1)
    fit_d2 = np.maximum(fit_diag[:, None] + fit_diag[None, :] - 2 * gram[0], 0.)
    query_d2 = np.maximum(query_diag[:, None] + fit_diag[None, :] - 2 * gram[1], 0.)
    for family in ("Raw RBF", "Raw + RBF"):
        for choice in grid[family]:
            gamma, penalty = choice[0], choice[-1]
            fit_kernel = np.exp(-gamma * fit_d2)
            np.fill_diagonal(fit_kernel, 1.)
            bank = fit_kernel, np.exp(-gamma * query_d2)
            if family == "Raw + RBF":
                bank = add_kernels(gram, bank, choice[1])
            result[family][choice] = [solve_bank(*bank, y, donors, (penalty,))[penalty]]

    p, r, _ = features(h, hq, "log")
    for alpha in (config[0] for config in grid["Frozen BulkFormer Ridge"]):
        result["Frozen BulkFormer Ridge"][alpha,] = [solve_bank(*kernels(p, r, "linear"), y, donors, (alpha,))[alpha]]
    result["Frozen BulkFormer MLP"] = mlp_paths(p, r, y, donors, grid["Frozen BulkFormer MLP"], seeds)
    learn = {config: [] for config in grid["Learned RNA representation Ridge"]}
    inputs = residual_inputs(x, q, h, hq, "raw", anchor_view)
    for seed in seeds:
        train, query = fit_low_rank(*inputs, y, donors, 8, 1., seed, encode=True)
        solutions = solve_bank(*kernels(train, query, "linear"), y, donors, tuple(config[0] for config in learn))
        for alpha, pred in solutions.items():
            learn[alpha,].append(pred)
    result["Learned RNA representation Ridge"] = learn
    return {name: {key: np.stack(values) for key, values in paths.items()} for name, paths in result.items()}


def d1_panel(panel, h, hq, baseline):
    fits = {}
    for fit, query in grouped_splits(panel.fit_donors, "formal-a-tune/3019"):
        train, assess = panel.x_fit[fit], panel.x_fit[query]
        target, val = panel.y_fit[fit], panel.y_fit[query]
        donor = panel.fit_donors[fit]
        view, _ = choose_ridge(train, target, donor, panel.inherited_transform)[0]
        y, yh = scale_targets(target, val, panel.inherited_transform)
        for model, paths in d1_candidates(train, assess, y, h[fit], h[query], donor, view).items():
            for k, p in paths.items():
                fits.setdefault(model, {}).setdefault(k, []).append(correlation(yh, p[0], minimum=4)["rho"])
    config = {model: max((np.mean(v), k) for k, v in s.items() if all(x is not None for x in v))[1]
              for model, s in fits.items()}
    reference = baseline["models"]["Ridge"] if baseline is not None else None
    x, q, donors = panel.x_fit, panel.x_dev, panel.fit_donors
    train, truth = scale_targets(panel.y_fit, panel.y_dev, panel.inherited_transform)
    view, alpha = ((reference["view"], reference["hyperparameters"]) if reference is not None
                   else choose_ridge(x, panel.y_fit, donors, panel.inherited_transform)[0])
    raw, query, axis = features(x, q, view)
    base = solve_bank(*kernels(raw, query, "linear"), train, donors, (alpha,))[alpha]
    recorded = correlation(truth, base)["rho"]
    if reference is not None and (recorded != reference["development"]["rho"] or
                                  len(axis) != reference["input_features"]):
        raise ValueError(f"D1 anchors must have identical known paired coordinates for {panel.name}")
    estimates = {"Ridge": base[None]}
    estimates.update({model: paths[config[model]] for model, paths in d1_candidates(
        x, q, train, h, hq, donors, view, config, SEEDS).items()})
    return truth, estimates, {"task": panel.task, "chosen": config, "fit_donors": len(set(donors)),
                             "development_donors": len(set(panel.dev_donors)), "assay_sha256": panel.assay_sha256,
                             "cv_grid": {model: {str(k): v for k, v in paths.items()} for model, paths in fits.items()}}


def adaptive_paths(x, query, raw, donors, inherited, options=POOLING):
    """Partially pool target-specific Ridge penalties towards the panel anchor."""
    view, alpha = choose_ridge(x, raw, donors, inherited)[0]
    powers = tuple(sorted(set(ADAPTIVE_STRENGTHS) | {alpha}))
    anchor = powers.index(alpha)
    objective = np.zeros((len(powers), raw.shape[1]), dtype=np.float64)
    exposures = np.zeros(raw.shape[1], dtype=np.int64)
    for train, val in grouped_splits(donors, "performance-target-penalty-v1"):
        train_y, validation_y = scale_targets(raw[train], raw[val], inherited)
        a, b, _ = features(x[train], x[val], view)
        alternatives = solve_bank(*kernels(a, b, "linear"), train_y, donors[train], powers)
        observed = np.isfinite(validation_y) & np.isfinite(alternatives[alpha])
        exposures += observed.sum(0)
        for i, strength in enumerate(powers):
            error = np.where(observed, alternatives[strength] - validation_y, 0.)
            objective[i] += np.square(error, dtype=np.float64).sum(0)
    objective /= exposures.clip(1)
    fit, transform_values, _ = features(x, query, view)
    fit_y, _ = scale_targets(raw, raw[:0], inherited)
    estimates = solve_bank(*kernels(fit, transform_values, "linear"), fit_y, donors, powers)
    values = np.stack([estimates[p] for p in powers])
    penalty = (np.log(np.asarray(powers)) - np.log(alpha)) ** 2
    out = {}
    for pooling in options:
        choice = (np.full(raw.shape[1], anchor) if np.isinf(pooling) else
                  np.argmin(objective + pooling * penalty[:, None], axis=0))
        choice[exposures < MIN_FIT] = anchor
        out[pooling] = values[choice, :, np.arange(raw.shape[1])].T
    return out, (view, alpha)


def adaptive_panel(panel, hidden_fit, hidden_dev, baseline):
    cv = {g: [] for g in POOLING}
    x, y, d = panel.x_fit, panel.y_fit, panel.fit_donors
    for support, asses in grouped_splits(d, "formal-a-tune/3019"):
        preds, _ = adaptive_paths(x[support], x[asses], y[support], d[support], panel.inherited_transform)
        _, truth = scale_targets(y[support], y[asses], panel.inherited_transform)
        for setting, p in preds.items():
            cv[setting].append(correlation(truth, p, minimum=4)["rho"])
    candidates = [(np.mean(v), g) for g, v in cv.items() if all(x is not None for x in v)]
    selected = max(candidates)[1] if candidates else float("inf")
    preds, setting = adaptive_paths(x, panel.x_dev, y, d, panel.inherited_transform,
                                    options=(float("inf"), selected))
    _, targets = scale_targets(y, panel.y_dev, panel.inherited_transform)
    if baseline is not None:
        reference = baseline["models"]["Ridge"]
        replay_rho = score(targets, preds[float("inf")], panel.identity)[0]["rho"]
        if (setting != (reference["view"], reference["hyperparameters"])
                or replay_rho != reference["development"]["rho"]):
            raise ValueError(f"Adaptive penalty anchor differs for {panel.name}")
    return targets, {"Ridge": preds[float("inf")][None], "Partially pooled target Ridge": preds[selected][None]}, {
        "task": panel.task, "chosen_ridge": setting,
        "chosen_penalty": "panel anchor" if np.isinf(selected) else selected,
        "fit_donors": len(set(d)), "development_donors": len(set(panel.dev_donors)),
        "assay_sha256": panel.assay_sha256, "cv_grid": {str(k): vals for k, vals in cv.items()},
    }


def all_paths(x, q, y, donors, inherited, h, hq, reference, options=None, seeds=(3019,)):
    target_anchor = scale(y, inherited)
    y_norm = transform(y, target_anchor, inherited)
    views, auxiliary, count = feature_banks(x, q, h, hq)
    configs = {} if options is None else dict(options)
    base = {}
    for view, (_, _, _, bank) in views.items():
        selected_penalties = WIDE_RIDGE if options is None else tuple(sorted({
            opt[-1] for family, opt in configs.items() if family in ("Ridge", "Ridge wide") and opt[0] == view
        } | ({reference[1]} if view == reference[0] else set())))
        base[view] = solve_bank(*bank, y_norm, donors, selected_penalties)
    reference_fit = base[reference[0]][reference[1]]
    anchor = reference_fit[count:]
    result = {"Ridge": {reference: anchor[None]}, "Ridge wide": {}}
    for view, predictions in base.items():
        for alpha, prediction in predictions.items():
            if options is None or configs["Ridge wide"] == (view, alpha):
                result["Ridge wide"][view, alpha] = prediction[count:][None]
    for family in ("RRR", "Output shrinkage"):
        grid = ([(rank, 1.) for rank in RANKS] if family == "RRR" else
                [(rank, eta) for rank in RANKS for eta in SHRINKAGE])
        configs_to_run = [(0, 0.)] + grid if options is None else [configs[family]]
        result[family] = {(rank, gain): output_projection(reference_fit[:count], anchor, donors, rank, gain)[None]
                          for rank, gain in configs_to_run}
    meta_grid = [((reference[0], "none", 0., reference[1]))]
    if options is None:
        meta_grid += [(view, extra, gain, penalty) for view in VIEWS for extra, gain in EXTRAS
                      if (view, extra) != ("rank", "rank") for penalty in RIDGE]
    else:
        meta_grid = [configs["MetaRidge"]]
    result["MetaRidge"] = {}
    for view, extra, gain in sorted({entry[:3] for entry in meta_grid}):
        bank = views[view][3]
        for part in extra.split("+") if gain else ():
            bank = add_kernels(bank, auxiliary[part], gain)
        k, c = bank
        penalties = tuple(entry[-1] for entry in meta_grid if entry[:3] == (view, extra, gain))
        values = solve_bank(k, c[count:], y_norm, donors, penalties)
        result["MetaRidge"].update({(view, extra, gain, reg): predict[None] for reg, predict in values.items()})

    # Each residual target comes from an independently tuned Ridge which excluded
    # its entire donor, then is mapped to the current model's target scale.
    result["Low-rank residual"] = {}
    residual_options = ([("none", 0, 0.)] + [(kind, rank, g) for kind, rank in RESIDUAL_OPTIONS for g in GAINS if g]
                        if options is None else [configs["Low-rank residual"]])
    oof_info = None
    if any(config[-1] for config in residual_options):
        oof, folds = oof_ridge(x, y, donors, inherited)
        residual = y_norm - transform(oof, target_anchor, inherited)
        oof_info = {"valid_labels": int(np.isfinite(residual).sum()), "folds": folds}
    for kind, rank in sorted({option[:2] for option in residual_options}):
        if rank:
            train, query = residual_inputs(x, q, h, hq, kind, reference[0])
            correction = train_residual(train, query, residual, donors, rank, seeds)
        else:
            correction = np.zeros((len(seeds),) + anchor.shape, np.float32)
        for entry in [option for option in residual_options if option[:2] == (kind, rank)]:
            result["Low-rank residual"][entry] = anchor[None] + entry[-1] * correction

    # Compare the zero-weight bank and current anchor on every prediction cell.
    k, cross = add_kernels(views[reference[0]][3], auxiliary["frozen"], 0.)
    zero = solve_bank(k, cross[count:], y_norm, donors, (reference[1],))[reference[1]]
    if not np.array_equal(zero, anchor, equal_nan=True):
        raise ValueError("MetaRidge zero additions failed to reproduce the production Ridge predictions")
    return result, views[reference[0]][2], oof_info


def candidate_key(family, options):
    if family == "MetaRidge":
        return (-options[2], options)
    if family in ("RRR", "Output shrinkage", "Low-rank residual"):
        return (-options[-1], options)
    return (0., options)


def panel_experiment(panel, h, hq, baseline):
    tune = list(grouped_splits(panel.fit_donors, "formal-a-tune/3019"))
    raw_scores = {(view, alpha): [] for view in VIEWS for alpha in WIDE_RIDGE}
    fixtures = []
    for train, query in tune:
        x, q, y, yq = panel.x_fit[train], panel.x_fit[query], panel.y_fit[train], panel.y_fit[query]
        d = panel.fit_donors[train]
        yy, truth = scale_targets(y, yq, panel.inherited_transform)
        for view in VIEWS:
            a, b, _ = features(x, q, view)
            for alpha, p in solve_bank(*kernels(a, b, "linear"), yy, d, WIDE_RIDGE).items():
                raw_scores[view, alpha].append(correlation(truth, p, minimum=4)["rho"])
        fixtures.append((x, q, y, truth, d, h[train], h[query]))
    chosen_ridge = tune_anchor(raw_scores, RIDGE)
    wide = tune_anchor(raw_scores, WIDE_RIDGE)
    reference = baseline["models"]["Ridge"] if baseline is not None else None
    if reference is not None and chosen_ridge != (reference["view"], reference["hyperparameters"]):
        raise ValueError(f"Ridge tuning failed production parity on {panel.name}")

    cv = {name: {} for name in FAMILIES}
    # For candidate comparisons, choose the anchor solely inside each training
    # fold. The official Ridge hyperparameter is used only for the final fit.
    for x, q, y, truth, d, hf, hh in fixtures:
        fold_ridge, _ = choose_ridge(x, y, d, panel.inherited_transform)
        paths, _, _ = all_paths(x, q, y, d, panel.inherited_transform, hf, hh, fold_ridge)
        for family in FAMILIES[1:]:
            for key, predictions in paths[family].items():
                # The exact meta fallback is present in every fold, independent of its locally selected raw view.
                if family == "MetaRidge" and key[2] == 0:
                    key = ("anchor", "none", 0., 0.)
                cv[family].setdefault(key, []).append(correlation(truth, predictions[0], minimum=4)["rho"])

    cv["Ridge wide"] = raw_scores
    selected = {"Ridge": chosen_ridge, "Ridge wide": wide}
    all_scores = {"Ridge": float(np.mean(raw_scores[chosen_ridge])), "Ridge wide": float(np.mean(raw_scores[wide]))}
    for family in FAMILIES[1:]:
        choices = [(np.mean(entries), candidate_key(family, key), key) for key, entries in cv[family].items()
                   if len(entries) == len(tune) and all(v is not None for v in entries)]
        best_score, _, best_key = max(choices)
        if family == "MetaRidge" and best_key[0] == "anchor":
            best_key = (chosen_ridge[0], "none", 0., chosen_ridge[1])
        selected[family] = best_key
        all_scores[family] = float(best_score)
    winner = max(all_scores, key=lambda family: all_scores[family])
    fitted, axis, residual_audit = all_paths(panel.x_fit, panel.x_dev, panel.y_fit, panel.fit_donors,
                                            panel.inherited_transform, h, hq, chosen_ridge, selected, SEEDS)
    sy, truth = scale_targets(panel.y_fit, panel.y_dev, panel.inherited_transform)
    predictions = {family: only[selected[family]] for family, only in fitted.items()}
    predictions["Fit-selected portfolio"] = predictions[winner]
    a, b, production_axis = features(panel.x_fit, panel.x_dev, chosen_ridge[0])
    gram, cross = kernels(a, b, "linear")
    production = solve_bank(gram, cross, sy, panel.fit_donors, (chosen_ridge[1],))[chosen_ridge[1]]
    if not (np.array_equal(axis, production_axis) and np.array_equal(production, predictions["Ridge"][0], equal_nan=True)):
        raise ValueError(f"Exact production Ridge export differs for {panel.name}")
    parity = verify_anchor(gram, cross, sy, panel.fit_donors, chosen_ridge[1], production)
    ref_check, _ = score(truth, predictions["Ridge"][0], panel.identity)
    recorded = reference["development"] if reference is not None else None
    if recorded is not None and (any(ref_check[field] != recorded[field] for field in ("targets", "observations"))
            or len(axis) != reference["input_features"]
            or (recorded["rho"] is not None and not np.isclose(ref_check["rho"], recorded["rho"], atol=1e-12, rtol=0))):
        raise ValueError(f"Exact Ridge reference support or score changed in {panel.name}")
    return truth, predictions, {
        "task": panel.task, "fit_donors": len(set(panel.fit_donors)), "development_donors": len(set(panel.dev_donors)),
        "production_Ridge_paired_max_abs_difference": 0., "KKT_formula_float64_max_abs_difference": parity,
        "retained_gene_sha256": hashlib.sha256(axis.astype("<i8").tobytes()).hexdigest(),
        "assay_sha256": panel.assay_sha256, "chosen": selected, "chosen_fitting_cv": all_scores,
        "fitting_portfolio_winner": winner, "residual_selected_oof": residual_audit,
        "cv_grid": {family: {str(k): vals for k, vals in grid.items()} for family, grid in cv.items()},
    }


def macro(panels):
    result = {task: [value for panel_task, value in panels if panel_task == task and value is not None]
              for task in ("abundance", "lipid")}
    a, b = (float(np.mean(result[task])) if result[task] else None for task in ("abundance", "lipid"))
    return {"metabolite": a, "lipid": b, "metabolism": .7 * a + .3 * b if a is not None and b is not None else None}


def normalize_ranks(values, observed):
    rank = rankdata(np.where(observed, values, np.nan), axis=-2, nan_policy="omit")
    count = observed.sum(-2, keepdims=True)
    center = np.divide(np.nansum(rank, axis=-2, keepdims=True), count, out=np.zeros(count.shape), where=count > 0)
    rank = np.where(observed, rank - center, 0.)
    return rank / np.maximum(np.sqrt((rank ** 2).sum(-2, keepdims=True)), 1e-30)


def paired_bootstrap(blocks, nboot, seed):
    rng = np.random.default_rng(seed)
    membership = {}
    for idx, (panel, truth, _) in enumerate(blocks):
        for donor in set(panel.dev_donors):
            membership.setdefault(donor, []).append(idx)
    strata = {}
    for donor, pattern in sorted(membership.items()):
        strata.setdefault(tuple(pattern), []).append(donor)
    donor_draws = {}
    for pattern, group in strata.items():
        selected = rng.choice(group, size=(nboot, len(group)), replace=True)
        for i in pattern:
            donor_draws.setdefault(i, []).append(selected)
    by_method = {}
    for i, (panel, truth, forecasts) in enumerate(blocks):
        keep = np.isfinite(truth).sum(0) >= MIN_FIT
        if not keep.any():
            continue
        donors = panel.dev_donors
        # Current panels have one profile per donor. Bootstrap shared donor IDs
        # jointly across all assays, including the six shared melanoma panels.
        if len(set(donors)) != len(donors):
            raise ValueError("Evaluation donor bootstrap needs one profile per panel and donor")
        order = np.argsort(donors)
        ix = order[np.searchsorted(donors[order], np.concatenate(donor_draws[i], axis=1))]
        methods = {method: [] for method in forecasts if method != "Ridge"}
        for first in range(0, nboot, 40):
            rows = ix[first:first + 40]
            y = truth[rows][:, :, keep]
            observed = np.isfinite(y)
            obs_rank = normalize_ranks(y, observed)
            ridge = forecasts["Ridge"][0][rows][:, :, keep]
            ref = normalize_ranks(ridge, observed)
            for method, batch in methods.items():
                delta = []
                for estimate in forecasts[method]:
                    pred = estimate[rows][:, :, keep]
                    delta.append((obs_rank * (normalize_ranks(pred, observed) - ref)).sum(1).mean(1))
                batch.extend(np.mean(delta, axis=0))
        for method, batch in methods.items():
            by_method.setdefault(method, {}).setdefault(panel.task, []).append(batch)
    result = {}
    for method, tasks in by_method.items():
        abundance = np.mean(tasks["abundance"], axis=0)
        lipid = np.mean(tasks["lipid"], axis=0)
        result[method] = {"replicates": nboot, "scope": "Fixed, commonly supported targets; shared donor resampling blocks"}
        for endpoint, values in (("metabolite", abundance), ("lipid", lipid), ("metabolism", .7 * abundance + .3 * lipid)):
            result[method][f"{endpoint}_delta_ci95"] = np.quantile(values, (.025, .975)).tolist()
    return result


def program_monitor(panel):
    fit, monitor, _ = donor_partition(panel.fit_donors, np.ones(len(panel.fit_donors), bool), "full")
    return replace(panel, x_fit=panel.x_fit[fit], x_dev=panel.x_fit[monitor],
                   y_fit=panel.y_fit[fit], y_dev=panel.y_fit[monitor],
                   fit_donors=panel.fit_donors[fit], dev_donors=panel.fit_donors[monitor],
                   fit_rows=panel.fit_rows[fit], dev_rows=panel.fit_rows[monitor])


def run(release, scope, strata, reference, packet, cache, out, threads, bootstrap, cache_scope=None,
        adr_controls=False, split="historical", adaptive_target_ridge=False):
    os.umask(0o077)
    out.mkdir(parents=True, exist_ok=True)
    predictions_path = out / "predictions"
    predictions_path.mkdir(exist_ok=True)
    contract = json.loads(scope.read_text())
    upstream = json.loads(reference.read_text())
    if any(upstream.get(k) != file_digest(path) for k, path in (("scope_sha256", scope), ("strata_sha256", strata))):
        raise ValueError("Ridge reference differs from the frozen scope or target identity")
    items = list(load_panels(release, contract, json.loads(strata.read_text()),
                            contract["evaluation_seed"], contract["evaluation_targets"]))
    hidden, rows, receipt = checked_cache(packet, cache, scope, cache_scope or scope, items)
    torch.set_num_threads(threads)
    start = time.monotonic()
    blocks, panels, scores = [], {}, []
    with threadpool_limits(threads):
        for panel, _ in items:
            if split == "monitor":
                panel = program_monitor(panel)
            analysis = adaptive_panel if adaptive_target_ridge else d1_panel if adr_controls else panel_experiment
            truth, values, summary = analysis(panel, hidden[np.searchsorted(rows, panel.fit_rows)],
                                              hidden[np.searchsorted(rows, panel.dev_rows)],
                                              upstream["panels"][panel.name] if split == "historical" else None)
            blocks.append((panel, truth, values))
            methods = list(values)
            prediction_file = predictions_path / f"{panel.name}.npz"
            np.savez_compressed(prediction_file, targets=panel.targets, donors=panel.dev_donors,
                                query_rows=panel.dev_rows, truth=truth, identity=panel.identity, **values)
            summary["prediction_sha256"] = file_digest(prediction_file)
            summary["development"] = {}
            for method, estimates in values.items():
                results, per_target = zip(*(score(truth, p, panel.identity) for p in estimates), strict=True)
                rho = [r["rho"] for r in results]
                row = results[0] | {"rho": float(np.mean(rho)) if rho[0] is not None else None, "seed_rho": rho}
                summary["development"][method] = row
                for key, identity, obs, target_scores in zip(panel.targets, panel.identity, np.isfinite(truth).sum(0),
                                                             np.asarray(per_target).T, strict=True):
                    scores.append({"panel": panel.name, "task": panel.task, "feature_index": int(key), "identity": identity,
                                   "observations": int(obs), "method": method,
                                   "rho": float(np.mean(target_scores)) if np.isfinite(target_scores).all() else ""})
            panels[panel.name] = summary
            json_write(out / "panels.json", panels)
            print(panel.name, {m: x["rho"] for m, x in summary["development"].items()}, flush=True)
        summary = {name: macro([(panel["task"], panel["development"][name]["rho"]) for panel in panels.values()])
                   for name in methods}
        intervals = paired_bootstrap(blocks, bootstrap, contract["evaluation_seed"]) if bootstrap else {}
    for method, metrics in summary.items():
        metrics["delta_vs_ridge"] = metrics["metabolism"] - summary["Ridge"]["metabolism"]
        metrics.update(intervals.get(method, {}))
    with (out / "development_target_scores.tsv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(scores[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(scores)
    report = {"role": ("Frozen historical development parity and fitted-only selection" if split == "historical" else
                       "Fit-internal ProgramHub/OmniPLE monitor and refitted comparators"),
              "split": split, "source_sha256": file_digest(Path(__file__)),
              "adr_d1_controls": adr_controls,
              "adaptive_target_ridge": adaptive_target_ridge,
              "macros": summary, "methods": methods, "panels": len(panels), "scored_panel_target_pairs": sum(
                  item["development"]["Ridge"]["targets"] for item in panels.values()),
              "frozen_cache": receipt, "reference_sha256": file_digest(reference), "scope_sha256": file_digest(scope),
              "bootstrap_replicates": bootstrap, "elapsed_seconds": time.monotonic() - start}
    json_write(out / "summary.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("release", "scope", "strata", "reference", "packet", "cache", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--cache-scope", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--adr-controls", action="store_true")
    group.add_argument("--adaptive-target-ridge", action="store_true")
    parser.add_argument("--split", choices=("historical", "monitor"), default="historical")
    run(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
