"""Cross-fitted Ridge residual and additive raw RNA skip diagnostics on Track A."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits
import torch
from torch import nn

from data_pipeline.download import file_digest
from metacompass.metabolic_formal_baselines import RIDGE, SEEDS, load_panels, mlp_paths, score
from metacompass.v6_baselines import features, kernel_predict, kernels
from metacompass.v71_data import json_write
from metacompass.v71_train import correlation, scale_fit
from metacompass.v8_train import selection_scores


GAINS = (0., .25, .50, 1.)
SKIP_PENALTIES = (.05, 1., 8.)
VIEWS = ("log", "rank")
MIN_FIT = 8
SKIP_EPOCHS = 200


def read_json(path):
    return json.loads(path.read_text())


def grouped_splits(donors, label, count=3):
    order = sorted(set(donors), key=lambda v: hashlib.sha256(f"{label}/{v}".encode()).digest())
    group = {k: i % count for i, k in enumerate(order)}
    assigned = np.array([group[d] for d in donors])
    for i in range(count):
        query = assigned == i
        fit = ~query
        if not query.any() or not fit.any() or set(donors[fit]) & set(donors[query]):
            raise ValueError("Donor grouping failed")
        yield fit, query


def scale(y, inherited):
    if inherited:
        return scale_fit(y)
    center, spread = np.zeros(y.shape[1]), np.ones(y.shape[1])
    for k in np.flatnonzero(np.isfinite(y).sum(0) >= MIN_FIT):
        center[k] = np.nanmean(y[:, k])
        spread[k] = max(np.nanstd(y[:, k]), .0001)
    return center, spread


def transform(y, anchor, inherited):
    center, spread = anchor
    y = (y - center) / spread
    return (np.clip(y, -8., 8.) if inherited else y).astype(np.float32)


def linear_paths(x, x_query, y, donor, view, penalties):
    train, query, _ = features(x, x_query, view)
    gram, cross = kernels(train, query, "linear")
    return kernel_predict(gram, cross, y, np.repeat("same assay", len(y)), donor,
                          np.isfinite(y).sum(0) >= MIN_FIT, penalties, minimum=MIN_FIT)


def fit_anchor(x, q, y, donor, setting, inherited):
    anchor = scale(y, inherited)
    view, penalty = setting
    train = transform(y, anchor, inherited)
    return linear_paths(x, q, train, donor, view, (penalty,))[penalty], anchor


def choose_ridge(x, y, donors, inherited):
    """Select only inside the current training set, with a fixed small-fold fallback."""
    summaries = {(view, penalty): [] for view in VIEWS for penalty in RIDGE}
    for keep, assess in grouped_splits(donors, "formal-a-tune/3019"):
        y_scale = scale(y[keep], inherited)
        a = transform(y[keep], y_scale, inherited)
        b = transform(y[assess], y_scale, inherited)
        for view in VIEWS:
            for penalty, values in linear_paths(x[keep], x[assess], a, donors[keep], view, RIDGE).items():
                summaries[view, penalty].append(correlation(b, values, minimum=4)["rho"])
    eligible = [(np.mean(scores), ("Ridge", view, penalty)) for (view, penalty), scores in summaries.items()
                if all(v is not None for v in scores)]
    if not eligible:
        return ("log", 1.), True
    return max(eligible)[1][1:], False


def oof_ridge(x, y, donors, inherited):
    prediction = np.full(y.shape, np.nan, np.float32)
    details = []
    for fit, held in grouped_splits(donors, "formal-a-residual-oof/3019"):
        config, fallback = choose_ridge(x[fit], y[fit], donors[fit], inherited)
        sub, (center, spread) = fit_anchor(x[fit], x[held], y[fit], donors[fit], config, inherited)
        prediction[held] = sub * spread + center
        details.append({"fit_donors": len(set(donors[fit])), "predicted_donors": len(set(donors[held])),
                        "ridge": config, "fixed_small_fold_fallback": fallback})
    return prediction, details


def residual_candidates(x, q, y, donors, inherited, setting, seeds):
    yhat, common_scale = fit_anchor(x, q, y, donors, setting, inherited)
    held_prediction, details = oof_ridge(x, y, donors, inherited)
    # Express raw OOF residuals in the final assay target scale. A missing
    # cross-fit anchor cannot generate a training label for the residual head.
    residual = transform(y, common_scale, inherited) - transform(held_prediction, common_scale, inherited)
    correction = np.zeros_like(yhat)
    if np.any(np.isfinite(residual).sum(0) >= MIN_FIT):
        a, b, _ = features(x, q, setting[0])
        estimates = mlp_paths(a, b, residual, donors, ((32, .05),), seeds)[32, .05]
        guesses = [np.nan_to_num(v, nan=0.) for v in estimates]
    else:
        guesses = [correction.copy() for _ in seeds]
    return yhat, guesses, common_scale, {
        "observed_oof_residual_cells": int(np.isfinite(residual).sum()),
        "targets_with_eight_oof_residuals": int((np.isfinite(residual).sum(0) >= MIN_FIT).sum()),
        "folds": details,
    }


def whitened_pcs(a, b):
    pca = PCA(n_components=min(32, len(a) - 1, a.shape[1]), whiten=True, svd_solver="randomized", random_state=3019)
    return pca.fit_transform(a).astype(np.float32), pca.transform(b).astype(np.float32)


def full_linear_span(a, b):
    gram, cross = kernels(a, b, "linear")
    eig, basis = np.linalg.eigh(gram)
    keep = eig > max(eig[-1] * 1e-7, 1e-9)
    root = np.sqrt(eig[keep])
    u = (basis[:, keep] * root).astype(np.float32)
    v = (cross @ (basis[:, keep] / root)).astype(np.float32)
    # Match the normalized full-RNA linear kernel on its retained spectral span.
    if np.max(np.abs(u @ u.T - gram)) > 2e-5:
        raise ValueError("Full RNA linear skip basis is inconsistent")
    return u, v


def skip_candidates(x, q, y, donors, inherited, choices, seeds):
    y = transform(y, scale(y, inherited), inherited)
    finite = np.isfinite(y)
    mask = finite.sum(0) >= MIN_FIT
    if not mask.any():
        return {(view, penalty): [np.full((len(q), y.shape[1]), np.nan, np.float32) for _ in seeds]
                for view, penalty in choices}
    y_filled = torch.from_numpy(np.where(finite[:, mask], y[:, mask], 0.).astype(np.float32))
    _, inverse, counts = np.unique(donors, return_inverse=True, return_counts=True)
    weights = torch.from_numpy((finite[:, mask] / counts[inverse, None]).astype(np.float32))
    denom = weights.sum(0).clamp_min(1)
    result = {}
    for view in sorted({choice[0] for choice in choices}):
        a, b, _ = features(x, q, view)
        u, v = map(torch.from_numpy, full_linear_span(a, b))
        pa, pb = map(torch.from_numpy, whitened_pcs(a, b))
        for penalty in [p for tag, p in choices if tag == view]:
            values = []
            for seed in seeds:
                torch.manual_seed(seed)
                skip = nn.Linear(u.shape[1], int(mask.sum()), bias=False)
                nn.init.zeros_(skip.weight)
                direct = nn.Sequential(nn.Linear(pa.shape[1], 32), nn.GELU(), nn.Dropout(.10),
                                       nn.Linear(32, int(mask.sum())))
                nn.init.zeros_(direct[-1].bias)
                nn.init.zeros_(direct[-1].weight)
                optimizer = torch.optim.AdamW([
                    {"params": skip.parameters(), "weight_decay": 0.},
                    {"params": direct.parameters(), "weight_decay": .05},
                ], lr=.005)
                for _ in range(SKIP_EPOCHS):
                    optimizer.zero_grad()
                    error = skip(u) + direct(pa) - y_filled
                    objective = (((error.square() * weights).sum(0) + penalty * skip.weight.square().sum(1)) / denom).mean()
                    objective.backward()
                    optimizer.step()
                direct.eval()
                out = np.full((len(q), y.shape[1]), np.nan, np.float32)
                with torch.inference_mode():
                    out[:, mask] = (skip(v) + direct(pb)).numpy()
                values.append(out)
            result[view, penalty] = values
    return result


def choose(scores, favor):
    valid = [(float(np.mean(values)), favor(config), config) for config, values in scores.items()
             if all(value is not None for value in values)]
    if not valid:
        raise ValueError("No scoreable fit-only development fold")
    return max(valid)[-1]


def tune(panel):
    gain_scores = {g: [] for g in GAINS}
    skip_grid = [(view, p) for view in VIEWS for p in SKIP_PENALTIES]
    skip_scores = {config: [] for config in skip_grid}
    for fit, dev in grouped_splits(panel.fit_donors, "formal-a-tune/3019"):
        x, q, y = panel.x_fit[fit], panel.x_fit[dev], panel.y_fit[fit]
        donors = panel.fit_donors[fit]
        scale_y = scale(y, panel.inherited_transform)
        truth = transform(panel.y_fit[dev], scale_y, panel.inherited_transform)
        anchor, _ = choose_ridge(x, y, donors, panel.inherited_transform)
        linear, residual, _, _ = residual_candidates(x, q, y, donors, panel.inherited_transform, anchor, (3019,))
        for gain in GAINS:
            gain_scores[gain].append(correlation(truth, linear + gain * residual[0], minimum=4)["rho"])
        for key, pred in skip_candidates(x, q, y, donors, panel.inherited_transform, skip_grid, (3019,)).items():
            skip_scores[key].append(correlation(truth, pred[0], minimum=4)["rho"])
    return (choose(gain_scores, lambda g: -g), choose(skip_scores, lambda key: key[1]),
            {str(k): v for k, v in gain_scores.items()}, {str(k): v for k, v in skip_scores.items()})


def record_scores(y, preds, identity):
    scores = [score(y, values, identity)[0] for values in preds]
    support = {(entry["targets"], entry["observations"]) for entry in scores}
    if len(support) != 1:
        raise ValueError("Seeds scored different assay support sets")
    aggregate = dict(scores[0])
    if aggregate["rho"] is not None:
        for field in ("rho", "rmse"):
            aggregate[field] = float(np.mean([r[field] for r in scores]))
        aggregate["identity_strata"] = {
            label: entry | {field: float(np.mean([s["identity_strata"][label][field] for s in scores]))
                            for field in ("rho", "rmse")}
            for label, entry in aggregate["identity_strata"].items()
        }
    return aggregate | {"seed_rho": [r["rho"] for r in scores]}


def check_reference(panel_name, reference, observed):
    for field in ("targets", "observations"):
        if observed[field] != reference["development"][field]:
            raise ValueError(f"Formal comparator {field} differs for {panel_name}")
    for actual, expected in zip(observed["seed_rho"], reference["repeat_rho"], strict=True):
        if actual != expected and (actual is None or expected is None or not np.isclose(actual, expected)):
            raise ValueError(f"A replayed formal comparator differs for {panel_name}")


def aggregate(panels):
    result = {}
    method_names = next(iter(panels.values()))["methods"]
    for method in method_names:
        endpoint = {}
        for task in ("abundance", "lipid"):
            values = [item["methods"][method]["rho"] for item in panels.values()
                      if item["task"] == task and item["methods"][method]["rho"] is not None]
            endpoint[task] = float(np.mean(values))
        result[method] = selection_scores(endpoint)
    return result


def run(release, scope, target_strata, baseline, out, threads=4):
    begin = time.monotonic()
    out.mkdir(parents=True, exist_ok=True)
    contract, strata, formal = map(read_json, (scope, target_strata, baseline))
    if file_digest(scope) != formal["scope_sha256"] or file_digest(target_strata) != formal["strata_sha256"]:
        raise ValueError("Formal Baseline differs from requested scope or target ordering")
    if (contract["gene_limit"] is not None or formal["split"] != "inner"
            or tuple(formal["mlp_seeds"]) != SEEDS):
        raise ValueError("Formal Baseline differs in requested input axis, partition, or MLP seeds")
    expected_fingerprint = tuple(formal[f"{part}_sha256"] for part in ("manifest", "split", "bulk"))
    panels = {}
    torch.set_num_threads(threads)
    with threadpool_limits(threads):
        for panel, fingerprint in load_panels(release, contract, strata, contract["evaluation_seed"],
                                              contract["evaluation_targets"]):
            reference = formal["panels"][panel.name]
            run_probe = hashlib.sha256(panel.targets.astype("<i8").tobytes()).hexdigest()
            if (fingerprint != expected_fingerprint or reference["assay_sha256"] != panel.assay_sha256
                    or reference["probe_sha256"] != run_probe):
                raise ValueError("Formal baseline release, assay or target selection drift")
            exact = reference["models"]
            cfg = (exact["Ridge"]["view"], exact["Ridge"]["hyperparameters"])
            choice = tune(panel)
            gain, skip = choice[:2]
            linear, residual, common, oof = residual_candidates(
                panel.x_fit, panel.x_dev, panel.y_fit, panel.fit_donors, panel.inherited_transform, cfg, SEEDS
            )
            truth = transform(panel.y_dev, common, panel.inherited_transform)
            ridge = record_scores(truth, [linear], panel.identity)
            check_reference(panel.name, exact["Ridge"], ridge)
            mlp_cfg = exact["MLP"]
            a, b, _ = features(panel.x_fit, panel.x_dev, mlp_cfg["view"])
            nn_settings = tuple(mlp_cfg["hyperparameters"])
            raw_mlp = mlp_paths(a, b, transform(panel.y_fit, common, panel.inherited_transform),
                                panel.fit_donors, (nn_settings,), SEEDS)[nn_settings]
            reloaded_mlp = record_scores(truth, raw_mlp, panel.identity)
            check_reference(panel.name, mlp_cfg, reloaded_mlp)
            out_skip = skip_candidates(panel.x_fit, panel.x_dev, panel.y_fit, panel.fit_donors,
                                       panel.inherited_transform, (skip,), SEEDS)[skip]
            methods = {
                "Ridge": ridge, "Raw MLP": reloaded_mlp,
                "Ridge + Neural Residual": record_scores(truth, [linear + gain * p for p in residual], panel.identity),
                "RNA Skip + Direct": record_scores(truth, out_skip, panel.identity),
            }
            if len({(v["targets"], v["observations"]) for v in methods.values()}) != 1:
                raise ValueError(f"Incompatible development masks for {panel.name}")
            panels[panel.name] = {"task": panel.task, "probe_sha256": run_probe, "assay_sha256": panel.assay_sha256,
                                  "fit_donors": len(set(panel.fit_donors)), "development_donors": len(set(panel.dev_donors)),
                                  "anchor": cfg, "gain": gain, "skip": skip, "nested_gain_rho": choice[2],
                                  "nested_skip_rho": choice[3], "cross_fit": oof, "methods": methods}
            json_write(out / "panels.json", panels)
            print(panel.name, {k: v["rho"] for k, v in methods.items()}, flush=True)
    aggregate_result = aggregate(panels)
    report = {
        "role": "Track A diagnostic on frozen inner development",
        "method": {
            "Ridge + Neural Residual": "Three-fold donor cross-fit of Ridge, with Ridge settings selected inside each contributing fold. Fit a PCA/MLP to masked residuals in common assay units and select the additive gain with a further grouped fitting-only validation.",
            "RNA Skip + Direct": "Jointly fit a norm-penalized full-RNA linear route in the exact retained kernel span and a 32-hidden-unit direct RNA MLP on fit-only whitened PCs. Predict the sum and select penalty plus rank/log transform inside fitting only.",
        },
        "formal_baseline_sha256": file_digest(baseline), "manifest_sha256": fingerprint[0],
        "split_sha256": fingerprint[1], "bulk_sha256": fingerprint[2], "scope_sha256": file_digest(scope),
        "strata_sha256": file_digest(target_strata), "eval_seed": contract["evaluation_seed"], "mlp_seeds": SEEDS,
        "nested_tuning": "Three nested fold layers for the residual pipeline. Small insufficient-support inner Ridge folds use the fixed log/1 fallback. Zero gain is a valid control. Fit-only score uses four finite observations; formal development uses eight.",
        "same_formal_baselines": True, "score": aggregate_result, "panels": panels,
        "wall_seconds": time.monotonic() - begin,
    }
    json_write(out / "residual_summary.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("release", "scope", "target-strata", "baseline", "out"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    run(**vars(parser.parse_args()))
