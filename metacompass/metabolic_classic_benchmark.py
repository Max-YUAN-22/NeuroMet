"""Fit traditional and author-inspired RNA-only abundance predictors on v1.2."""
import argparse
from importlib.metadata import version
import os
from pathlib import Path
import time

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNet
from threadpoolctl import threadpool_limits

from data_pipeline.download import file_digest
from metacompass.metabolic_formal_residual import grouped_splits, scale, transform
from metacompass.metabolic_published_protocol import assessment, protocol, read_mapping, save_predictions
from metacompass.v6_baselines import features
from metacompass.v71_data import json_write
from metacompass.v71_train import correlation

GRID = {
    "lasso": (.05, .15, .40), "elastic_net": (.05, .15, .40),
    "random_forest": (3, 8), "xgboost": (2, 4),
    "metab8d_rna_rf_adapted": (10,),
    "metasage_rna_xgb_adapted": (6,),
}
N_GENES = 96


def screen(x, q, width):
    a, b, keep = features(x, q, "log")
    spread = np.nanvar(x[:, keep], axis=0)
    order = np.argsort(-spread, kind="stable")[:width]
    return a, b, keep, order


def model(name, parameter):
    if name in ("lasso", "elastic_net"):
        return ElasticNet(alpha=parameter, l1_ratio=1. if name == "lasso" else .5,
                          max_iter=10000, tol=1e-3, random_state=3019)
    if name in ("random_forest", "metab8d_rna_rf_adapted"):
        published = name == "metab8d_rna_rf_adapted"
        return RandomForestRegressor(n_estimators=100 if published else 64, max_depth=parameter,
                                     max_features=1. if published else .5, n_jobs=1,
                                     random_state=0 if published else 3019)
    from xgboost import XGBRegressor
    return XGBRegressor(n_estimators=100, max_depth=parameter, n_jobs=1, random_state=3019)


def fit_methods(x, q, y, donor, choices, mapped, width):
    a, b, keep, order = screen(x, q, width)
    result = {key: np.full((len(q), y.shape[1]), np.nan, np.float32) for key in choices}
    for target in range(y.shape[1]):
        observed = np.isfinite(y[:, target])
        donors, groups, copies = np.unique(donor[observed], return_inverse=True, return_counts=True)
        if len(donors) < 8:
            continue
        weights = 1. / copies[groups]
        for name, value in choices:
            cols = order
            if name == "metasage_rna_xgb_adapted":
                cols = np.flatnonzero(np.isin(keep, mapped[target]))
                if len(cols) < 2:
                    continue
            estimator = model(name, value)
            estimator.fit(a[np.ix_(observed, cols)], y[observed, target], sample_weight=weights)
            result[name, value][:, target] = estimator.predict(b[:, cols])
    return result


def panel_fit(panel, folds, mapped, methods, width):
    names = {name: GRID[name] for name in methods}
    x, y, d = panel.x_fit, panel.y_fit, panel.fit_donors
    result = {k: np.full(y.shape, np.nan, np.float32) for k in names}
    details = []
    for i, fold in enumerate(folds):
        val = fold[panel.fit_rows]
        fit = ~val
        if set(d[fit]) & set(d[val]):
            raise ValueError("Outer donor overlap")
        candidates = {(k, s): [] for k, options in names.items() if len(options) > 1 for s in options}
        if candidates:
            for inner, ev in grouped_splits(d[fit], "published-classical/3019"):
                core = y[fit][inner]
                norm = scale(core, panel.inherited_transform)
                predictions = fit_methods(x[fit][inner], x[fit][ev],
                                          transform(core, norm, panel.inherited_transform),
                                          d[fit][inner], candidates, mapped, width)
                for k, value in predictions.items():
                    truth = transform(y[fit][ev], norm, panel.inherited_transform)
                    rho = correlation(truth, value, minimum=4)["rho"]
                    if rho is not None:
                        candidates[k].append(rho)
        chosen = {}
        for name, options in names.items():
            ranked = [(np.mean(candidates[name, p]), -i, p) for i, p in enumerate(options)
                      if (name, p) in candidates and len(candidates[name, p]) == 3]
            chosen[name] = max(ranked)[2] if ranked else options[0]
        norm = scale(y[fit], panel.inherited_transform)
        for (method, _), prediction in fit_methods(x[fit], x[val], transform(y[fit], norm, panel.inherited_transform),
                                                   d[fit], chosen.items(), mapped, width).items():
            result[method][val] = prediction * norm[1] + norm[0]
        details.append({"fold": i, "chosen": chosen})
    return result, details


def run(release, scope, mapping, ridge, out, methods, screen_genes):
    os.umask(0o077)
    out.mkdir(parents=True, exist_ok=True)
    manifest = read_mapping(mapping, scope)
    contract, panels, folds = protocol(release, scope)
    records, all_predictions = {}, {}
    for p in panels:
        start = time.monotonic()
        local = [r["direct"] for r in manifest["panels"][p.name]]
        predictions, chosen = panel_fit(p, folds, local, methods, screen_genes)
        with np.load(ridge / f"{p.name}.npz", allow_pickle=False) as ref:
            if not np.array_equal(ref["rows"], p.fit_rows) or not np.array_equal(ref["targets"], p.targets):
                raise ValueError("Ridge is on a different frozen axis")
            predictions["ridge"] = ref["ridge"]
        records[p.name] = {"folds": chosen, "seconds": time.monotonic()-start}
        save_predictions(out, p, predictions, folds)
        all_predictions[p.name] = predictions
        print(p.name, records[p.name]["seconds"], flush=True)
    report = assessment(contract, panels, all_predictions, manifest["panels"])
    report.update({"preselected_variance_genes": screen_genes, "fold_receipts": records,
                   "source_sha256": file_digest(Path(__file__)), "mapping_sha256": file_digest(mapping),
                   "sklearn": version("scikit-learn"), "xgboost": version("xgboost") if any("xgb" in x for x in methods) else None})
    json_write(out/"results.json", report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("release", "scope", "mapping", "ridge", "out"):
        p.add_argument(f"--{arg}", type=Path, required=True)
    p.add_argument("--methods", nargs="+", choices=tuple(GRID), default=list(GRID))
    p.add_argument("--screen-genes", type=int, default=N_GENES)
    args = p.parse_args()
    if args.screen_genes < 1:
        p.error("--screen-genes must be positive")
    with threadpool_limits(2):
        run(**vars(args))


if __name__ == "__main__":
    main()
