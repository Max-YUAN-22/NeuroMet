"""Fold-local RankNet encoders with analytic Ridge and adaptive deep-kernel readouts."""
from dataclasses import asdict, replace
from functools import partial

import numpy as np

from metacompass.metabolic_formal_residual import grouped_splits
from metacompass.nextgen_adaptive_metaridge import (
    PENALTIES, AdaptiveMetaRidge, choose, donor_weights, forecast, kernel_bank,
    mixed_kernel, option_grid, _system,
)
from metacompass.nextgen_data import (
    MIN_DONORS, available_mean, disjoint, inner_splits, support, target_rhos, validate_labels,
)
from metacompass.nextgen_fluxrank import FluxConfig, SEEDS, SEEDS_V2, flux_features, standardize_predictions, match_genes, train_checkpoints
from metacompass.v6_baselines import mask_groups

ENCODER = FluxConfig(top_k=2000, latent=16, hidden=64, steps=60, weight_decay=.10)
MIN_CALIBRATION = 4


def encoder_targets(y, donors):
    distinct = len(np.unique(donors))
    selected = support(y, donors, 20)
    if not selected.any():
        selected = support(y, donors, max(MIN_CALIBRATION, int(np.ceil(.8 * distinct))))
    return selected


def encode(fit, y, query, *, registry, device, seeds=SEEDS, config=ENCODER):
    disjoint(fit, query)
    y = validate_labels(fit, y)
    keep = encoder_targets(y, fit.donor)
    if not keep.any():
        raise ValueError("No high-support reference targets can train a RankNet encoder")
    a, b = replace(fit, targets=fit.targets[keep]), replace(query, targets=query.targets[keep])
    min_donors = min(MIN_DONORS, max(MIN_CALIBRATION, int(np.ceil(.8 * len(np.unique(a.donor))))))
    left, right = [], []
    for seed in seeds:
        path, _ = train_checkpoints(a, y[:, keep], b, config=config, arm="ranknet", registry=registry,
                                    parents=[None] * keep.sum(), seed=seed, device=device,
                                    checkpoints=(config.steps,), minimum=min_donors, return_latent=True)
        za, zb = path[config.steps]
        center = za.mean(0)
        scale = za.std(0).clip(1e-4)
        left.append((za - center) / scale)
        right.append((zb - center) / scale)
    return replace(fit, tokens=np.concatenate(left, axis=1)), replace(query, tokens=np.concatenate(right, axis=1))


def validation_folds(data, strategy, nested=False):
    if strategy == "study":
        native = list(inner_splits(data, "study")) if len(np.unique(data.study)) >= 2 else []
        usable = [(t, v) for t, v in native
                  if min(*(len(np.unique(data.donor[ix])) for ix in (t, v))) >= MIN_CALIBRATION]
        if len(usable) >= 2:
            return usable
    n = len(np.unique(data.donor))
    if n < 2 * MIN_CALIBRATION:
        return []
    count = 2 if nested or n < 3 * MIN_CALIBRATION else 3
    return list(grouped_splits(data.donor, "nextgen-deep-inner-v1", count=count))


def _grid_scores(bank, options, y, donor, validation, actual, minimum):
    active = support(y, donor, minimum)
    masks = [(rows, cols, donor_weights(donor[rows]), y[np.ix_(rows, cols)])
             for rows, cols in mask_groups(y, active, minimum)]
    scores = []
    for option in options:
        gram, cross = mixed_kernel(bank, option), mixed_kernel(bank, option, 1)
        predicted = np.full_like(actual, np.nan, dtype=float)
        for rows, cols, weights, labels in masks:
            _, _, intercept, dual = _system(gram[np.ix_(rows, rows)], option[2], weights, labels)
            predicted[:, cols] = cross[:, rows] @ dual + intercept
        scores.append(target_rhos(actual, predicted, validation.donor, validation.study, minimum=MIN_CALIBRATION))
    return np.asarray(scores)


def _encoded_bank(a, y, b, encoder, metabolic, views):
    disjoint(a, b)
    z_a, z_b = encoder(a, y, b)
    disjoint(z_a, z_b)
    if not np.array_equal(z_a.sample, a.sample) or not np.array_equal(z_b.sample, b.sample):
        raise ValueError("Encoding altered the fitting or held coordinate order")
    return kernel_bank(z_a, z_b, metabolic, views, "inductive")


def _nested_scores(data, y, strategy, encoder, metabolic, views, options):
    scores = []
    for train, val in validation_folds(data, strategy, nested=True):
        a, b = data.take(train), data.take(val)
        if not encoder_targets(y[train], a.donor).any():
            continue
        bank = _encoded_bank(a, y[train], b, encoder, metabolic, views)
        minimum = min(MIN_DONORS, len(np.unique(a.donor)))
        scores.append(_grid_scores(bank, options, y[train], a.donor, b, y[val], minimum))
    return available_mean(np.asarray(scores), axis=0) if scores else None


def fit_deepkernel(fit, y, query, *, strategy, registry, device, seeds=SEEDS, config=ENCODER, progress=None,
                   meta=None, encoder=None):
    """Score all target options on cross-fitted embeddings and tune gamma one level deeper."""
    disjoint(fit, query)
    y = validate_labels(fit, y)
    mapped = np.unique(list(match_genes(fit.genes, registry).values())).astype(int)
    metabolic = np.isin(np.arange(len(fit.genes)), mapped)
    adaptive = meta or AdaptiveMetaRidge(views=("rank", "rbf", "metabolic", "ranknet"))
    views = tuple(v for v in adaptive.views if v != "metabolic" or metabolic.any())
    options = option_grid(views, adaptive.penalties, adaptive.weights)
    ridge_options = [((), 0., alpha) for alpha in adaptive.penalties]
    encoder = encoder or partial(encode, registry=registry, device=device, seeds=seeds, config=config)
    gamma_scores = {g: [] for g in adaptive.gammas}
    ridge_scores, main_scores = [], []
    for i, (train, val) in enumerate(validation_folds(fit, strategy)):
        a, b, labels = fit.take(train), fit.take(val), y[train]
        if not encoder_targets(labels, a.donor).any():
            continue
        minimum = min(adaptive.minimum, len(np.unique(a.donor)))
        bank = _encoded_bank(a, labels, b, encoder, metabolic, views)
        main_scores.append(_grid_scores(bank, options, labels, a.donor, b, y[val], minimum))
        ridge_scores.append(_grid_scores({"raw": bank["ranknet"]}, ridge_options, labels,
                                         a.donor, b, y[val], minimum))
        nested = _nested_scores(a, labels, strategy, encoder, metabolic, views, options)
        if nested is not None and np.isfinite(nested).any():
            for gamma in adaptive.gammas:
                predictions = forecast(bank, options, choose(nested, gamma), labels, a.donor, minimum)
                score = available_mean(target_rhos(y[val], predictions, b.donor, b.study, MIN_CALIBRATION))
                gamma_scores[gamma].append(float(score) if np.isfinite(score) else None)
        if progress:
            progress(f"deep kernel validation fold {i + 1} complete")

    candidates = {g: np.mean(v) for g, v in gamma_scores.items() if v and None not in v}
    gamma = max(candidates, key=lambda g: (round(candidates[g], 12), -g)) if candidates else min(adaptive.gammas)
    if main_scores:
        score_matrix = available_mean(np.asarray(main_scores), axis=0)
        ridge_matrix = available_mean(np.asarray(ridge_scores), axis=(0, 2))
    else:
        score_matrix = np.full((len(options), y.shape[1]), np.nan)
        ridge_matrix = np.full(len(ridge_options), np.nan)
    if np.isfinite(ridge_matrix).any():
        ridge_index = int(np.nanargmax(ridge_matrix))
    else:
        ridge_index = int(np.argmin(np.abs(np.asarray(adaptive.penalties) - 4.)))
    picked = choose(score_matrix, gamma)

    bank = _encoded_bank(fit, y, query, encoder, metabolic, views)
    predictions = {
        "ranknet_ridge": forecast({"raw": bank["ranknet"]}, ridge_options, np.full(y.shape[1], ridge_index),
                                  y, fit.donor, adaptive.minimum),
        "deepkernel_metaridge": forecast(bank, options, picked, y, fit.donor, adaptive.minimum),
    }
    details = {
        "encoder": asdict(config), "encoder_seeds": list(seeds),
        "encoder_target_count": int(encoder_targets(y, fit.donor).sum()),
        "ridge_alpha": ridge_options[ridge_index][2], "gamma": gamma,
        "by_target": {str(t): {"views": list(options[x][0]), "weight": options[x][1], "alpha": options[x][2]}
                      for t, x in zip(fit.targets, picked, strict=True)},
        "scored_deep_folds": len(main_scores), "scored_gamma_folds": len(gamma_scores[gamma]),
    }
    cv = {"gamma": {str(k): v for k, v in gamma_scores.items()},
          "ridge": {str(a): float(x) if np.isfinite(x) else None
                    for a, x in zip(adaptive.penalties, ridge_matrix, strict=True)}}
    return predictions, {"selected_hyperparams": details, "inner_cv_scores": cv, "trainable_params": None}


def fit_flux_kernel(fit, y, query, *, strategy, registry, parents):
    indices = sorted(set(match_genes(fit.genes, registry).values()))
    model = AdaptiveMetaRidge(metabolic_genes=fit.genes[indices], views=("rank", "rbf", "metabolic", "flux"))
    values, receipt = model.fit_predict(fit, y, query, strategy=strategy,
                                        flux=partial(flux_features, registry=registry, parents=parents))
    return {"adaptive_flux": values["predictions"]}, receipt


def fit_deepkernel_v2(fit, y, query, *, strategy, registry, device, seeds=SEEDS_V2, standardize=False,
                      progress=None, configs=(ENCODER, replace(ENCODER, latent=128, hidden=128))):
    """Select the encoder width on reference-only nested validation results."""
    trials, details = [], []
    for config in configs:
        if progress:
            progress(f"DeepKernel v2 latent {config.latent}")
        values, info = fit_deepkernel(fit, y, query, strategy=strategy, registry=registry, device=device,
                                      seeds=seeds, config=config, progress=progress)
        selected = info["selected_hyperparams"]
        rho = info["inner_cv_scores"]["gamma"][str(selected["gamma"])]
        finite = [value for value in rho if value is not None]
        score = float(np.mean(finite)) if finite and len(finite) == len(rho) else None
        trials.append((score, config.latent, values))
        details.append({"config": asdict(config), "score": score, "inner_cv": info["inner_cv_scores"],
                        "selected": selected})
    i = max(range(len(trials)), key=lambda j: (trials[j][0] is not None,
                  -np.inf if trials[j][0] is None else trials[j][0], -trials[j][1]))
    raw = trials[i][2]["deepkernel_metaridge"]
    predictions = {"deepkernel_metaridge_v2": raw}
    if standardize:
        predictions = {"deepkernel_metaridge_v2": standardize_predictions(raw, query.study, "z"),
                       "deepkernel_metaridge_v2_raw": raw}
    info = {"selected_hyperparams": details[i]["selected"] | {"prediction_scale": "fold-z" if standardize else "raw"},
            "inner_cv_scores": [{k: v for k, v in detail.items() if k != "selected"} for detail in details],
            "trainable_params": None}
    return predictions, info
