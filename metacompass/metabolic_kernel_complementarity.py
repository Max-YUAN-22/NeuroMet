"""Measure incremental signal from a frozen view against matched RNA kernels."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from data_pipeline.download import file_digest
from metacompass.metabolic_formal_residual import grouped_splits, scale, transform
from metacompass.metabolic_frozen_cv import (
    COEFFICIENTS, PENALTIES, bulkformer_replay_inputs, choose, mix, objective, solve,
)
from metacompass.metabolic_program_compare import (
    MINIMUM, checked_prediction, donor_draws, grade_panel, interval, macro, plain, study_groups,
)
from metacompass.metabolic_v12_input_audit import audit as audit_v12, check_panel, evidence as v12_evidence
from metacompass.v6_baselines import features, kernels
from metacompass.v71_train import correlation


SEED = 3019
INNER_LABEL = "round2-kernel-selection"
MIXTURES = ("frozen", "rank", "rbf", "projection")
CONTRASTS = {
    "frozen_vs_raw": ("raw_frozen", "raw"),
    "frozen_vs_best_rna_control": ("raw_frozen", "raw_best_rna"),
    "frozen_vs_frozen_alone": ("raw_frozen", "frozen"),
    **{f"frozen_vs_{name}": ("raw_frozen", f"raw_{name}") for name in MIXTURES[1:]},
}
RNA_CONTRASTS = {name + "_vs_raw": ("raw_" + name, "raw")
                 for name in ("best_rna", "rank", "rbf", "projection")}


def kernel_bank(x, q, auxiliary, auxiliary_query, projection):
    bank = {}
    inputs = [("raw", x, q, "log"), ("rank", x, q, "rank")]
    if auxiliary is not None:
        inputs.append(("frozen", auxiliary, auxiliary_query, "log"))
    for name, fit, query, view in inputs:
        train, test, columns = features(fit, query, view)
        zeros = np.zeros((len(fit), len(fit))), np.zeros((len(query), len(fit)))
        bank[name] = kernels(train, test, "linear") if len(columns) else zeros
        if name == "raw":
            bank["rbf"] = kernels(train, test, "rbf") if len(columns) else zeros
            fit_projection, query_projection, kept = features(
                train @ projection[columns], test @ projection[columns], "log")
            bank["projection"] = kernels(fit_projection, query_projection, "linear") if len(kept) else zeros
    return bank


def centered_kernel(gram):
    return gram - gram.mean(0) - gram.mean(1, keepdims=True) + gram.mean()


def match_trace(raw, auxiliary):
    raw_trace, auxiliary_trace = (np.trace(gram) - len(gram) * gram.mean() for gram, _ in (raw, auxiliary))
    if min(raw_trace, auxiliary_trace) <= 1e-10:
        return None
    return tuple(block * (raw_trace / auxiliary_trace) for block in auxiliary)


def matched_mixture(raw, auxiliary, weight):
    """Keep the centered fitting trace and Ridge penalty equal to the raw anchor."""
    if weight == 0:
        return raw
    matched = match_trace(raw, auxiliary)
    return raw if matched is None else tuple(block / (1. + weight) for block in mix(raw, matched, weight))


def kernel_inputs(x, q, auxiliary, auxiliary_query, projection, donors):
    inner = []
    for train, val in grouped_splits(donors, INNER_LABEL):
        a, b = (auxiliary[train], auxiliary[val]) if auxiliary is not None else (None, None)
        inner.append((train, val, kernel_bank(x[train], x[val], a, b, projection)))
    return kernel_bank(x, q, auxiliary, auxiliary_query, projection), inner


def fit_kernels(final_views, inner_views, y, donors, inherited):
    """Select and fit readouts on the exact fold-specific kernels and fitting labels."""
    episodes, penalties = [], {}
    for train, val, views in inner_views:
        anchor = scale(y[train], inherited)
        truth, validation = (transform(y[mask], anchor, inherited) for mask in (train, val))
        episodes.append((views, truth, validation, donors[train]))
        for penalty, forecast in solve(*views["raw"], truth, donors[train], PENALTIES).items():
            rho = correlation(validation, forecast, minimum=4)["rho"]
            if rho is not None:
                penalties.setdefault((penalty, 0.), []).append(rho)
    alpha, _ = choose(penalties, (1., 0.))

    weights, inner_losses = {}, {}
    active = MIXTURES if "frozen" in final_views else MIXTURES[1:]
    for name in active:
        scores = {}
        for weight in COEFFICIENTS:
            losses = []
            for views, truth, validation, members in episodes:
                gram = matched_mixture(views["raw"], views[name], weight)
                forecast = solve(*gram, truth, members, (alpha,))[alpha]
                loss = objective(forecast, validation)
                if loss is not None:
                    losses.append(loss)
            scores[weight] = float(np.mean(losses) + .02 * weight**2) if len(losses) == len(episodes) else None
        eligible = [(loss, weight) for weight, loss in scores.items() if loss is not None]
        weights[name] = min(eligible)[1] if eligible else 0.
        inner_losses[name] = scores

    controls = [(inner_losses[name][weights[name]], name) for name in MIXTURES[1:]
                if inner_losses[name][weights[name]] is not None]
    best_rna = min(controls)[1] if controls else None
    views = final_views
    anchor = scale(y, inherited)
    train = transform(y, anchor, inherited)
    methods = {"raw": views["raw"]}
    if "frozen" in views:
        methods["frozen"] = match_trace(views["raw"], views["frozen"]) or views["frozen"]
    methods.update({f"raw_{name}": matched_mixture(views["raw"], views[name], weight)
                    for name, weight in weights.items()})
    forecasts = {name: solve(*bank, train, donors, (alpha,))[alpha] * anchor[1] + anchor[0]
                 for name, bank in methods.items()}
    forecasts["raw_best_rna"] = forecasts[f"raw_{best_rna}"] if best_rna else forecasts["raw"]
    centered_raw = centered_kernel(views["raw"][0])
    alignment = {}
    for name in active:
        extra = centered_kernel(views[name][0])
        denominator = np.linalg.norm(centered_raw) * np.linalg.norm(extra)
        alignment[name] = float(np.vdot(centered_raw, extra) / denominator) if denominator > 1e-10 else None
    return forecasts, {"penalty": alpha, "weights": weights, "best_rna_control": best_rna, "inner_losses": inner_losses,
                       "centered_alignment": alignment}


def fit_outer(x, q, auxiliary, auxiliary_query, projection, y, donors, inherited):
    """Select settings on inner fitting folds, then predict outer RNA without its labels."""
    return fit_kernels(*kernel_inputs(x, q, auxiliary, auxiliary_query, projection, donors), y, donors, inherited)


def check_outer(donors, folds):
    if (folds.shape != donors.shape or set(folds) != {0, 1, 2}
            or len(set(zip(donors, folds, strict=True))) != len(set(donors))):
        raise ValueError("Each donor must belong to exactly one of the three outer folds")


def oof_kernel_inputs(x, auxiliary, donors, folds):
    check_outer(donors, folds)
    rng = np.random.default_rng(SEED)
    width = auxiliary.shape[1] if auxiliary is not None else min(768, x.shape[1])
    projection = rng.normal(size=(x.shape[1], width)).astype(np.float32)
    for fold in range(3):
        query = folds == fold
        train = ~query
        a, b = (auxiliary[train], auxiliary[query]) if auxiliary is not None else (None, None)
        yield kernel_inputs(x[train], x[query], a, b, projection, donors[train])


def oof_from_kernels(y, donors, folds, inherited, kernels_by_fold):
    check_outer(donors, folds)
    forecasts, details = {}, {}
    for fold, (views, episodes) in zip(range(3), kernels_by_fold, strict=True):
        query = folds == fold
        train = ~query
        results, settings = fit_kernels(views, episodes, y[train], donors[train], inherited)
        for method, result in results.items():
            forecasts.setdefault(method, np.full(y.shape, np.nan))[query] = result
        details[fold] = {"fit_donors": len(set(donors[train])), "query_donors": len(set(donors[query])), **settings}
    return forecasts, details


def fitting_oof(x, auxiliary, y, donors, folds, inherited=False):
    return oof_from_kernels(y, donors, folds, inherited, oof_kernel_inputs(x, auxiliary, donors, folds))


def common_predictions(y, donors, forecasts):
    observed = np.isfinite(y)
    _, donor_index = np.unique(donors, return_inverse=True)
    donor_observed = np.zeros((donor_index.max() + 1, y.shape[1]), dtype=bool)
    np.logical_or.at(donor_observed, donor_index, observed)
    support = donor_observed.sum(0) >= MINIMUM
    support &= np.max(y, axis=0, where=observed, initial=-np.inf) > np.min(
        y, axis=0, where=observed, initial=np.inf)
    for pred in forecasts.values():
        support &= (np.isfinite(pred) | ~observed).all(0)
    # The archive scorer requires finite predictions even at unobserved entries.
    return {name: checked_prediction(donor=donors, profile_row=np.arange(len(y)), target=np.arange(y.shape[1]),
                                     identity=np.full(y.shape[1], "all"), truth=y, supported=support,
                                     predicted=np.where(observed, pred, 0.))
            for name, pred in forecasts.items()}


def donor_mean_predictions(predictions):
    base = predictions["raw"]
    donors, indices = np.unique(base.donor, return_inverse=True)
    observed = np.isfinite(base.truth) & base.supported
    counts = np.zeros((len(donors), base.truth.shape[1]), dtype=int)
    np.add.at(counts, indices, observed)

    def collapse(values):
        totals = np.zeros(counts.shape)
        np.add.at(totals, indices, np.where(observed, values, 0.))
        return np.divide(totals, counts, out=np.full(counts.shape, np.nan), where=counts > 0)

    return common_predictions(collapse(base.truth), donors,
                              {name: collapse(item.predicted) for name, item in predictions.items()})


def summarize(panels, studies, tasks, weights, nboot, *, contrasts=CONTRASTS):
    draws, counts = donor_draws({p: forecasts["raw"].donor for p, forecasts in panels.items()}, studies, nboot, SEED)
    report = {}
    for name, (left, right) in contrasts.items():
        panel_effects, samples, left_scores, right_scores = {}, {}, {}, {}
        for panel, versions in panels.items():
            result = grade_panel({SEED: versions[left]}, {SEED: versions[right]}, draws[panel], True)
            if result is None:
                samples[panel] = left_scores[panel] = right_scores[panel] = None
                panel_effects[panel] = {"targets": 0, "observations": 0}
                continue
            a, b = (float(result["rho"][side].mean()) for side in ("left", "right"))
            left_scores[panel], right_scores[panel] = a, b
            samples[panel] = result["delta_bootstrap"]
            panel_effects[panel] = {"targets": result["q"], "observations": result["observations"],
                                    "left_rho": a, "right_rho": b, "delta": a - b,
                                    "ci95": interval(samples[panel]),
                                    "sparse_bootstrap_targets": result["low_support_target_replicates"],
                                    "degenerate_bootstrap_targets": result["below_two_donor_target_replicates"]}
        a, b, delta_samples = (macro(values, list(panels), tasks, weights, studies=studies)
                               for values in (left_scores, right_scores, samples))
        report[name] = {"left": left, "right": right, "left_rho": plain(a), "right_rho": plain(b),
                        "delta": {key: None if a[key] is None else float(a[key] - b[key]) for key in a},
                        "ci95": {key: interval(values) for key, values in delta_samples.items()},
                        "panels": panel_effects}
    return {"paired_contrasts": report, "study_donors": counts, "bootstrap_replicates": nboot}


def archived_audit(path):
    archive = json.loads(path.read_text())
    counts, all_weights, differences = {}, [], {}
    for panel, folds in archive["kernel_cv"].items():
        configurations = [fold["weights"] for fold in folds.values()]
        if any(w["raw"][0] != w["episodic_mixture"][0] for w in configurations):
            raise ValueError(f"Archived raw penalties differ in {panel}")
        active = [w["episodic_mixture"][1] > 0 for w in configurations]
        all_weights.extend(active)
        a, b = (archive["panels"][panel][key]["rho"] for key in ("episodic_mixture", "raw"))
        differences[panel] = None if a is None or b is None else a - b
        counts[panel] = {"nonzero_weights": sum(active), "folds": len(active)}
    difference_signs = Counter("positive" if x > 1e-10 else "negative" if x < -1e-10 else "zero"
                               for x in differences.values() if x is not None)
    a, b = (archive["models"][key] for key in ("episodic_mixture", "raw"))
    return {"scope": "archived original fitting-only OOF", "input_sha256": file_digest(path),
            "paired_delta": {key: a[key] - b[key] for key in ("metabolite", "lipid", "metabolism")},
            "paired_ci95": archive["episodic_vs_same_penalty_raw"]["ci95"],
            "nonzero_weights": sum(all_weights), "panel_folds": len(all_weights),
            "panel_delta_signs": dict(difference_signs), "panel_deltas": differences, "weight_counts": counts}


def synthetic_pilot(nboot):
    cases = {"complementary": [], "redundant": [], "unrelated": []}
    for seed in (3019, 3027, 3041, 3053, 3061):
        rng = np.random.default_rng(seed)
        n, repeats = 72, 2
        raw = rng.normal(size=(n, 12))
        def measurement(latent):
            return (np.repeat(latent, repeats, axis=0)
                    + .15 * rng.normal(size=(n * repeats, latent.shape[1]))).astype(np.float32)

        donors = np.repeat([f"synthetic-{i:03d}" for i in range(n)], repeats)
        folds = np.repeat(rng.permutation(n) % 3, repeats)
        x = measurement(raw)
        extra = np.column_stack((x[:, :6] * x[:, 6:], x[:, :6]**2 - x[:, 6:]**2))
        unrelated = measurement(rng.normal(size=raw.shape))
        y = measurement(.45 * raw[:, :6] + raw[:, :6] * raw[:, 6:])
        y[rng.random(y.shape) < .20] = np.nan
        # Both conditions use the same donors, labels, folds and RNA matrix.
        for name, frozen in (("complementary", extra), ("redundant", x), ("unrelated", unrelated)):
            forecasts, details = fitting_oof(x, frozen, y, donors, folds)
            result = summarize({name: common_predictions(y, donors, forecasts)}, {name: name},
                               {name: "abundance"}, {}, nboot)
            contrast = result["paired_contrasts"]["frozen_vs_raw"]
            cases[name].append({"seed": seed, "delta_rho": contrast["delta"]["metabolite"],
                                "ci95": contrast["ci95"]["metabolite"],
                                "paired_contrasts": result["paired_contrasts"],
                                "frozen_weights": [fold["weights"]["frozen"] for fold in details.values()]})
    return {"scope": "synthetic nonlinear signal, duplicate kernel and unrelated view", "study_donors_per_seed": 72,
            "profiles_per_donor": 2, "targets": 6, "bootstrap_replicates": nboot,
            "cases": {name: {"median_delta_rho": float(np.median([row["delta_rho"] for row in rows])),
                             "seeds": rows} for name, rows in cases.items()}}


def verified_fitting_inputs(release, scope, frozen, legacy_packet, reference):
    verified = audit_v12(release, scope, frozen, legacy_packet, reference=reference)
    if not verified["ready"]:
        raise ValueError("The original v1.2 inputs could not be verified. Run preflight for the exact files.")
    contract, receipt, inputs = bulkformer_replay_inputs(release, scope, frozen)
    return verified, contract, receipt, inputs


def replay_scores(panels, contract, nboot):
    if not panels:
        raise ValueError("No original fitting panels were loaded")
    design = (study_groups(contract, panels), contract["task_by_panel"], contract["selection_weights"], nboot)
    result = summarize(panels, *design)
    donor_means = summarize({p: donor_mean_predictions(versions) for p, versions in panels.items()}, *design)
    return {"donor_mean_sensitivity": donor_means, **result}


def replay(release, scope, frozen, nboot, legacy_packet=None):
    reference = v12_evidence()
    verified, contract, receipt, inputs = verified_fitting_inputs(release, scope, frozen, legacy_packet, reference)
    panels, details = {}, {}
    for p, auxiliary, folds in inputs:
        check_panel(p, reference[1]["panels"][p.name])
        forecasts, details[p.name] = fitting_oof(p.x_fit, auxiliary, p.y_fit, p.fit_donors, folds,
                                                  p.inherited_transform)
        panels[p.name] = common_predictions(p.y_fit, p.fit_donors, forecasts)
    return {"scope": "original fitting-only OOF", "scope_sha256": file_digest(scope / "contract.json"),
            "frozen_feature_sha256": receipt["feature_sha256"],
            "frozen_rows_sha256": file_digest(frozen / "rows.npy"), "folds": details,
            "verified_inputs": verified, **replay_scores(panels, contract, nboot)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    sub = parser.add_subparsers(dest="mode", required=True)
    audit = sub.add_parser("archive")
    audit.add_argument("input", type=Path)
    sub.add_parser("synthetic")
    for mode in ("preflight", "replay"):
        real = sub.add_parser(mode)
        for name in ("release", "scope", "frozen"):
            real.add_argument(f"--{name}", type=Path, required=True)
        real.add_argument("--legacy-packet", type=Path)
    args = parser.parse_args()
    with threadpool_limits(4):
        if args.mode == "archive":
            result = archived_audit(args.input)
        elif args.mode == "synthetic":
            result = synthetic_pilot(1000)
        elif args.mode == "preflight":
            result = audit_v12(args.release, args.scope, args.frozen, args.legacy_packet)
        else:
            result = replay(args.release, args.scope, args.frozen, 2000, args.legacy_packet)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result["analysis_source_sha256"] = file_digest(Path(__file__))
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
