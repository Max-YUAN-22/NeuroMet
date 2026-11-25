"""Diagnose pooled Spearman in the measured cardiac donor folds."""

import argparse
import json
from pathlib import Path

import numpy as np

from data_pipeline.download import file_digest
from metacompass.metabolic_kernel_complementarity import MINIMUM, common_predictions
from metacompass.v71_train import correlation


def diagnostics(truth, donor, folds, predicted):
    if len(set(donor)) != len(donor) or set(folds) != {0, 1, 2}:
        raise ValueError("Expected one observation per donor in the registered three folds")
    support = common_predictions(truth, donor, predicted)["raw"].supported
    observed = np.isfinite(truth)
    intercept = np.full_like(truth, np.nan)
    within = {}
    for fold in sorted(set(folds)):
        held = folds == fold
        fit_counts = observed[~held].sum(0)
        fit_sum = np.nansum(truth[~held], axis=0, dtype=np.float64)
        intercept[held] = np.divide(fit_sum, fit_counts, out=np.full(truth.shape[1], np.nan), where=fit_counts > 0)
        test = truth[held]
        finite = observed[held]
        retained = support & (finite.sum(0) >= MINIMUM)
        retained &= np.max(test, axis=0, where=finite, initial=-np.inf) > np.min(
            test, axis=0, where=finite, initial=np.inf
        )
        within[str(fold)] = {
            "held_donors": int(held.sum()),
            "scores": {name: correlation(test, values[held], selected=retained, minimum=MINIMUM)
                       for name, values in {**predicted, "fitting_mean_only": intercept}.items()},
        }
    methods = {**predicted, "fitting_mean_only": intercept}
    means = {}
    for name in methods:
        values = [fold["scores"][name]["rho"] for fold in within.values() if fold["scores"][name]["rho"] is not None]
        means[name] = float(np.mean(values)) if values else None
    return {"pooled_spearman": {name: correlation(truth, values, selected=support, minimum=MINIMUM)
                               for name, values in methods.items()},
            "within_fold_spearman": within, "mean_of_fold_scores": means}


def audit(replay):
    receipt = replay / "completed.json"
    registered = json.loads(receipt.read_text())
    panels = {}
    for name, reference in registered["panels"].items():
        path = replay / f"{name}.npz"
        if file_digest(path) != reference["predictions_and_observations_sha256"]:
            raise ValueError(f"Saved held predictions differ from their receipt: {name}")
        methods = ("raw", "raw_frozen", "raw_best_rna")
        with np.load(path, allow_pickle=False) as packet:
            panels[name] = diagnostics(packet["truth"], packet["donor"], packet["fold"],
                                       {method: packet[method] for method in methods})
    return {"scope": "exploratory diagnostic after reviewing the registered pooled scores",
            "replay_receipt_sha256": file_digest(receipt), "panels": panels}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = audit(args.replay)
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
