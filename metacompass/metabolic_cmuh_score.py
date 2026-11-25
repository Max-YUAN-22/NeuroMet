"""Score a locked CMUH prediction archive on aligned measured lipid outcomes."""

import argparse
import json
from pathlib import Path
import re

import numpy as np

from data_pipeline.download import file_digest
from metacompass.metabolic_cmuh_forecasts import METHODS, read_json
from metacompass.metabolic_kernel_complementarity import SEED, common_predictions
from metacompass.metabolic_program_compare import MINIMUM, donor_draws, grade_panel, interval


CONTRASTS = {"vs_ridge": "raw", "vs_best_rna_control": "raw_best_rna"}
BOOTSTRAPS = 2000
GAIN = .01
HALF_WIDTH = .02


def prediction_inputs(lock):
    path = lock / "predictions.npz"
    receipt = read_json(lock / "completed.json")
    digest = file_digest(path)
    if (receipt["prediction_sha256"] != digest or tuple(receipt["methods"]) != METHODS
            or receipt["candidate_outcomes_accessed"]):
        raise ValueError("Prediction archive differs from its RNA-only lock")
    with np.load(path, allow_pickle=False) as data:
        samples, donors, tissues, targets = (data[name] for name in ("sample", "donor", "tissue", "refmet"))
        forecasts = {name: data[name] for name in METHODS}
    if (samples.ndim != 1 or donors.shape != samples.shape or tissues.shape != samples.shape
            or targets.ndim != 1 or not len(targets) or not len(samples) or len(samples) != receipt["profiles"]
            or set(tissues) != {"TP", "NT"} or any(axis.dtype.kind != "U" for axis in (samples, donors, tissues, targets))
            or len(set(samples)) != len(samples) or len(set(targets)) != len(targets)
            or np.any(samples == "") or np.any(donors == "")
            or any(not re.fullmatch(r"RM\d+", target) for target in targets)
            or len(set(zip(donors, tissues, strict=True))) != len(samples)
            or targets.tolist() != receipt["forecast_targets"]
            or any(arr.shape != (len(samples), len(targets)) or not np.isfinite(arr).all() for arr in forecasts.values())):
        raise ValueError("Malformed locked samples, targets or forecasts")
    return receipt, samples, donors, tissues, targets, forecasts


def measured_outcomes(path, expected_samples, expected_targets):
    with np.load(path, allow_pickle=False) as data:
        samples, targets, values, observed = (data[name] for name in ("sample", "refmet", "pmol", "observed"))
    if (samples.ndim != 1 or targets.ndim != 1 or samples.dtype.kind != "U" or targets.dtype.kind != "U"
            or values.shape != (len(samples), len(targets)) or observed.shape != values.shape
            or values.dtype.kind not in "fiu" or observed.dtype.kind != "b"
            or len(set(samples)) != len(samples) or len(set(targets)) != len(targets)
            or set(samples) != set(expected_samples) or set(targets) != set(expected_targets)):
        raise ValueError("Lipid outcome axes or observed mask differ from the lock")
    if not np.isfinite(values[observed]).all() or np.any(values[observed] < 0):
        raise ValueError("Observed pmol must be finite and nonnegative")
    row = {sample: i for i, sample in enumerate(samples)}
    col = {target: i for i, target in enumerate(targets)}
    return np.where(observed, values.astype(np.float64), np.nan)[np.ix_(
        [row[sample] for sample in expected_samples], [col[target] for target in expected_targets])]


def within_donor(y, donors, tissues, forecasts):
    tumor = {donor: i for i, donor in enumerate(donors) if tissues[i] == "TP"}
    normal = {donor: i for i, donor in enumerate(donors) if tissues[i] == "NT"}
    pair_donors = sorted(tumor.keys() & normal.keys())
    a = np.asarray([tumor[donor] for donor in pair_donors], dtype=np.intp)
    b = np.asarray([normal[donor] for donor in pair_donors], dtype=np.intp)
    log_y = np.full(y.shape, np.nan)
    np.log2(y, out=log_y, where=y > 0)
    return log_y[a] - log_y[b], np.asarray(pair_donors, dtype=str), {
        name: estimates[a].astype(np.float64) - estimates[b] for name, estimates in forecasts.items()}


def grade(y, donors, targets, forecasts, nboot=BOOTSTRAPS):
    counts = np.isfinite(y).sum(0)  # One row per donor in every prespecified analysis.
    coverage = {str(target): int(count) for target, count in zip(targets, counts, strict=True)}
    result = {"donors": len(donors), "observed_donors_by_target": coverage, "contrasts": {}, "supported_targets": []}
    if len(donors) < MINIMUM:
        return result
    predictions = common_predictions(y, donors, forecasts)
    support = predictions["raw"].supported
    result["supported_targets"] = targets[support].tolist()
    if not support.any():
        return result
    draws, _ = donor_draws({"cmuh": donors}, {"cmuh": "CMUH"}, nboot, SEED)
    for name, comparator in CONTRASTS.items():
        row = grade_panel({SEED: predictions["raw_frozen"]}, {SEED: predictions[comparator]}, draws["cmuh"], True)
        left, right = row["rho"]["left"][0], row["rho"]["right"][0]
        lo, hi = interval(row["delta_bootstrap"])
        result["contrasts"][name] = {"rho_metaridge": float(left.mean()), "rho_comparator": float(right.mean()),
            "delta": float((left - right).mean()), "ci95": [lo, hi], "half_width": (hi - lo) / 2,
            "observations": row["observations"], "sparse_target_replicates": row["low_support_target_replicates"],
            "degenerate_target_replicates": row["below_two_donor_target_replicates"],
            "by_target": {str(t): {"rho_metaridge": float(a), "rho_comparator": float(b), "delta": float(a - b)}
                          for t, a, b in zip(targets[support], left, right, strict=True)}}
    return result


def score_locked(lock, outcomes, outcome_source):
    receipt, samples, donors, tissues, targets, forecasts = prediction_inputs(lock)
    source = read_json(outcome_source)
    lock_hash = file_digest(lock / "completed.json")
    if "lock_receipt_sha256" in source and source["lock_receipt_sha256"] != lock_hash:
        raise ValueError("The outcome pack was prepared for a different forecast lock")
    outcome_hash = file_digest(outcomes)
    if (source["sha256"] != outcome_hash or source["unit"] != "pmol" or not source["source"]
            or not source["observed_mask_provenance"]):
        raise ValueError("Expected documented measured outcomes in pmol")
    y = measured_outcomes(outcomes, samples, targets)
    scores = {}
    for title, tissue in (("tumor", "TP"), ("adjacent", "NT")):
        keep = tissues == tissue
        scores[title] = grade(y[keep], donors[keep], targets, {name: pred[keep] for name, pred in forecasts.items()})
    y_pair, pair_donors, paired = within_donor(y, donors, tissues, forecasts)
    scores["within_donor_log2_difference"] = grade(y_pair, pair_donors, targets, paired)
    primary = scores["tumor"]["contrasts"]
    meets = len(primary) == len(CONTRASTS) and all(c["ci95"][0] > GAIN and c["half_width"] <= HALF_WIDTH
                                                   for c in primary.values())
    return {"scope_sha256": receipt["scope_sha256"], "predictions_sha256": receipt["prediction_sha256"],
            "prediction_receipt_sha256": lock_hash,
            "outcomes_sha256": outcome_hash, "outcome_receipt_sha256": file_digest(outcome_source),
            "outcome_source": source["source"], "observed_mask_provenance": source["observed_mask_provenance"],
            "pretraining_exclusion_verified": receipt["pretraining_exclusion_verified"],
            "practical_gain": GAIN, "maximum_half_width": HALF_WIDTH, "donor_bootstraps": BOOTSTRAPS,
            "meets_primary_effect_and_precision_criteria": meets, "scores": scores,
            "source_sha256": file_digest(Path(__file__))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("lock", "outcomes", "outcome-source", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = vars(parser.parse_args())
    out = args.pop("out")
    if out.exists():
        raise FileExistsError(out)
    result = score_locked(**args)
    with out.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
