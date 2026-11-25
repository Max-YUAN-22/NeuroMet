"""Describe within-phenotype ranking in the published Sydney transfer."""

import argparse
from collections import Counter, defaultdict
from itertools import permutations
import json
from math import factorial, prod
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from data_pipeline.download import file_digest
from metacompass.metabolic_cardiac_transfer import locked_inputs, measured_assay, read_json, verify
from metacompass.metabolic_kernel_complementarity import MINIMUM


def centered_ranks(values, observed):
    ranks = rankdata(np.where(observed, values, np.nan), axis=0, nan_policy="omit")
    return np.where(observed, ranks - np.nanmean(ranks, axis=0), 0.)


def residual_ranks(ranks, observed, strata):
    residual = ranks.copy()
    labels = np.asarray(strata)
    for group in np.unique(labels):
        members = labels == group
        count = observed[members].sum(0)
        average = ranks[members].sum(0) / np.maximum(count, 1)
        residual[members] -= observed[members] * average
    return residual


def unit_columns(values):
    scale = np.linalg.norm(values, axis=0)
    return np.divide(values, scale, out=np.zeros_like(values), where=scale > 1e-12), scale > 1e-12


def blocked_permutation(cost, groups, observed, maximum):
    """Enumerate all donor permutations, preserving strata and joint observation masks."""
    blocks = defaultdict(list)
    for i, (group, seen) in enumerate(zip(groups, observed, strict=True)):
        blocks[(group, seen.tobytes())].append(i)
    sizes = sorted(map(len, blocks.values()), reverse=True)
    count = prod(factorial(size) for size in sizes)
    if count > maximum:
        raise ValueError(f"The registered exact permutation limit is smaller than {count}")
    null = np.zeros(1)
    for members in blocks.values():
        score = np.fromiter((cost[members, list(order)].sum() for order in permutations(members)), dtype=float)
        null = np.add.outer(null, score).ravel()
    statistic = float(cost.trace())
    extreme = int(np.count_nonzero(np.abs(null) >= abs(statistic) - 1e-12))
    return {"statistic": statistic, "permutations": count, "extreme_permutations": extreme, "two_sided_p": extreme / count,
            "exchangeability_block_sizes": sizes, "moving_donors": sum(size for size in sizes if size > 1),
            "null_interval_95": np.quantile(null, [.025, .975]).tolist()}


def decompose(truth, predictions, groups, exact_method=None, maximum=1_000_000):
    observed = np.isfinite(truth)
    spans = (np.max(truth, axis=0, where=observed, initial=-np.inf)
             > np.min(truth, axis=0, where=observed, initial=np.inf))
    support = (observed.sum(0) >= MINIMUM) & spans
    if (not support.any() or np.isinf(truth).any() or any(
            value.shape != truth.shape or not np.isfinite(value).all() for value in predictions.values())):
        raise ValueError("Phenotype audit needs finite forecasts and shared measured targets")
    measured = observed[:, support]
    y = centered_ranks(truth[:, support], measured)
    x = {name: centered_ranks(value[:, support], measured) for name, value in predictions.items()}
    y_resid = residual_ranks(y, measured, groups)
    x_resid = {k: residual_ranks(value, measured, groups) for k, value in x.items()}
    y_unit, y_varies = unit_columns(y_resid)
    normalized = {k: unit_columns(value) for k, value in x_resid.items()}
    common = y_varies & np.logical_and.reduce([item[1] for item in normalized.values()])
    stats = {}
    y_norm = np.linalg.norm(y, axis=0)
    for method, rank in x.items():
        residual = x_resid[method]
        denominator = y_norm * np.linalg.norm(rank, axis=0)
        products = ((y * rank).sum(0), (y_resid * residual).sum(0), ((y - y_resid) * (rank - residual)).sum(0))
        pooled, within, between = (np.divide(v, denominator, out=np.zeros_like(v), where=denominator > 0)
                                   for v in products)
        if not np.allclose(pooled, within + between, rtol=0., atol=1e-12):
            raise ValueError("Within and between contributions fail to reconstruct pooled Spearman")
        left, right = y_unit[:, common], normalized[method][0][:, common]
        partial = float(np.sum(left * right) / common.sum()) if common.any() else None
        stats[method] = {"pooled_rho": float(pooled.mean()), "within_rho_contribution": float(within.mean()),
                         "between_rho_contribution": float(between.mean()), "conditional_rho": partial}
        if method == exact_method and common.any():
            cost = left @ right.T / common.sum()
            stats[method]["conditional_permutation"] = blocked_permutation(cost, groups, observed, maximum)
    return {"pooled_targets": int(support.sum()), "common_conditional_targets": int(common.sum()),
            "group_donors": dict(sorted(Counter(groups).items())), "methods": stats}


def audit(query, latest, paper, spec_path):
    design = read_json(spec_path)
    config = spec_path.parent
    protocol_paths = {"latest": config / "metabolic-cardiac-transfer.json",
                      "paper": config / "metabolic-cardiac-transfer-paper.json"}
    inputs = {}
    for name, lock in (("latest", latest), ("paper", paper)):
        protocol = protocol_paths[name]
        verify(protocol, design["baseline_protocols_sha256"][name])
        verify(lock / "completed.json", design["forecast_lock_sha256"][name])
        inputs[name] = locked_inputs(query, lock, protocol)
    for name, sha in design["assay_source_sha256"].items():
        verify(query / name, sha)
    spec, roster, factors, latest_packets = inputs["latest"]
    _, paper_roster, paper_factors, paper_packets = inputs["paper"]
    if (latest_packets.keys() != paper_packets.keys() or paper_roster != roster or paper_factors != factors
            or spec["primary"][1] != design["primary_panel"]):
        raise ValueError("The two checkpoints use different phenotype or assay scopes")
    annotations = list(read_json(query / "ST003104-metabolites.json").values())
    panels = {}
    for panel, (samples, targets, predictions) in latest_packets.items():
        second_samples, second_targets, second = paper_packets[panel]
        if (samples != second_samples or targets != second_targets or any(
                not np.array_equal(predictions[key], second[key]) for key in ("raw", "raw_best_rna"))):
            raise ValueError(f"The two checkpoints do not share the same RNA controls for {panel}")
        ages = [roster[s]["age_group"] for s in samples]
        sex = [dict(part.split(":", 1) for part in factors[s]["factors"].split(" | "))["Sex"].casefold()
               for s in samples]
        if set(sex) != {"female", "male"}:
            raise ValueError(f"Unexpected sex labels for {panel}")
        strata = {"age": ages, "age_sex": [f"{a}_{s}" for a, s in zip(ages, sex, strict=True)]}
        truth, _ = measured_assay(query, spec, factors, annotations, panel, samples, targets)
        values = {"ridge": predictions["raw"], "rna_control": predictions["raw_best_rna"],
                  "latest_fusion": predictions["raw_frozen"], "paper_fusion": second["raw_frozen"]}
        panels[panel] = {name: decompose(truth, values, strata[name],
                                        design["primary_permutation_method"] if panel == design["primary_panel"]
                                        and name == "age_sex" else None, design["maximum_exact_permutations"])
                         for name in design["strata"]}
    return {"timing": design["timing"], "spec_sha256": file_digest(spec_path), "primary_panel": design["primary_panel"],
            "forecast_lock_sha256": design["forecast_lock_sha256"], "assay_source_sha256": design["assay_source_sha256"],
            "panels": panels, "additional_training_or_target_selection": False, "original_v12_assets_used": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("query", "latest", "paper", "spec-path", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = vars(parser.parse_args())
    path = args.pop("out")
    if path.exists():
        raise FileExistsError(path)
    report = audit(**args)
    with path.open("x") as handle:
        handle.write(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
