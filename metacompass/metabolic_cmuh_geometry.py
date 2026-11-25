"""Describe held-donor RNA kernel geometry before viewing CMUH lipid outcomes."""

import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from data_pipeline.download import file_digest
from metacompass.metabolic_cmuh_forecasts import query_inputs, read_json
from metacompass.metabolic_formal_residual import grouped_splits
from metacompass.metabolic_kernel_complementarity import SEED
from metacompass.v6_baselines import features, kernels


RNA = ("raw", "rank", "rbf", "projection")
FOLDS = "cmuh-rna-geometry/3019"


def held_kernels(x, held_x, h, held_h, projection):
    raw, query, kept = features(x, held_x, "log")
    _, rank_query, _ = features(x, held_x, "rank")
    _, frozen_query, _ = features(h, held_h, "log")
    _, random_query, _ = features(raw @ projection[kept], query @ projection[kept], "log")
    views = {"raw": query, "rank": rank_query, "frozen": frozen_query, "projection": random_query}
    if any(not values.shape[1] for values in views.values()):
        raise ValueError("A held view lacks features after fit-only preprocessing")
    result = {name: kernels(values, values[:0], "linear")[0] for name, values in views.items()}
    result["rbf"] = kernels(query, query[:0], "rbf")[0]
    return result


def u_center(gram):
    """Remove diagonal self-similarities from the held Gram matrix."""
    n = len(gram)
    if gram.shape != (n, n) or n <= 3 or not np.isfinite(gram).all():
        raise ValueError("U-centering needs a finite Gram matrix with at least four rows")
    result = gram.astype(np.float64, copy=True)
    np.fill_diagonal(result, 0)
    sums = result.sum(0)
    result -= (sums[:, None] + sums[None, :]) / (n - 2)
    result += sums.sum() / ((n - 1) * (n - 2))
    np.fill_diagonal(result, 0)
    return result


def paired_contrasts(grams, donors, tissues):
    tumor = {donor: i for i, donor in enumerate(donors) if tissues[i] == "TP"}
    adjacent = {donor: i for i, donor in enumerate(donors) if tissues[i] == "NT"}
    paired = sorted(tumor.keys() & adjacent.keys())
    a = np.array([tumor[key] for key in paired], dtype=np.intp)
    b = np.array([adjacent[key] for key in paired], dtype=np.intp)
    return {name: (matrix[np.ix_(a, a)] + matrix[np.ix_(b, b)] - matrix[np.ix_(a, b)] - matrix[np.ix_(b, a)])
            for name, matrix in grams.items()}, len(paired)


def alignment(grams):
    vectors = {name: u_center(matrix).ravel() for name, matrix in grams.items()}
    norms = {name: np.linalg.norm(vector) for name, vector in vectors.items()}
    if min(norms.values()) <= 1e-12:
        raise ValueError("At least one held kernel has no off-diagonal structure")
    normalized = {name: vector / norms[name] for name, vector in vectors.items()}
    frozen = normalized["frozen"]
    baseline = np.column_stack([normalized[name] for name in RNA])
    coefficients, _, rank, _ = np.linalg.lstsq(baseline, frozen, rcond=None)
    residual = frozen - baseline @ coefficients
    return {"frozen_alignment_with_rna": {name: float(frozen @ normalized[name]) for name in RNA},
            "frozen_squared_norm_outside_rna_kernel_span": float(residual @ residual), "rna_span_rank": int(rank)}


def compare(x, h, donor, tissue):
    projection = np.random.default_rng(SEED).normal(size=(x.shape[1], h.shape[1])).astype(np.float32)
    results = []
    for train, held in grouped_splits(donor, FOLDS):
        grams = held_kernels(x[train], x[held], h[train], h[held], projection)
        observed_donor, observed_tissue = donor[held], tissue[held]
        pair_grams, pairs = paired_contrasts(grams, observed_donor, observed_tissue)
        fold = {"fit_donors": len(set(donor[train])), "held_donors": len(set(observed_donor)),
                "all_profiles": {"n": int(held.sum()), **alignment(grams)},
                "paired_tumor_minus_adjacent": {"n": pairs, **alignment(pair_grams)}}
        for label, code in (("tumor", "TP"), ("adjacent", "NT")):
            kept = observed_tissue == code
            fold[label] = {"n": int(kept.sum()), **alignment({name: matrix[np.ix_(kept, kept)]
                                                               for name, matrix in grams.items()})}
        results.append(fold)
    return results


def audit(rna, frozen, rna_audit, mapping, protocol):
    contract = read_json(protocol)
    report = read_json(mapping)
    if contract["mapping_sha256"] != file_digest(mapping) or contract["scope_sha256"] != report["scope_sha256"]:
        raise ValueError("RNA axis differs from the published evaluation mapping")
    x, h, roster = query_inputs(rna, frozen, rna_audit, report["gene_axis"])
    with threadpool_limits(4):
        folds = compare(x, h, roster["donor"], roster["tissue"])
    summary = {}
    for name in ("all_profiles", "tumor", "adjacent", "paired_tumor_minus_adjacent"):
        parts = [fold[name] for fold in folds]
        summary[name] = {"fold_n": [p["n"] for p in parts], "fold_means": {
            control: float(np.mean([p["frozen_alignment_with_rna"][control] for p in parts])) for control in RNA},
            "frozen_squared_norm_outside_rna_kernel_span_by_fold": [
                p["frozen_squared_norm_outside_rna_kernel_span"] for p in parts]}
    return {"scope": "CMUH expression-only held donor geometry", "scope_sha256": contract["scope_sha256"],
            "seed": SEED, "assay_values_accessed": False, "folds": folds, "summary": summary,
            "inputs_sha256": {name: file_digest(p) for name, p in {
                "rna": rna, "frozen": frozen, "rna_audit": rna_audit, "mapping": mapping, "protocol": protocol}.items()},
            "analysis_sha256": file_digest(Path(__file__))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("rna", "frozen", "rna-audit", "mapping", "protocol", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = vars(parser.parse_args())
    out = args.pop("out")
    result = audit(**args)
    with out.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
