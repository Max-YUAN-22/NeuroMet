"""Rebuild the public CAMP BRCA1 development partition and compare RNA kernels."""

import argparse
import json
from pathlib import Path
import tarfile
import tempfile

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from metacompass.expanded_renal import camp_sheet, digest, drop_duplicate_features, finite_values, matrix_csv
from metacompass.expanded_v12_camp import brca_donors, hashed
from metacompass.metabolic_formal_residual import grouped_splits
from metacompass.metabolic_kernel_complementarity import (
    RNA_CONTRASTS, SEED, common_predictions, donor_mean_predictions, fit_outer, fitting_oof, summarize,
)


CAMP_MD5 = "d86574fff5395b88e9888cc40f92d1cf"
CAMP_DATA = "pancancer_metabolomics/data"
PILOT_CONTRASTS = {**RNA_CONTRASTS, "best_rna_vs_tissue_mean": ("raw_best_rna", "tissue_mean"),
                   "tissue_mean_vs_raw": ("tissue_mean", "raw")}
RESPLIT_SEEDS = (3019, 3027, 3041, 3053, 3061)


def annotated_inputs(archive, geo):
    if digest(archive, "md5") != CAMP_MD5:
        raise ValueError("Unexpected CAMP v0.3.4 archive checksum")
    with tarfile.open(archive, "r:gz") as release, tempfile.TemporaryDirectory() as temporary:
        members = {item.name: item for item in release.getmembers() if item.isfile()}
        master = f"{CAMP_DATA}/MasterMapping_MetImmune_03_16_2022_release.csv"
        with release.extractfile(members[master]) as stream:
            mapping = pd.read_csv(stream, dtype=str, keep_default_na=False)
        rows = mapping.loc[mapping.Dataset.eq("BRCA1")].copy()
        if len(rows) != 108 or not rows.RNAID.is_unique or not rows.MetabID.is_unique:
            raise ValueError("Unexpected CAMP BRCA1 sample inventory")

        rna_name, = rows.RNAFile.unique()
        assay_name, = rows.MetabFile.unique()
        paths = []
        for folder, name in (("transcriptomics_processed", rna_name), ("metabolomics_processed", assay_name)):
            path = Path(temporary) / Path(name).name
            with release.extractfile(members[f"{CAMP_DATA}/{folder}/{path.name}"]) as stream:
                path.write_bytes(stream.read())
            paths.append(path)
        rna = drop_duplicate_features(matrix_csv(paths[0], True))[0]
        with pd.ExcelFile(paths[1]) as book:
            assay = drop_duplicate_features(camp_sheet(book, "data", set(rows.MetabID)))[0]
        data_hashes = {"rna": digest(paths[0]), "metabolites": digest(paths[1]), "geo": digest(geo)}
        x = finite_values(rna.loc[rows.RNAID])
        y = finite_values(assay.loc[rows.MetabID])
    donors = brca_donors(geo, rows).to_numpy(dtype=str)
    fit = np.array([int(hashed(f"camp-v12/{SEED}/{d}")[:8], 16) >= .20 * 2**32 for d in donors])
    nfit, ntest = (len(set(donors[idx])) for idx in (fit, ~fit))
    if (int(fit.sum()), int((~fit).sum()), nfit, ntest) != (78, 30, 46, 17):
        raise ValueError("Public reconstruction differs from the audited CAMP development partition")
    if not np.isfinite(x).all() or np.isfinite(y).sum() != 29393:
        raise ValueError("Public reconstruction differs from the measured BRCA1 view")
    arrays = (x, y, donors, rows.TN.to_numpy(dtype=str), fit, data_hashes)
    axes = (rna.columns.to_numpy(dtype=str), assay.columns.to_numpy(dtype=str))
    return arrays, axes


def inputs(archive, geo):
    arrays, _ = annotated_inputs(archive, geo)
    return arrays


def run(archive, geo):
    x, y, donors, tissue, fit, hashes = inputs(archive, geo)
    rng = np.random.default_rng(SEED)
    projection = rng.normal(size=(x.shape[1], min(768, x.shape[1]))).astype(np.float32)
    predictions, settings = fit_outer(x[fit], x[~fit], None, None, projection, y[fit], donors[fit], False)
    query, donor, kind = y[~fit], donors[~fit], tissue[~fit]
    tissue_means = np.full_like(query, np.nan)
    for code in ("Tumor", "Normal"):
        observed = y[fit & (tissue == code)]
        support = np.isfinite(observed).any(0)
        tissue_means[np.ix_(kind == code, support)] = np.nanmean(observed[:, support], axis=0)
    predictions["tissue_mean"] = tissue_means
    report = {}
    for name, keep in [("all", np.ones(len(query), bool)), ("tumor", kind == "Tumor"), ("normal", kind == "Normal")]:
        paired = common_predictions(query[keep], donor[keep], {k: v[keep] for k, v in predictions.items()})
        report[name] = summarize({name: paired}, {name: "CAMP BRCA1"}, {name: "abundance"}, {}, 2000,
                                 contrasts=PILOT_CONTRASTS)
        if name == "all":
            report["donor_mean"] = summarize({name: donor_mean_predictions(paired)}, {name: "CAMP BRCA1"},
                                             {name: "abundance"}, {}, 2000, contrasts=PILOT_CONTRASTS)
    return {"scope": "CAMP BRCA1 historical native RMA development partition", "specimens": len(x),
            "fit_specimens": int(fit.sum()), "development_specimens": int((~fit).sum()),
            "fit_donors": len(set(donors[fit])), "development_donors": len(set(donors[~fit])),
            "genes": x.shape[1], "measured_metabolite_values": int(np.isfinite(y).sum()),
            "source_sha256": hashes, "selection": settings, "scores": report}


def resplit_fit(archive, geo):
    x, y, donors, _, fit, hashes = inputs(archive, geo)
    x, y, donors = x[fit], y[fit], donors[fit]
    forecasts, selections = {}, {}
    for seed in RESPLIT_SEEDS:
        groups = tuple(grouped_splits(donors, f"camp-native-fit-robustness/{seed}"))
        folds = np.stack([held for _, held in groups]).argmax(0)
        predictions, selections[seed] = fitting_oof(x, None, y, donors, folds)
        forecasts.update({(seed, name): arr for name, arr in predictions.items()})

    shared = common_predictions(y, donors, forecasts)
    scores = {}
    design = ({"BRCA1": "CAMP BRCA1"}, {"BRCA1": "abundance"}, {}, 2000)
    for seed in RESPLIT_SEEDS:
        variants = {name: item for (s, name), item in shared.items() if seed == s}
        scores[seed] = {
            "all_profiles": summarize({"BRCA1": variants}, *design, contrasts=RNA_CONTRASTS),
            "donor_mean": summarize({"BRCA1": donor_mean_predictions(variants)}, *design, contrasts=RNA_CONTRASTS),
        }
    return {"scope": "Repeated nested donor CV inside the original CAMP BRCA1 native RMA fitting partition",
            "fit_profiles": len(x), "fit_donors": len(set(donors)), "source_sha256": hashes,
            "common_targets_across_repeats_and_methods": int(shared[(RESPLIT_SEEDS[0], "raw")].supported.sum()),
            "development_donors_used_for_analysis": 0, "biological_targets_available": y.shape[1],
            "scores": scores, "selections": selections}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "geo", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--fit-resampling", action="store_true", help="Repeat nested CV within the CAMP fitting donors")
    args = parser.parse_args()
    with threadpool_limits(4):
        result = (resplit_fit if args.fit_resampling else run)(args.archive, args.geo)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
