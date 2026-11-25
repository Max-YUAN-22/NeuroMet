"""Compare v5 and v6 stored correlations on the same six historical donor/target panels.

Neural estimates average the three seed-specific study medians. The v6 primary
endpoint instead averages predictions across seeds before computing correlations.
Run after v6 scoring: python -m scripts.v6_compare_history
"""
import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from metacompass.v5_experiment import _digest_json
from metacompass.v6_experiment import digest, hash_axis


V5 = Path("docs/metabolic-v5-results")
V6 = Path("docs/metabolic-v6-results")
STUDIES = ("COAD", "HCC", "HurthleCC", "OV", "PDAC", "ccRCC1")


def historical_scores(path, models):
    with gzip.open(path, "rt", newline="") as stream:
        reader = csv.DictReader(stream)
        rows = [r for r in reader if r["study"] in STUDIES and r["model"] in models]
    table = pd.DataFrame(rows)
    for col in ("measured", "spearman"):
        table[col] = pd.to_numeric(table[col], errors="raise")
    table["mapped"] = table["mapped"].map({"True": True, "False": False})
    if table.mapped.isna().any() or not np.isfinite(table.spearman).all():
        raise ValueError("Invalid v6 mapped flag or correlation")
    return table


def compare(v5, v6, primary, baseline, seeds, donor_counts):
    v5 = v5.rename(columns={"target_key": "target", "n_measured": "measured"})
    result = []
    for study in STUDIES:
        new = v6.loc[v6.study == study]
        old = v5.loc[v5.study == study]
        # The v6 scorer emits precisely the targets with variable truth and at
        # least eight measured donors. Every model is scored on that fixed set.
        reference = new[new.model == baseline].set_index("target", verify_integrity=True)
        if reference.empty:
            raise ValueError(f"Missing v6 historical baseline for {study}")
        for panel in ("full", "mapped"):
            previous = old[old.panel == panel]
            old_ref = previous[previous.model == "rna_ridge"].set_index("target", verify_integrity=True)
            use = reference if panel == "full" else reference[reference.mapped]
            targets = use.index.intersection(old_ref.index, sort=True)
            if targets.empty:
                raise ValueError(f"Empty shared {study} {panel} panel")
            measured = use.loc[targets, "measured"].to_numpy()
            if not np.array_equal(measured, old_ref.loc[targets, "measured"]) or min(measured) < 8:
                raise ValueError(f"Historical measurements differ for {study}")
            families = [
                ("v5", "real", previous, [f"real_{seed}" for seed in seeds]),
                ("v5", "rna_v4_pretrained", previous, [f"rna_v4_pretrained_{seed}" for seed in seeds]),
                ("v5", "rna_ridge", previous, ["rna_ridge"]),
                ("v6", primary, new, [f"{primary}@{seed}" for seed in seeds]),
                ("v6", baseline, new, [baseline]),
            ]
            for version, family, table, names in families:
                medians = []
                for name in names:
                    values = table[table.model == name].set_index("target", verify_integrity=True).loc[targets]
                    if not np.array_equal(values.measured, measured) or not np.isfinite(values.spearman).all():
                        raise ValueError(f"Missing or non-comparable {study} {name} scores on shared panel")
                    medians.append(values.spearman.median())
                result.append(dict(study=study, panel=panel, version=version, model=family,
                                   fits=len(names), patients=donor_counts[study], study_targets=len(targets),
                                   mean_fit_median_spearman=float(np.mean(medians))))
    by_study = pd.DataFrame(result)
    aggregate = by_study.groupby(["panel", "version", "model", "fits"], as_index=False).agg(
        patients=("patients", "sum"), study_targets=("study_targets", "sum"),
        mean_fit_median_spearman=("mean_fit_median_spearman", "mean"))
    return pd.concat([by_study, aggregate.assign(study="historical_six")], ignore_index=True)


def run(output):
    old = json.loads((V5 / "locked" / "lock.json").read_text())
    score = json.loads((V5 / "external" / "score_manifest.json").read_text())
    sample = json.loads((V5 / "development-confirmatory" / "sample_manifest.json").read_text())
    previous = V5 / "external" / "per_metabolite.csv.gz"
    if (_digest_json(sample) != old["sample_manifest_sha256"]
            or digest(V5 / "locked" / "lock.json") != score["lock_sha256"]
            or digest(previous) != score["score_files"][previous.name]):
        raise ValueError("Stored v5 lock, patient manifest or scores changed")
    lock = json.loads((V6 / "lock.json").read_text())
    seeds = lock["selection"]["seeds"]
    if seeds != old["seeds"]:
        raise ValueError("Seed membership differs across versions")
    donor_counts = {}
    for study in STUDIES:
        ids = sample["reserved_camp"][study]
        metadata = lock["query_inputs"][study]
        annotations = old["input_manifest"]["external_metadata"][study]
        if hash_axis(ids) != metadata["ids"] or any(metadata[k] != v for k, v in annotations.items()):
            raise ValueError(f"Donor identity/order or assay annotations differ for {study}")
        outcome = f"data/v3/converted_extensions/camp_atlas/{study}/metabolite.local.npz"
        if lock["hashes"][outcome] != score["scored_outcomes"][study]:
            raise ValueError(f"Outcome digest differs for {study}")
        donor_counts[study] = len(ids)
    primary = lock["selection"]["primary_model"]
    baseline = lock["selection"]["primary_baseline"]
    models = [baseline, *[f"{primary}@{seed}" for seed in seeds]]
    v6 = historical_scores(V6 / "per_target.csv.gz", models)
    result = compare(pd.read_csv(previous), v6, primary, baseline, seeds, donor_counts)
    result.to_csv(output, index=False)
    print(result[result.study == "historical_six"].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=V6 / "historical_v5_comparison.csv")
    run(parser.parse_args().output)
