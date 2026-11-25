"""Build research-only CMP RNA and paired ProCan/PRISM assay packets from frozen evidence."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from data_pipeline.download import file_digest
from metacompass.expanded_corpus import align_expression, validate_packet
from metacompass.expanded_registry import key

CMP_TERMS = "https://depmap.sanger.ac.uk/documentation/data-usage-policy/"
SOURCES = {
    "ProCan": ("protein", "DIA-MS relative protein abundance", "https://doi.org/10.6084/m9.figshare.19345397.v1",
              ("procan-matrix.tsv", "procan-mapping.tsv")),
    "PRISM": ("drug", "PRISM viability log2 fold change", "https://doi.org/10.6084/m9.figshare.25917643.v1",
              ("prism-matrix.csv", "prism-lines.csv", "prism-compounds.csv")),
}
PENDING = "eligible_rna_cmp_terms_pending"


def write_json(path, document):
    with path.with_suffix(".json.partial").open("w") as target:
        json.dump(document, target, indent=2)
        target.write("\n")
    path.with_suffix(".json.partial").replace(path)


def write_packet(path, arrays, meta):
    validate_packet(meta, arrays)
    with path.with_suffix(".npz.partial").open("wb") as target:
        np.savez_compressed(target, **arrays)
    path.with_suffix(".npz.partial").replace(path)
    meta["packet_sha256"] = file_digest(path)
    write_json(path.with_suffix(".json"), meta)


def protected_sets(frozen):
    registry = frozen / "registry"
    receipt = json.loads((registry / "freeze.json").read_text())
    protected_file = registry / "protected_donors.csv"
    if file_digest(protected_file) != receipt["artifacts"][protected_file.name]:
        raise ValueError("Changed identity or holdout artifact")
    with np.load(frozen / "prepared" / "split.npz", allow_pickle=False) as split:
        split_hash = file_digest(frozen / "prepared" / "split.npz")
        old_donors = set(split["donor"])
        protected = set(pd.read_csv(protected_file).donor_sha256) | set(split["donor"][split["held"]])
    return protected, old_donors, split_hash


def build(frozen, cell_lines, terms, out):
    os.umask(0o077)
    academic = out / "academic-packets"
    academic.mkdir(parents=True, exist_ok=True)
    policy = terms.read_text()
    if "internal proprietary research and educational purposes" not in policy or "non-transferable" not in policy:
        raise ValueError("The source snapshot must contain the applicable Sanger research terms")
    protected, old_donors, split_hash = protected_sets(frozen)
    report = {"tier": "B", "frozen_v1_split_sha256": split_hash, "protected_groups": len(protected), "packets": {}}
    provenance = json.loads((cell_lines / "provenance.json").read_text())
    ledger = pd.read_csv(cell_lines / "assay_link_audit.csv", dtype=str, keep_default_na=False)
    old_axis = json.loads((frozen / "prepared" / "manifest.json").read_text())["bulk_axis"]
    cmp_sources = ("rnaseq_all_20260323.zip", "cmp_model_list_20261013.csv",
                   "cmp_model_dataset_availability_20260727.csv", "cellosaurus.txt")
    donors_added = set()
    for cohort, (task, endpoint, release, source_names) in SOURCES.items():
        parent = cell_lines / "quarantine" / cohort / PENDING
        candidate = parent / "candidate.npz"
        candidate_doc = json.loads((parent / "candidate.json").read_text())
        if file_digest(candidate) != candidate_doc["candidate_sha256"]:
            raise ValueError(f"Changed candidate matrix {cohort}")
        identities = ledger.loc[(ledger.cohort == cohort) & (ledger.status == PENDING)].set_index(
            "assay_row", verify_integrity=True,
        )
        with np.load(candidate, allow_pickle=False) as packet:
            profiles, donors = packet["profiles"], packet["donors"]
            labels, mapping = packet["labels"], packet["label_rows"]
            matched = identities.loc[packet["observations"]]
            if (not np.array_equal(matched.donor.to_numpy(), donors[mapping]) or
                    not np.array_equal(matched.rna_profile.to_numpy(), profiles[mapping]) or
                    not matched.identity.eq("resolved").all() or not matched.held_evidence.eq("none").all() or
                    not matched.rna_source.eq("CMP_20260323").all() or not matched.donor.str.startswith("depmap/PT-").all() or
                    len(set(mapping)) != len(mapping)):
                raise ValueError(f"Changed or ambiguously mapped donor/assay evidence for {cohort}")
            select = np.asarray([key(donor) not in protected for donor in donors[mapping]])
            indices = mapping[select]
            if not len(indices):
                raise ValueError(f"No fit-eligible profiles for {cohort} after frozen checks")
            features = packet["label_features"]
            genes, rna = packet["genes"], packet["rna"][indices]
            aligned = align_expression(rna, genes, old_axis, "log2_TPM_plus_1")
            eligible = np.isfinite(aligned).mean(1) >= .85
            keep = indices[eligible]
            targets = labels[select][eligible]
            arrays = {"profiles": profiles[keep], "donors": donors[keep], "features": features,
                      "targets": targets, "rna": rna[eligible], "genes": genes}
        if not np.isfinite(targets).any(1).all() or set(map(key, arrays["donors"])) & protected:
            raise ValueError(f"Invalid measured values or protected donor overlap in {cohort}")
        selected_donors = {str(donor) for donor in arrays["donors"]}
        new_donors = {donor for donor in selected_donors if key(donor) not in old_donors}
        donors_added |= new_donors
        meta = {
            "stage": "A5", "tier": "B", "role": "fit", "task": task, "measured": True, "imputation": "none",
            "rna_unit": "log2_TPM_plus_1", "assay_unit": endpoint,
            "release": "CMP 2026-03-23 RSEM TPM",
            "assay_release": release,
            "license_evidence": {"rna": CMP_TERMS, "terms_snapshot_sha256": file_digest(terms),
                                 "assay": release, "assay_license": "CC-BY-4.0"},
            "license_scope": "Restricted to authorized internal academic research and local storage.",
            "identity_evidence": "Frozen exact SIDM/ACH and donor links checked against the Cellosaurus release, prior assay rows, and the reserved and outer-development donor hashes.",
            "source_evidence": {file: {k: provenance[file][k] for k in ("url", "sha256", "license")}
                                for file in (*cmp_sources, *source_names)},
            "candidate_sha256": candidate_doc["candidate_sha256"],
            "frozen_v1_split_sha256": split_hash,
            "withheld_donor_overlaps": int((~select).sum()),
            "excluded_coverage_qc": int((~eligible).sum()),
            "profiles": len(keep), "donors": len(selected_donors), "new_donors_vs_frozen_v1": len(new_donors),
            "finite_labels": int(np.isfinite(targets).sum()),
            "targets_with_measurements": int(np.isfinite(targets).any(0).sum()),
        }
        name = f"{cohort}_CMP_RNA"
        write_packet(academic / f"{name}.npz", arrays, meta)
        report["packets"][name] = meta
    report["new_donors_vs_frozen_v1_union"] = len(donors_added)
    write_json(out / "admitted_cell_lines.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("frozen", "cell-lines", "terms", "out"):
        parser.add_argument("--" + argument, type=Path, required=True)
    args = parser.parse_args()
    report = build(args.frozen, args.cell_lines, args.terms, args.out)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
