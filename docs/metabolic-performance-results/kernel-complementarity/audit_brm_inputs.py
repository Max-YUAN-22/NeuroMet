"""Audit exact specimen matches in public BrM RNA and assay metadata."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
from openpyxl import load_workbook
import rdata


def clinical_matches(path, specimens):
    with path.open("rb") as stream:
        book = load_workbook(stream, read_only=True, data_only=True)
        try:
            rows = book["Supplementary Data 1"].iter_rows(min_row=2, values_only=True)
            header = next(rows)
            sample, donor, site, measured = map(header.index, (
                "Sequencing ID", "Patient ID", "Cohort Name", "Targeted metabolomic (1=yes)",
            ))
            matched = [row for row in rows if str(row[sample]) in specimens]
        finally:
            book.close()
    if len(matched) != len(specimens) or len({row[sample] for row in matched}) != len(specimens):
        raise ValueError("Clinical specimen mapping is incomplete or repeated")
    if any(row[donor] is None or row[site] is None or str(row[measured]) != "1" for row in matched):
        raise ValueError("A matched specimen lacks donor, center or assay evidence")
    return {"specimens": len(matched), "donors": len({(row[site], row[donor]) for row in matched}),
            "specimens_by_center": dict(Counter(row[site] for row in matched)),
            "supplement_sha256": sha256(path.read_bytes()).hexdigest()}


def audit(rna_path, sample_path, clinical=None):
    counts = rdata.read_rds(rna_path)
    genes, samples = (counts.coords[axis].values.astype(str) for axis in counts.dims)
    if len(set(samples)) != len(samples) or len(set(genes)) != len(genes):
        raise ValueError("Duplicate coordinate in the RNA matrix")
    groups = defaultdict(set)
    with sample_path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            group = groups[row["Factor Value[Tumor type]"].strip()]
            sample = row["Sample Name"].strip()
            if not sample or sample in group:
                raise ValueError("Duplicate or empty assay specimen")
            group.add(sample)
    result = {
        "rna_counts": {"genes": len(genes), "specimens": len(samples),
                       "ensembl_ids": sum(bool(re.fullmatch(r"ENSG[0-9]+(?:\.[0-9]+)?", g)) for g in genes),
                       "finite_nonnegative_integer_counts": bool(np.isfinite(counts).all()
                           and (counts >= 0).all() and np.allclose(counts, np.rint(counts), rtol=0, atol=1e-9))},
        "exact_specimen_overlap": {name: {"metadata_specimens": len(members),
                                         "matched_to_rna": len(members.intersection(samples))}
                                   for name, members in sorted(groups.items())},
        "sha256": {"rna_counts": sha256(rna_path.read_bytes()).hexdigest(),
                   "assay_sample_metadata": sha256(sample_path.read_bytes()).hexdigest()},
    }
    if clinical is not None:
        result["metastasis_clinical_overlap"] = clinical_matches(clinical, groups["CNS metastases"].intersection(samples))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rna_counts", type=Path)
    parser.add_argument("sample_metadata", type=Path)
    parser.add_argument("--clinical", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.rna_counts, args.sample_metadata, args.clinical), indent=2))
