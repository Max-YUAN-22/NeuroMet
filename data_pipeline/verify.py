"""Validate official clinical and expression files without guessing patient identifiers."""

import csv
import gzip
import math
from collections import Counter
from pathlib import Path


def unique(values, what: str) -> set[str]:
    values = list(values)
    result = set(values)
    if any(not value.strip() for value in values) or len(result) != len(values):
        raise ValueError(f"Empty or duplicate {what}")
    return result


def clinical(path: Path) -> list[dict[str, str]]:
    required = {"Index", "Sample_id", "response_label", "RECIST", "Timing", "ICI"}
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        if not required <= set(reader.fieldnames or ()):
            raise ValueError("Missing COMPASS clinical fields")
        rows = list(reader)
    if not rows or any(None in row or None in row.values() for row in rows):
        raise ValueError("Empty or nonrectangular clinical table")
    for field in ("Index", "Sample_id"):
        unique((row[field] for row in rows), field)
    if {row["response_label"] for row in rows} - {"R", "NR"}:
        raise ValueError("Unknown COMPASS response label")
    return rows


def clinical_summary(rows: list[dict[str, str]]) -> dict:
    patient_field = next((k for k in ("patient_id", "Patient ID") if k in rows[0]), None)
    patients = set(row[patient_field] for row in rows) if patient_field else None
    return {
        "clinical_rows": len(rows),
        "patient_id_field": patient_field,
        "distinct_patient_id_values": len(patients) if patients is not None else None,
        "n_R": sum(row["response_label"] == "R" for row in rows),
        "n_NR": sum(row["response_label"] == "NR" for row in rows),
        "timing": dict(Counter(row["Timing"] for row in rows)),
        "recist": dict(Counter(row["RECIST"] for row in rows)),
        "treatment": dict(Counter(row["ICI"] for row in rows)),
    }


def tpm_matrix(path: Path, *, genes_in_rows: bool) -> tuple[set[str], list[str]]:
    opener = gzip.open if path.suffix == ".gz" else Path.open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f, delimiter="\t")
        header = next(reader, [])
        offset = 1 if genes_in_rows else 2
        names = header[offset:]
        unique(names, "TPM column identifiers")
        if not names or (not genes_in_rows and header[:2] != ["Index", "cancer_code"]):
            raise ValueError("Unexpected TPM header")
        row_ids = []
        for row in reader:
            if len(row) != len(header):
                raise ValueError("Nonrectangular TPM matrix")
            row_ids.append(row[0])
            if not genes_in_rows and (not row[1].isdecimal() or not 0 <= int(row[1]) < 33):
                raise ValueError("Invalid cancer code")
            if any(not math.isfinite(value) or value < 0 for value in map(float, row[offset:])):
                raise ValueError("Nonfinite or negative TPM")
    unique(row_ids, "TPM row identifiers")
    if not row_ids:
        raise ValueError("Empty TPM matrix")
    return (set(names), row_ids) if genes_in_rows else (set(row_ids), names)
