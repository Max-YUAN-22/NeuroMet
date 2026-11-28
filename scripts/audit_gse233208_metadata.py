"""Count GSE233208 mouse sample IDs and flag ambiguous genotype labels."""

import argparse
import csv
import gzip
import json
from collections import Counter
from pathlib import Path

from audit_gse152506 import sha256


ACCESSION = "GSE233208"
GEO_URL = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE233nnn/GSE233208/"
FAMILY = f"{ACCESSION}_family.soft.gz"
SHEETS = (
    f"{ACCESSION}_pilot_samples.csv.gz",
    f"{ACCESSION}_5XFAD_8samples.csv.gz",
    *(f"{ACCESSION}_visium_5xFAD_{date}_sample_meta.csv.gz"
      for date in ("11-15-21", "11-24-21", "12-13-21", "12-20-21")),
)


def soft_group_counts(path: Path) -> dict:
    groups = Counter()
    sample_ids = set()
    with gzip.open(path, "rt", encoding="utf-8") as source:
        for line in source:
            if line.startswith("^SAMPLE = "):
                sample_id = line.removeprefix("^SAMPLE = ").strip()
                if sample_id in sample_ids:
                    raise ValueError(f"Duplicate GEO accession: {sample_id}")
                sample_ids.add(sample_id)
            elif line.startswith("!Sample_characteristics_ch1 = group: "):
                groups[line.removeprefix("!Sample_characteristics_ch1 = group: ").strip()] += 1
    if sum(groups.values()) != len(sample_ids):
        raise ValueError("GEO sample and group counts differ")
    return dict(sorted(groups.items()))


def audit(source_dir: Path) -> dict:
    samples = {}
    sources = {}
    for name in SHEETS:
        path = source_dir / name
        with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as stream:
            lines = (line.lstrip("\ufeff") for line in stream if line.strip())
            reader = csv.DictReader(lines)
            if not {"SAMPLE", "Age", "Condition"} <= set(reader.fieldnames or []):
                raise ValueError(f"Unexpected columns: {path}")
            for row in reader:
                sample = row["SAMPLE"].strip()
                if not sample:
                    if any(value.strip() for col, value in row.items() if col and value):
                        raise ValueError(f"Missing mouse ID: {path}:{reader.line_num}")
                    continue
                if sample in samples:
                    raise ValueError(f"Duplicate mouse sample ID: {sample}")
                age, genotype = row["Age"].strip(), row["Condition"].strip()
                if age not in {"4mo", "6mo", "8mo", "12mo"} or genotype not in {"5X", "5X?", "WT"}:
                    raise ValueError(f"Unexpected age/genotype: {sample}: {age}, {genotype}")
                samples[sample] = {
                    "age": age,
                    "reported_genotype": genotype,
                    "sex": row.get("Sex") or None,
                    "source_file": name,
                }
        sources[name] = {"url": GEO_URL + "suppl/" + name, "sha256": sha256(path)}
    groups = soft_group_counts(source_dir / FAMILY)
    sources[FAMILY] = {"url": GEO_URL + "soft/" + FAMILY, "sha256": sha256(source_dir / FAMILY)}
    counts = Counter((v["age"], v["reported_genotype"]) for v in samples.values())
    return {
        "accession": ACCESSION,
        "status": "metadata_audit_before_expression_validation",
        "sources": sources,
        "geo_records_by_group": groups,
        "mouse_sample_ids": len(samples),
        "mouse_counts_by_age": {
            age: {genotype: counts[(age, genotype)] for genotype in ("WT", "5X", "5X?")}
            for age in ("4mo", "6mo", "8mo", "12mo")
        },
        "ambiguous_genotype_ids": sorted(k for k, v in samples.items() if v["reported_genotype"] == "5X?"),
        "mouse_samples": dict(sorted(samples.items())),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.source_dir)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Audited {report['mouse_sample_ids']} mouse sample IDs. "
          f"Ambiguous labels: {', '.join(report['ambiguous_genotype_ids'])}.")


if __name__ == "__main__":
    main()
