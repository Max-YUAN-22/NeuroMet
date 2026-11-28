"""Audit the GEO GSE152506 and SpaTemGRN inputs without training a model.

The SpaTemGRN processed matrix contains 56 plaque-induced genes only. It must
never be treated as a measured metabolomics panel or a full-gene RNA matrix.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "configs" / "neuromet" / "gse152506_sources.json"
PROCESSED_FIELDS = {"spot_id", "x", "y", "age", "genotype"}
META_FIELDS = {
    "spot_id", "x", "y", "Level_01", "Level_02", "Level_03",
    "Region_new", "Age", "Genotype", "coord_Y_reg", "coord_X_reg",
    "plaque_index",
}
AGE_SCALE = {3: 0.0, 6: 0.2, 12: 0.6, 18: 1.0}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verified(path: Path, expected: str) -> str:
    if not path.is_file():
        raise ValueError(f"Missing input: {path}")
    actual = sha256(path)
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path}: {actual} != {expected}")
    return actual


def parse_soft(path: Path) -> dict[str, dict[str, str]]:
    samples: dict[str, dict[str, str]] = {}
    current: dict[str, str] | None = None
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            line = line.rstrip("\n")
            if line.startswith("^SAMPLE = "):
                current = {"gsm": line.split(" = ", 1)[1]}
            elif current is not None and line.startswith("!Sample_title = "):
                current["slide"] = line.split(" = ", 1)[1]
                slide = current["slide"]
                if slide in samples:
                    raise ValueError(f"Duplicate GEO slide: {slide}")
                samples[slide] = current
            elif current is not None and line.startswith("!Sample_characteristics_ch1 = "):
                item = line.split(" = ", 1)[1]
                if ": " in item:
                    key, value = item.split(": ", 1)
                    current[key] = value
    for slide, sample in samples.items():
        if "age" not in sample or "genotype" not in sample:
            raise ValueError(f"Incomplete GEO metadata: {slide}")
    return samples


def read_rows(path: Path) -> tuple[list[str], dict[str, dict[str, str]]]:
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        header = list(reader.fieldnames or [])
        if "spot_id" not in header:
            raise ValueError(f"Missing spot_id in {path}")
        rows: dict[str, dict[str, str]] = {}
        for row in reader:
            spot = row["spot_id"]
            if spot in rows:
                raise ValueError(f"Duplicate spot_id in {path}: {spot}")
            rows[spot] = row
    return header, rows


def finite(value: str, where: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Non-numeric {where}: {value!r}") from exc
    if not math.isfinite(result):
        raise ValueError(f"Non-finite {where}: {value!r}")
    return result


def audit_processed(source: Path, registry: dict, samples: dict) -> tuple[dict, set[str], set[str]]:
    file_hashes = {}
    slide_counts: Counter[str] = Counter()
    selected_spots: set[str] = set()
    common_genes: set[str] | None = None
    for arm, expected_genotype in (("ad", "AD"), ("wt", "WT")):
        paths = {
            "processed": source / "processed_data" / f"{arm}_pig.csv",
            "metadata": source / "meta_data" / f"{arm}_pig_meta.csv",
        }
        for kind, path in paths.items():
            rel = f"{'processed_data' if kind == 'processed' else 'meta_data'}/{path.name}"
            file_hashes[rel] = verified(path, registry["spatemgrn_files"][rel])
        expr_header, expr = read_rows(paths["processed"])
        meta_header, meta = read_rows(paths["metadata"])
        if not PROCESSED_FIELDS.issubset(expr_header) or not META_FIELDS.issubset(meta_header):
            raise ValueError(f"Missing SpaTemGRN fields for {arm}")
        genes = set(expr_header) - PROCESSED_FIELDS
        if len(genes) != 56 or (common_genes is not None and genes != common_genes):
            raise ValueError(f"Unexpected PIG gene panel for {arm}: {len(genes)}")
        common_genes = genes
        if expr.keys() != meta.keys():
            raise ValueError(f"Expression/metadata spot mismatch for {arm}")
        for spot, row in expr.items():
            detail = meta[spot]
            slide = spot.split("__", 1)[0]
            if slide not in samples or slide not in registry["selected_slides"][expected_genotype]:
                raise ValueError(f"Unexpected slide for {arm}: {slide}")
            sample = samples[slide]
            age = int(detail["Age"])
            if sample["age"] != f"{age}M":
                raise ValueError(f"GEO age mismatch: {spot}")
            if detail["Genotype"] != expected_genotype or row["genotype"] != expected_genotype:
                raise ValueError(f"Genotype mismatch: {spot}")
            if sample["genotype"] != ("TG" if expected_genotype == "AD" else "WT"):
                raise ValueError(f"GEO genotype mismatch: {spot}")
            if not math.isclose(finite(row["age"], f"{spot} age"), AGE_SCALE[age], abs_tol=1e-8):
                raise ValueError(f"Normalized age mismatch: {spot}")
            for axis in ("x", "y"):
                if not math.isclose(finite(row[axis], f"{spot} {axis}"),
                                    finite(detail[axis], f"{spot} metadata {axis}"), abs_tol=1e-8):
                    raise ValueError(f"Coordinate mismatch: {spot}")
            finite(detail["plaque_index"], f"{spot} plaque_index")
            for gene in genes:
                finite(row[gene], f"{spot} {gene}")
            slide_counts[slide] += 1
        selected_spots.update(expr)
    if set(slide_counts) != set(registry["selected_slides"]["AD"] + registry["selected_slides"]["WT"]):
        raise ValueError("Selected-slide coverage mismatch")
    return {
        "file_sha256": file_hashes,
        "spot_count": len(selected_spots),
        "gene_count": len(common_genes or ()),
        "genes": sorted(common_genes or ()),
        "slide_spot_counts": dict(sorted(slide_counts.items())),
    }, selected_spots, common_genes or set()


def audit_raw(path: Path, samples: dict, selected_spots: set[str], pig_genes: set[str]) -> dict:
    slide_counts: Counter[str] = Counter()
    raw_spots: set[str] = set()
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        header_line = stream.readline().rstrip("\r\n")
        header = header_line.split(",")
        if header[0] != "newindex" or len(set(header)) != len(header):
            raise ValueError("Unexpected or duplicate raw-count gene header")
        genes = set(header[1:])
        if not pig_genes.issubset(genes):
            raise ValueError(f"Missing {len(pig_genes - genes)} PIG genes in raw counts")
        for line in stream:
            spot, sep, _ = line.partition(",")
            if not sep or not spot:
                raise ValueError("Malformed raw-count row")
            if spot in raw_spots:
                raise ValueError(f"Duplicate raw-count spot: {spot}")
            slide = spot.split("__", 1)[0]
            if slide not in samples:
                raise ValueError(f"Raw-count slide absent from GEO SOFT: {slide}")
            raw_spots.add(spot)
            slide_counts[slide] += 1
    if not selected_spots.issubset(raw_spots):
        raise ValueError(f"{len(selected_spots - raw_spots)} processed spots absent from raw counts")
    if set(slide_counts) != set(samples):
        raise ValueError("Raw counts do not cover all GEO slides")
    return {
        "spot_count": len(raw_spots),
        "gene_count": len(genes),
        "slide_spot_counts": dict(sorted(slide_counts.items())),
        "processed_spots_present": len(selected_spots),
        "numeric_values_audited": False,
    }


def audit_logcpm(path: Path, samples: dict, selected_spots: set[str], pig_genes: set[str]) -> dict:
    slide_counts: Counter[str] = Counter()
    filtered_spots: set[str] = set()
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        header = stream.readline().rstrip("\r\n").split(",")
        if header[0] not in ("", "newindex") or len(set(header)) != len(header):
            raise ValueError("Unexpected or duplicate logCPM gene header")
        genes = set(header[1:])
        if not pig_genes.issubset(genes):
            raise ValueError(f"Missing {len(pig_genes - genes)} PIG genes in logCPM")
        for line in stream:
            spot, sep, _ = line.partition(",")
            if not sep or not spot or spot in filtered_spots:
                raise ValueError(f"Malformed or duplicate logCPM spot: {spot}")
            slide = spot.split("__", 1)[0]
            if slide not in samples:
                raise ValueError(f"logCPM slide absent from GEO SOFT: {slide}")
            filtered_spots.add(spot)
            slide_counts[slide] += 1
    if not selected_spots.issubset(filtered_spots):
        raise ValueError(f"{len(selected_spots - filtered_spots)} SpaTemGRN spots absent from logCPM")
    if set(slide_counts) != set(samples):
        raise ValueError("logCPM does not cover all GEO slides")
    return {
        "spot_count": len(filtered_spots),
        "gene_count": len(genes),
        "slide_spot_counts": dict(sorted(slide_counts.items())),
        "processed_spots_present": len(selected_spots),
        "numeric_values_audited": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spatemgrn-dir", type=Path, required=True)
    parser.add_argument("--geo-soft", type=Path, required=True)
    parser.add_argument("--raw-counts", type=Path, required=True)
    parser.add_argument("--logcpm", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    soft_hash = verified(args.geo_soft, registry["geo_soft_sha256"])
    raw_hash = verified(args.raw_counts, registry["raw_counts_sha256"])
    logcpm_hash = verified(args.logcpm, registry["logcpm_sha256"])
    samples = parse_soft(args.geo_soft)
    if len(samples) != 20:
        raise ValueError(f"Expected 20 GEO slides, found {len(samples)}")
    processed, selected_spots, pig_genes = audit_processed(args.spatemgrn_dir, registry, samples)
    raw = audit_raw(args.raw_counts, samples, selected_spots, pig_genes)
    logcpm = audit_logcpm(args.logcpm, samples, selected_spots, pig_genes)
    result = {
        "status": "source_audit_only_no_metabolite_labels",
        "accession": "GSE152506",
        "spatemgrn_commit": registry["spatemgrn_commit"],
        "source_sha256": {"geo_soft": soft_hash, "raw_counts": raw_hash, "logcpm": logcpm_hash},
        "geo_sample_count": len(samples),
        "geo_samples": {slide: samples[slide] for slide in sorted(samples)},
        "spatemgrn_processed": processed,
        "geo_raw_counts": raw,
        "geo_logcpm": logcpm,
        "limitations": [
            "SpaTemGRN matrix is 56 PIG genes from eight slides; it is not full-gene RNA.",
            "GSE152506 is spatial RNA, not measured metabolomics.",
            "GEO SOFT does not explicitly link sections to biological animal IDs.",
            "Matrix numeric values and missingness are not audited by this script.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Audited {len(samples)} GEO slides, {raw['spot_count']} raw grid rows, "
          f"{logcpm['spot_count']} filtered logCPM spots, "
          f"{processed['spot_count']} SpaTemGRN spots; wrote {args.output}")


if __name__ == "__main__":
    main()
