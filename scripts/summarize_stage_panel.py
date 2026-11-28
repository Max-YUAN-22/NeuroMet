"""Summarize a predefined RNA gene panel per GEO section, without spot-level inference.

Output contains descriptive section medians, not metabolite levels, trajectories of
the same animals, disease forecasts, or estimates of population uncertainty.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

from audit_gse152506 import REGISTRY, ROOT, parse_soft, verified


PANEL = ROOT / "configs" / "neuromet" / "stage_gene_panel.json"


def summarize(logcpm: Path, soft: Path, panel_path: Path) -> dict:
    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    hashes = {
        "logcpm": verified(logcpm, registry["logcpm_sha256"]),
        "geo_soft": verified(soft, registry["geo_soft_sha256"]),
    }
    samples = parse_soft(soft)
    panel = json.loads(panel_path.read_text(encoding="utf-8"))
    genes = sorted({g for group in panel["programs"].values() for g in group})
    by_slide: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    spot_ids: set[str] = set()
    with gzip.open(logcpm, "rt", encoding="utf-8", newline="") as stream:
        header = stream.readline().rstrip("\r\n").split(",")
        if header[0] not in ("", "newindex") or len(header) != len(set(header)):
            raise ValueError("Unexpected logCPM header")
        indices = {gene: header.index(gene) for gene in genes if gene in header}
        if len(indices) != len(genes):
            raise ValueError(f"Missing panel genes: {sorted(set(genes) - set(indices))}")
        for line in stream:
            fields = line.rstrip("\r\n").split(",")
            if len(fields) != len(header):
                raise ValueError("Malformed logCPM row width")
            spot = fields[0]
            if spot in spot_ids:
                raise ValueError(f"Duplicate spot: {spot}")
            spot_ids.add(spot)
            slide = spot.split("__", 1)[0]
            if slide not in samples:
                raise ValueError(f"Spot absent from GEO metadata: {spot}")
            for gene, index in indices.items():
                value = float(fields[index])
                if not math.isfinite(value):
                    raise ValueError(f"Nonfinite {gene} in {spot}")
                by_slide[slide][gene].append(value)
    if len(spot_ids) != 10327 or set(by_slide) != set(samples):
        raise ValueError("Unexpected section/spot coverage")
    slide_results = {}
    grouped: dict[tuple[str, str], list[str]] = defaultdict(list)
    for slide in sorted(samples):
        sample = samples[slide]
        if sample["genotype"] not in ("TG", "WT") or sample["age"] not in ("3M", "6M", "12M", "18M"):
            raise ValueError(f"Unexpected GEO stage metadata: {slide}")
        arm = "AD" if sample["genotype"] == "TG" else sample["genotype"]
        age = sample["age"]
        grouped[(age, arm)].append(slide)
        slide_results[slide] = {
            "age": age,
            "genotype": arm,
            "spot_count": len(by_slide[slide][genes[0]]),
            "median_logcpm": {
                gene: round(statistics.median(by_slide[slide][gene]), 6)
                for gene in genes
            },
            "mean_logcpm": {
                gene: round(statistics.fmean(by_slide[slide][gene]), 6)
                for gene in genes
            },
            "fraction_above_zero": {
                gene: round(sum(value > 0 for value in by_slide[slide][gene]) /
                            len(by_slide[slide][gene]), 6)
                for gene in genes
            },
        }
    stage_results = {}
    for (age, arm), slides in sorted(grouped.items()):
        stage_results[f"{arm}_{age}"] = {
            "slide_count": len(slides),
            "slides": sorted(slides),
            "mean_of_slide_medians": {
                gene: round(statistics.mean(slide_results[s]["median_logcpm"][gene] for s in slides), 6)
                for gene in genes
            },
            "mean_of_slide_means": {
                gene: round(statistics.mean(slide_results[s]["mean_logcpm"][gene] for s in slides), 6)
                for gene in genes
            },
            "mean_of_slide_fractions_above_zero": {
                gene: round(statistics.mean(slide_results[s]["fraction_above_zero"][gene] for s in slides), 6)
                for gene in genes
            },
            "population_inference_allowed": False,
        }
    return {
        "status": "descriptive_cross_sectional_rna_only",
        "source_sha256": hashes,
        "panel": panel,
        "spot_count": len(spot_ids),
        "slide_count": len(slide_results),
        "slides": slide_results,
        "stages": stage_results,
        "limitations": [
            "Ages are cross-sectional; these are not repeated measurements of the same animals.",
            "GEO metadata lacks explicit animal IDs.",
            "Each genotype has only one slide at 6M and 12M; no population inference from stage contrasts.",
            "The 6M expression anomaly reported by SpaTemGRN is not corrected here.",
            "RNA medians are neither measured metabolites nor clinical prognosis labels.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logcpm", type=Path, required=True)
    parser.add_argument("--geo-soft", type=Path, required=True)
    parser.add_argument("--panel", type=Path, default=PANEL)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.logcpm, args.geo_soft, args.panel)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Summarized {result['slide_count']} slides and {result['spot_count']} spots; "
          f"wrote {args.output}")


if __name__ == "__main__":
    main()
