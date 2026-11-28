"""Compare RNA between high and low plaque-index spots within each AD section and region."""

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from audit_gse152506 import REGISTRY, finite, parse_soft, read_rows, sha256, verified
from summarize_stage_panel import PANEL


MIN_REGION_SPOTS = 12
TAIL_FRACTIONS = (0.25, 0.20, 1 / 3)
SELECTED_REGIONS = ("AUD", "SSp", "PTL", "RSP", "TH", "FB")


def read_expression(path, spots, genes):
    expression = {}
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        header = stream.readline().rstrip("\r\n").split(",")
        if header[0] not in ("", "newindex") or len(header) != len(set(header)):
            raise ValueError("Unexpected logCPM header")
        positions = {gene: header.index(gene) for gene in genes}
        for line in stream:
            spot, _, _ = line.partition(",")
            if spot not in spots:
                continue
            fields = line.rstrip("\r\n").split(",")
            if len(fields) != len(header) or spot in expression:
                raise ValueError(f"Malformed or duplicate logCPM spot: {spot}")
            expression[spot] = {
                gene: finite(fields[index], f"{spot} {gene}") for gene, index in positions.items()
            }
    if expression.keys() != spots.keys():
        raise ValueError("GEO expression does not cover every annotated spot")
    return expression


def tail_contrast(ranked, expression, programs, genes, fraction):
    n_tail = int(len(ranked) * fraction)
    low, high = ranked[:n_tail], ranked[-n_tail:]
    if low[-1][0] >= high[0][0]:
        return None
    changes = {
        gene: fmean(expression[spot][gene] for _, spot in high)
        - fmean(expression[spot][gene] for _, spot in low)
        for gene in genes
    }
    return {
        "spots_per_tail": n_tail,
        "plaque_index_mean_low": round(fmean(value for value, _ in low), 5),
        "plaque_index_mean_high": round(fmean(value for value, _ in high), 5),
        "gene_high_minus_low_logcpm": {gene: round(value, 5) for gene, value in changes.items()},
        "program_mean_high_minus_low_logcpm": {
            program: round(fmean(changes[gene] for gene in members), 5)
            for program, members in programs.items()
        },
    }


def summarize(logcpm, soft, ad_metadata):
    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    hashes = {
        "geo_logcpm": verified(logcpm, registry["logcpm_sha256"]),
        "geo_soft": verified(soft, registry["geo_soft_sha256"]),
        "spatemgrn_ad_metadata": verified(ad_metadata, registry["spatemgrn_files"]["meta_data/ad_pig_meta.csv"]),
        "stage_gene_panel": sha256(PANEL),
    }
    samples = parse_soft(soft)
    _, spots = read_rows(ad_metadata)
    programs = json.loads(PANEL.read_text(encoding="utf-8"))["programs"]
    genes = sorted({gene for members in programs.values() for gene in members})
    expression = read_expression(logcpm, spots, genes)
    regions = defaultdict(list)
    for spot, meta in spots.items():
        slide = spot.split("__", 1)[0]
        if (slide not in registry["selected_slides"]["AD"] or samples[slide]["genotype"] != "TG"
                or samples[slide]["age"] != meta["Age"] + "M" or meta["Genotype"] != "AD"):
            raise ValueError(f"Inconsistent AD slide/age for {spot}")
        regions[(slide, meta["Region_new"])].append((finite(meta["plaque_index"], spot), spot))
    summaries = []
    for (slide, region), values in sorted(regions.items()):
        if len(values) < MIN_REGION_SPOTS or region in ("", "unknown"):
            continue
        ranked = sorted(values)
        contrasts = {}
        for fraction in TAIL_FRACTIONS:
            result = tail_contrast(ranked, expression, programs, genes, fraction)
            if result is not None:
                contrasts[f"{fraction:.4f}"] = result
        if contrasts:
            summaries.append({
                "slide": slide, "age": samples[slide]["age"], "region": region,
                "spot_count": len(values), "contrasts": contrasts,
            })
    common_regions = set.intersection(*(
        {row["region"] for row in summaries if row["slide"] == slide and "0.2500" in row["contrasts"]}
        for slide in registry["selected_slides"]["AD"]
    ))
    return {
        "status": "exploratory_cross_sectional_rna",
        "source_sha256": hashes,
        "spatemgrn_commit": registry["spatemgrn_commit"],
        "ad_slides": registry["selected_slides"]["AD"],
        "matched_ad_spots": len(spots),
        "min_region_spots": MIN_REGION_SPOTS,
        "tail_fractions": TAIL_FRACTIONS,
        "candidate_regions": SELECTED_REGIONS,
        "regions_with_quartile_contrasts_at_all_ages": sorted(common_regions),
        "programs": programs,
        "section_region_contrasts": summaries,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logcpm", type=Path, required=True)
    parser.add_argument("--geo-soft", type=Path, required=True)
    parser.add_argument("--ad-metadata", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = summarize(args.logcpm, args.geo_soft, args.ad_metadata)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Matched {report['matched_ad_spots']} AD spots and summarized "
          f"{len(report['section_region_contrasts'])} section-region groups.")


if __name__ == "__main__":
    main()
