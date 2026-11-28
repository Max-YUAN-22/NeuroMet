"""Check RNA stage-panel direction in the independent GSE168137 5xFAD bulk cohort."""

import argparse
import csv
import gzip
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from audit_gse152506 import sha256, verified
from summarize_stage_panel import PANEL


SOFT_SHA256 = "6a14ba7f1c2ce758f822943852e4bf7fbf888e249c1f1d1d99dbb0696b63c93f"
COUNTS_SHA256 = "42abc787bb96fb26815f2e9842c782bba6788d33eccb5572e6554880e719167e"
GENCODE_M21_SHA256 = "f7676191a38e941c81548f5d5312ba68a853f67d638c0830b0d41a5663830aa4"


def read_metadata(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        records = stream.read().split("\n^SAMPLE = ")[1:]
    samples = {}
    animals = defaultdict(list)
    for record in records:
        lines = record.splitlines()
        title, = (line.removeprefix("!Sample_title = ") for line in lines if line.startswith("!Sample_title = "))
        fields = dict(line.removeprefix("!Sample_characteristics_ch1 = ").split(": ", 1)
                      for line in lines if line.startswith("!Sample_characteristics_ch1 = "))
        strain, tissue, sex, age = (fields[k] for k in ("strain", "tissue", "Sex", "time (month)"))
        animal = title.rsplit("_", 1)[-1]
        sample = (tissue, sex, int(age), animal)
        if sample in samples:
            raise ValueError(f"Duplicate sample metadata: {sample}")
        samples[sample] = strain.casefold()
        animals[animal].append((strain, tissue, sex, int(age)))
    for animal, rows in animals.items():
        if {row[1] for row in rows} != {"cortex", "hippocampus"} or len(rows) != 2:
            raise ValueError(f"Unexpected paired tissues for {animal}")
        if len({(strain, sex, age) for strain, _, sex, age in rows}) != 1:
            raise ValueError(f"Inconsistent metadata for {animal}")
    return samples, len(animals)


def map_panel(path, genes):
    mapped = defaultdict(set)
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            if line.startswith("#"):
                continue
            fields = line.split("\t", 8)
            if len(fields) == 9 and fields[2] == "gene":
                attributes = dict(re.findall(r'(\w+) "([^"]+)"', fields[8]))
                name = attributes["gene_name"]
                if name in genes:
                    mapped[name].add(attributes["gene_id"].split(".", 1)[0])
    ambiguous = {name: sorted(ids) for name, ids in mapped.items() if len(ids) != 1}
    if ambiguous or genes - mapped.keys():
        raise ValueError(f"Unresolved mapping. Missing: {sorted(genes - mapped.keys())}. Ambiguous: {ambiguous}")
    return {gene: next(iter(ids)) for gene, ids in sorted(mapped.items())}


def read_counts(path, metadata, mapped):
    targets = {gene_id: gene for gene, gene_id in mapped.items()}
    panel = {}
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream, delimiter="\t")
        id_label, *headers = next(reader)
        columns = []
        conflicts = []
        for header in headers:
            strain, tissue, age, sex, animal = header.casefold().split("_")
            if not age.endswith("mon"):
                raise ValueError(f"Invalid age in {header}")
            key = (tissue, sex, int(age.removesuffix("mon")), animal)
            columns.append(key)
            if key in metadata and strain != metadata[key]:
                conflicts.append({
                    "animal_id": animal, "tissue": tissue, "age_months": key[2],
                    "count_header_strain": strain, "geo_soft_strain": metadata[key],
                })
        if id_label != "gene_id" or len(columns) != len(metadata) or set(columns) != metadata.keys():
            raise ValueError("Count columns and GEO sample metadata do not match")
        sample_totals = [0.0] * len(columns)
        for gene_id, *counts in reader:
            values = [float(count) for count in counts]
            if len(values) != len(columns) or any(not math.isfinite(v) or v < 0 for v in values):
                raise ValueError(f"Invalid counts for {gene_id}")
            for index, value in enumerate(values):
                sample_totals[index] += value
            gene = targets.get(gene_id.split(".", 1)[0])
            if gene is not None:
                if gene in panel:
                    raise ValueError(f"Duplicate target counts for {gene}")
                panel[gene] = values
    if panel.keys() != mapped.keys() or not all(total > 0 for total in sample_totals):
        raise ValueError(f"Incomplete RNA counts. Missing panel genes: {sorted(mapped.keys() - panel.keys())}")
    grouped = defaultdict(list)
    excluded_animals = {conflict["animal_id"] for conflict in conflicts}
    for index, column in enumerate(columns):
        tissue, sex, age, animal = column
        if animal in excluded_animals:
            continue
        grouped[metadata[column], tissue, sex, age].append({
            gene: math.log2(1 + 1_000_000 * counts[index] / sample_totals[index])
            for gene, counts in panel.items()
        })
    return grouped, conflicts, excluded_animals


def summarize(counts: Path, soft: Path, gtf: Path):
    hashes = {
        "geo_counts": verified(counts, COUNTS_SHA256),
        "geo_soft": verified(soft, SOFT_SHA256),
        "gencode_gtf": verified(gtf, GENCODE_M21_SHA256),
        "stage_gene_panel": sha256(PANEL),
    }
    programs = json.loads(PANEL.read_text(encoding="utf-8"))["programs"]
    genes = {gene for members in programs.values() for gene in members}
    metadata, animal_count = read_metadata(soft)
    mapped = map_panel(gtf, genes)
    groups, conflicts, excluded_animals = read_counts(counts, metadata, mapped)
    comparisons = []
    for tissue, age, sex in sorted({(tissue, age, sex) for _, tissue, sex, age in groups}):
        ad = groups["5xfad;bl6", tissue, sex, age]
        wt = groups["bl6", tissue, sex, age]
        delta = {gene: fmean(row[gene] for row in ad) - fmean(row[gene] for row in wt)
                 for gene in mapped}
        comparisons.append({
            "tissue": tissue, "age_months": age, "sex": sex,
            "n_5xfad": len(ad), "n_wt": len(wt),
            "gene_5xfad_minus_wt_mean_log2_cpm_plus_one": {gene: round(value, 5) for gene, value in delta.items()},
            "program_5xfad_minus_wt_mean_log2_cpm_plus_one": {
                program: round(fmean(delta[gene] for gene in members), 5)
                for program, members in programs.items()
            },
        })
    return {
        "accession": "GSE168137",
        "status": "descriptive_cross_sectional_bulk_rna",
        "source_sha256": hashes,
        "input_tissue_sample_count": len(metadata),
        "input_paired_tissue_animal_groups": animal_count,
        "analyzed_tissue_sample_count": sum(map(len, groups.values())),
        "analyzed_paired_tissue_animal_groups": animal_count - len(excluded_animals),
        "genotype_label_conflicts": conflicts,
        "excluded_animal_ids": sorted(excluded_animals),
        "gene_to_ensembl": mapped,
        "programs": programs,
        "comparisons": comparisons,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counts", type=Path, required=True)
    parser.add_argument("--geo-soft", type=Path, required=True)
    parser.add_argument("--gencode-gtf", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = summarize(args.counts, args.geo_soft, args.gencode_gtf)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Summarized {report['analyzed_tissue_sample_count']} RNA samples from "
          f"{report['analyzed_paired_tissue_animal_groups']} paired tissue groups.")


if __name__ == "__main__":
    main()
