"""Build the versioned gene, enzyme and pathway axes from public annotations."""

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

from data_pipeline.download import file_digest


ROOTS = ("1430728", "382551", "1234174", "165159", "400206")
TARGETS = ("IDO1", "SLC16A3", "NT5E", "CD36")
ENZYME_CODE = re.compile(r"\d+(?:\.[\d-]+){3}")


def build(gmt, relations, uniprot, gene_map, pilot):
    pilot_pathways = json.loads(pilot.read_text())["pathways"]
    with ZipFile(gmt) as archive:
        terms = {key: (name, set(genes)) for name, key, *genes in (
            line.split("\t") for line in archive.read("ReactomePathways.gmt").decode().splitlines()
        )}
    children = defaultdict(list)
    for parent, child in csv.reader(relations.open(), delimiter="\t"):
        if parent in terms and child in terms:
            children[parent].append(child)
    roots = [f"R-HSA-{root}" for root in ROOTS]
    allowed = {}
    for row in csv.DictReader(gene_map.open()):
        allowed[row["gene_name"]] = row["ensid"]
    available = {gene for key in roots for gene in terms[key][1]} & allowed.keys()
    available.update(set(TARGETS) & allowed.keys())
    genes = sorted(available)
    selected = set(roots) | {row["id"] for row in pilot_pathways}
    for parent in roots[:2]:
        selected.update(key for key in children[parent] if len(terms[key][1] & available) >= 15)
    pathways = [{"id": key, "name": terms[key][0], "genes": sorted(terms[key][1] & available)}
                for key in sorted(selected)]
    enzymes = defaultdict(set)
    for row in csv.DictReader(uniprot.open(), delimiter="\t"):
        gene = row["Gene Names (primary)"]
        if gene in available:
            for key in ENZYME_CODE.findall(row["EC number"]):
                enzymes[key].add(gene)
    if not 2000 <= len(genes) <= 3000 or not enzymes:
        raise ValueError(f"Unexpected registry coverage: {len(genes)} genes and {len(enzymes)} EC classes")
    return {
        "version": "reactome98-uniprot2026_04-v1",
        "sources": {
            "Reactome 98 GMT": file_digest(gmt), "Reactome 98 relations": file_digest(relations),
            "UniProtKB 2026_04 reviewed Homo sapiens with EC annotations": file_digest(uniprot),
            "COMPASS symbol-to-Ensembl panel": file_digest(gene_map),
        },
        "genes": genes, "ensembl": {gene: allowed[gene] for gene in genes}, "pathways": pathways,
        "enzymes": {key: sorted(enzymes[key]) for key in sorted(enzymes)},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("gmt", "relations", "uniprot", "gene_map", "pilot", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    result = build(args.gmt, args.relations, args.uniprot, args.gene_map, args.pilot)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
