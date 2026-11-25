"""Freeze conservative, assay-level compound and enzyme mappings without using predictions."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import re
import unicodedata

import numpy as np

from data_pipeline.download import file_digest
from metacompass.metabolic_program_data import assay_annotations
from metacompass.v7_network import load_network
from metacompass.v71_data import json_write

KNOWN = "reliable_compound_or_lipid_identity"
XREFS = {
    "hmdb": "metHMDBID", "kegg": "metKEGGID", "chebi": "metChEBIID",
    "bigg": "metBiGGID", "metanetx": "metMetaNetXID", "inchi": "metInChI",
}
FIELDS = {
    "hmdb": ("HMDB", "HMDB_ID", "HMDB.ID", "canonical_id"),
    "kegg": ("KEGG", "KEGG_ID", "KEGG.ID", "canonical_id"),
    "chebi": ("ChEBI", "CHEBI", "ChEBI.ID", "canonical_id"),
    "bigg": ("BiGG", "BiGG_ID"), "metanetx": ("MetaNetX", "MetaNetX_ID"),
    "inchi": ("InChI", "inchi"),
}
ID_PATTERNS = {
    "hmdb": r"HMDB\d+", "kegg": r"C\d{5}", "chebi": r"CHEBI:\d+",
    "bigg": r"[A-Za-z0-9_]+", "metanetx": r"MNXM\d+", "inchi": r"InChI=.+",
}
DEGREE_LIMIT = 32
NEIGHBOR_GENE_LIMIT = 128


def name_key(value):
    text = unicodedata.normalize("NFKC", str(value)).replace("−", "-").replace("–", "-")
    return " ".join(text.strip().casefold().split())


def formula_key(value):
    return re.sub(r"\s+", "", str(value).strip())


def id_key(group, value):
    return value if group == "inchi" else value.casefold()


def index_compounds(metabolites):
    by_parent, xrefs, name_formula = defaultdict(list), defaultdict(set), defaultdict(set)
    for key, record in metabolites.items():
        parent = record.get("metsNoComp") or key
        by_parent[parent].append(key)
        for group, field in XREFS.items():
            text = record.get(field, "")
            for v in [text] if group == "inchi" else re.split(r"[;,|]", text):
                v = v.strip()
                if re.fullmatch(ID_PATTERNS[group], v, re.IGNORECASE):
                    xrefs[group, id_key(group, v)].add(parent)
        name, formula = name_key(record["name"]), formula_key(record.get("formula", ""))
        if name and formula:
            name_formula[name, formula].add(parent)
    return by_parent, xrefs, name_formula


def resolve(row, identity, xrefs, names):
    if identity != KNOWN:
        return None, [], "source identity is below the reliable annotation threshold"
    identifiers = []
    hits = []
    for group, fields in FIELDS.items():
        for field in fields:
            value = str(row.get(field) or "").strip()
            if re.fullmatch(ID_PATTERNS[group], value, re.IGNORECASE):
                entry = (group, id_key(group, value))
                if entry in xrefs:
                    identifiers.append([field, value])
                    hits.append(xrefs[entry])
    formula = formula_key(row.get("Formula") or row.get("formula") or "")
    name_matches = []
    for field in ("Standardized.name", "original_name"):
        value = name_key(row.get(field, ""))
        if value and all(token not in value for token in (";", "/", "|")) and formula:
            if matched := names.get((value, formula)):
                name_matches.append((field, matched))
    if hits:
        candidates = set.intersection(*hits)
        if name_matches and not any(candidates & v for _, v in name_matches):
            return None, identifiers, "chemical identifier and exact name/formula disagree"
        if len(candidates) == 1:
            return next(iter(candidates)), identifiers, "exact source xref"
        return None, identifiers, "source xrefs conflict or resolve to multiple parent compounds"
    if not name_matches:
        return None, [], "no exact xref or exact name/formula in pinned Human-GEM"
    candidates = set.intersection(*(v for _, v in name_matches))
    if len(candidates) != 1:
        return None, [], "name and formula do not resolve a unique parent compound"
    return next(iter(candidates)), [[f, row[f]] for f, _ in name_matches] + [["Formula", formula]], "exact name and formula"


def genes_for(net, reactions, gene_lookup):
    support = net.gene_reaction[:, sorted(reactions)].getnnz(axis=1)
    ordered = sorted(((int(support[i]), gene_lookup[g]) for i, g in enumerate(net.genes)
                      if support[i] and g in gene_lookup), key=lambda pair: (-pair[0], pair[1]))
    return [i for _, i in ordered]


def build(release, scope, gem, quality, out):
    contract = json.loads((scope / "contract.json").read_text())
    audit = json.loads(quality.read_text())
    if audit["scope_sha256"] != file_digest(scope / "contract.json"):
        raise ValueError("Previous chemistry metadata does not belong to this scope")
    manifest = json.loads((release / "prepared/manifest.json").read_text())
    genes = manifest["bulk_axis"]
    gene_lookup = {gene: i for i, gene in enumerate(genes)}
    registry = gem / "processed/network_registry.json"
    metabolites = json.loads(registry.read_text())["metabolites"]
    parents, xrefs, names = index_compounds(metabolites)
    net = load_network(gem)
    for_reactions = net.stoichiometry.tocsr()
    for_species = net.stoichiometry.tocsc()
    pathways = net.module_reaction.tocsc()
    species_index = {key: i for i, key in enumerate(net.species)}
    parent_of = [metabolites[i].get("metsNoComp") or i for i in net.species]
    parent_reactions = {
        parent: set(for_reactions[[species_index[i] for i in ids]].indices)
        for parent, ids in parents.items()
    }
    if net.gene_reaction.shape != (len(net.genes), len(net.reactions)):
        raise ValueError("Unexpected gene-to-reaction axes")
    gene_degree = {
        gene_lookup[g]: int(net.gene_reaction.indptr[i+1] - net.gene_reaction.indptr[i])
        for i, g in enumerate(net.genes) if g in gene_lookup
    }
    rows = {}
    hashes = {}
    for panel in contract["metabolism_development_panels"]:
        notes, hashes[panel] = assay_annotations(release, panel)
        with np.load(release / "sparse" / f"{panel}.axes.npz", allow_pickle=False) as archive:
            axis = archive["targets"].astype(str)
        rows[panel] = []
        for record in audit["studies"][panel]["targets"]:
            idx = record["feature_index"]
            raw = notes.get(axis[idx], {})
            parent, evidence, decision = resolve(raw, record["identity"], xrefs, names)
            direct = parent_reactions[parent] if parent else set()
            neighbors = {parent_of[i] for i in for_species[:, sorted(direct)].nonzero()[0]} - {parent}
            reaction_neighbors = direct | set().union(*(parent_reactions[p] for p in neighbors
                                                       if len(parent_reactions[p]) <= DEGREE_LIMIT))
            modules = set(pathways[:, sorted(direct)].nonzero()[0])
            pathway_reactions = direct | set(net.module_reaction[sorted(modules)].indices)
            gpr = genes_for(net, direct, gene_lookup)
            rows[panel].append({
                "target": int(idx), "original_identifier": axis[idx],
                "original_name": raw.get("original_name") or raw.get("source_feature"),
                "standardized_name": raw.get("Standardized.name"),
                "formula": raw.get("Formula"), "annotation_tier": record["identity"],
                "imputation_status": record["imputation_status"],
                "original_identifiers": {f:raw[f] for fields in FIELDS.values() for f in fields if raw.get(f)},
                "parent": parent, "evidence": evidence, "decision": decision,
                "confidence": ("identifier" if decision == "exact source xref" else
                               "name_formula" if parent else "unmapped"),
                "strict_endpoint": record["verified_metabolite_endpoint"],
                "original_mapped": record["gpr_neighbor_genes"] >= 2,
                "strict_biological_mapping": bool(record["verified_metabolite_endpoint"] and len(gpr) >= 2),
                "species": parents[parent] if parent else [],
                "canonical_xrefs": {field: sorted({metabolites[s][field] for s in parents[parent]
                                                   if metabolites[s].get(field)})
                                    for field in XREFS.values()} if parent else {},
                "compartment_resolution": "source unresolved; all model copies for resolved compound" if parent else None,
                "reactions": sorted(net.reactions[i] for i in direct),
                "direct": sorted(gpr),
                "reaction": sorted(genes_for(net, reaction_neighbors, gene_lookup)[:NEIGHBOR_GENE_LIMIT]),
                "pathway": sorted(genes_for(net, pathway_reactions, gene_lookup)[:NEIGHBOR_GENE_LIMIT]),
            })
    result = {
        "scope_sha256": file_digest(scope / "contract.json"),
        "source_sha256": file_digest(Path(__file__)), "quality_source_sha256": file_digest(quality),
        "graph_physical_sha256": net.physical_sha256, "registry_sha256": file_digest(registry),
        "gene_axis": genes, "gene_degree": gene_degree, "assay_annotation_sha256": hashes,
        "rule": {"minimum_direct_genes": 2, "network_degree_cap": DEGREE_LIMIT,
                 "neighbor_gene_cap": NEIGHBOR_GENE_LIMIT, "target_labels_used_to_resolve_identity": False},
        "panels": rows,
    }
    out.mkdir(parents=True, exist_ok=True)
    json_write(out / "mapping.json", result)
    with (out / "mapping.tsv").open("w", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(["panel", "target_index", "original_identifier", "original_name", "canonical_human_gem",
                         "confidence", "evidence", "compatible_species", "direct_reactions", "direct_genes",
                         "strict_biological_mapping", "imputation", "decision"])
        for panel, data in rows.items():
            for r in data:
                writer.writerow([panel, r["target"], r["original_identifier"], r["original_name"],
                                 r["parent"], r["confidence"], json.dumps(r["evidence"]),
                                 ";".join(r["species"]), ";".join(r["reactions"]),
                                 ";".join(genes[g] for g in r["direct"]),
                                 r["strict_biological_mapping"], r["imputation_status"], r["decision"]])
    print({p: (len(v), sum(bool(r["parent"]) for r in v), sum(len(r["direct"]) >= 2 for r in v),
               sum(r["strict_biological_mapping"] for r in v)) for p, v in rows.items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("release", "scope", "gem", "quality", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    build(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
