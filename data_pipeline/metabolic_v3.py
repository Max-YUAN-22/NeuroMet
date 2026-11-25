"""UnitedMet pairing and stable registries for the metabolism benchmark."""
import csv
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from data_pipeline.human_gem import export_matrix, load_network, stable_gene
from metacompass.unitedmet_reference import MET_FILES, STUDIES, sha256

CASE = re.compile(r"^(C3[NL]-[0-9]{5})(?:$|[-_.])", re.I)
CCLE_GENE = re.compile(r"^(.*) \((\d+)\)$")


def case_id(value):
    hit = CASE.match(value)
    return hit[1].upper() if hit else value


def stable_id(prefix, value):
    return prefix + ":" + hashlib.sha256(value.encode()).hexdigest()[:20]


def json_file(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def read_matrix(path, *, rna=False, gene_axis=False):
    """Reject duplicate specimens and quarantine ambiguous feature columns."""
    with path.open(newline="", encoding="utf-8-sig") as f:
        header = next(csv.reader(f))
    frame = pd.read_csv(path, index_col=0, dtype={header[0]: str} if header[0] else None)
    if not frame.index.is_unique or frame.index.hasnans:
        raise ValueError(f"Duplicate or missing row identities in {path.name}")
    frame.index = frame.index.map(str)
    frame.columns = header[1:]
    if gene_axis:
        frame = frame.T
    if rna:
        frame.columns = [stable_gene(k) for k in frame.columns]
    ambiguous = frame.columns[frame.columns.duplicated(keep=False)].unique().tolist()
    frame = frame.loc[:, ~frame.columns.isin(ambiguous)].astype(np.float32)
    matrix = frame.to_numpy()
    if np.isinf(matrix).any() or (rna and (matrix[np.isfinite(matrix)] < 0).any()):
        raise ValueError(f"Invalid assay values in {path.name}")
    return frame, sorted(ambiguous)


def align(mapping, rna, met):
    if mapping[["RNAID", "MetabID"]].isna().any().any():
        raise ValueError("Missing paired identifiers")
    for key, table in (("RNAID", rna), ("MetabID", met)):
        ids = mapping[key]
        if ids.duplicated().any() or not set(ids) <= set(table.index):
            raise ValueError(f"Missing or reused {key} in author pairing")
    return (rna.loc[mapping["RNAID"]], met.loc[mapping["MetabID"]])


def eligible_tumor(mapping):
    return mapping.TN.eq("Tumor") & (
        mapping.Histology.eq("Clear Cell") |
        (mapping.sub_dir.isin(("CPTAC", "CPTAC_val")) & mapping.Histology.isna())
    )


def chemical_key(text):
    return " ".join(str(text).casefold().split())


def canonical_field(text, pattern):
    return {x for x in re.split(r"[;,|\s]+", str(text).strip()) if re.fullmatch(pattern, x)}


def harmonize_met(name, gem_species, exact_names, references=None, xrefs=None):
    # Chemical IDs may map to multiple compartments. They must agree on the parent chemical identity.
    refs = references or {}
    support = []
    for kind, values in refs.items():
        for value in values:
            candidates = xrefs.get((kind, value), set())
            if candidates:
                support.append(candidates)
    matched = set.intersection(*support) if support else set(exact_names.get(chemical_key(name), set()))
    ids = sorted(matched)
    if len(ids) != 1:
        return {"status": "ambiguous" if len(ids) > 1 or support else "unmapped",
                "candidates": ids, "supplied_ids": {k: sorted(v) for k, v in refs.items()}}
    rows = gem_species[ids[0]]
    return {"status": "matched_identifier" if support else "matched_exact_name", "gem_parent": ids[0],
            "gem_species": sorted(z[0] for z in rows),
            "identifiers": {k: sorted(set().union(*(xref_terms(z[1].get(k, ""), k) for z in rows)))
                            for k in XREF}}


XREF = {"metKEGGID": r"C\d{5}", "metHMDBID": r"HMDB\d{5,7}", "metChEBIID": r"CHEBI:\d+",
        "InChIKey": r"[A-Z]{14}-[A-Z]{10}-[A-Z]"}


def xref_terms(value, kind):
    values = canonical_field(value, XREF[kind])
    if kind == "metHMDBID":
        return {"HMDB" + x[4:].zfill(7) for x in values}
    return values


def chemical_indexes(network):
    names, parents, references = defaultdict(set), defaultdict(list), defaultdict(set)
    for key, row in network["metabolites"].items():
        parent = row["metsNoComp"]
        names[chemical_key(row["name"])].add(parent)
        parents[parent].append((key, row))
        for kind in XREF:
            for value in xref_terms(row.get(kind, ""), kind):
                references[kind, value].add(parent)
    return parents, names, references


def gene_index(network):
    candidates = defaultdict(set)
    for ens, annot in network["genes"].items():
        candidates[stable_gene(ens)].add(ens)
        for symbol in annot["geneSymbols"].split(";"):
            if symbol.strip():
                candidates[stable_gene(symbol)].add(ens)
    return candidates


def assemble_unitedmet(source, mapping_path, network, output):
    mapping = pd.read_csv(mapping_path, dtype=str)
    rows, rna_parts, met_parts, inventory = [], [], [], []
    coverage, sources = {}, {"MasterMapping_ccRCC.csv": sha256(mapping_path)}
    for study, name in zip(STUDIES, MET_FILES, strict=True):
        rna_path, met_path = source / f"matched_tpm_{study}.csv", source / name
        rna, duplicate_rna = read_matrix(rna_path, rna=True)
        met, duplicate_met = read_matrix(met_path)
        pairs = mapping[mapping.sub_dir.eq(study)].copy()
        x, y = align(pairs, rna, met)
        pairs["sample_id"] = [stable_id("unitedmet", f"{study}/{m}") for m in pairs.MetabID]
        pairs["case"] = [case_id(r) if CASE.match(r) else m for r, m in zip(pairs.RNAID, pairs.MetabID, strict=True)]
        pairs["patient_link"] = np.where(pairs.RNAID.str.match(CASE), "documented_CPTAC_case_prefix", "specimen_accession")
        pairs["study"] = study
        pairs["cancer"] = np.where(pairs.Histology.notna(), pairs.Histology, "ccRCC source cohort")
        pairs["tissue"] = pairs.TN
        pairs["cell_line"] = False
        pairs["primary_eligible"] = eligible_tumor(pairs)
        pairs["rna_unit"] = "TPM"
        pairs["metabolite_unit"] = "study_relative_signal"
        pairs["platform"] = "mass spectrometry"
        pairs["source_metadata"] = pairs.Identifier
        rows.append(pairs)
        x.index = y.index = pairs["sample_id"]
        rna_parts.append(x)
        met_parts.append(y)
        y_obs = y.notna()
        y_primary = y.loc[pairs.loc[pairs.primary_eligible, "sample_id"]]
        inventory.append({
            "study": study, "rna_samples": len(rna), "metabolomics_samples": len(met), "paired": len(pairs),
            "known_case_or_specimen_ids": int(pairs.case.nunique()),
            "primary_tumors": int(pairs.primary_eligible.sum()), "normal": int(pairs.TN.eq("Normal").sum()),
            "rna_features": rna.shape[1], "observed_genes": int(x.notna().any().sum()),
            "metabolite_features": y.shape[1], "observed_metabolites": int(y_obs.any().sum()),
            "primary_observed_metabolites": int(y_primary.notna().any().sum()),
            "rna_missing_fraction": float(x.isna().to_numpy().mean()),
            "metabolite_missing_fraction": float((~y_obs).to_numpy().mean()),
            "duplicate_rna_features_quarantined": len(duplicate_rna),
            "duplicate_metabolite_features_quarantined": len(duplicate_met),
            "relative_unit": "study_relative_signal",
        })
        coverage[study] = {"rna_ambiguous": duplicate_rna, "metabolite_ambiguous": duplicate_met}
        sources.update({p.name: sha256(p) for p in (rna_path, met_path)})
    samples = pd.concat(rows, ignore_index=True)
    if not samples.sample_id.is_unique:
        raise ValueError("Stable sample IDs collide")
    overlap_genes = sorted(set.intersection(*(set(x.columns) for x in rna_parts)))
    profiles = pd.concat([x.loc[:, overlap_genes] for x in rna_parts])
    samples["profile"] = [hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
                          for x in profiles.to_numpy(dtype=np.float32)]
    # A primary eligible sample takes precedence over other tissues from the same donor.
    priority = samples.sort_values("primary_eligible", ascending=False, kind="stable")
    samples.loc[:, "model_keep"] = priority.primary_eligible & ~priority.duplicated("case") & ~priority.duplicated("profile")
    genes = sorted(set().union(*(set(x.columns) for x in rna_parts)))
    compounds = sorted(set().union(*(set(y.columns) for y in met_parts)))
    x_union = np.concatenate([x.reindex(columns=genes).to_numpy(np.float32) for x in rna_parts])
    # Native intensities live in separate arrays with source-specific missingness.
    gene_map = gene_index(network)
    parents, names, refs = chemical_indexes(network)
    gene_registry = []
    for i, ident in enumerate(genes):
        matches = sorted(gene_map.get(ident, ()))
        gene_registry.append({"gene": ident, "gene_index": i, "gem_ensembl": matches[0] if len(matches)==1 else "",
                              "mapping": "unique" if len(matches)==1 else "ambiguous" if matches else "unmapped"})
    met_registry = [{"id": stable_id("met", name), "author_name": name,
                     **harmonize_met(name, parents, names, xrefs=refs)}
                    for name in compounds]
    for table, y in zip(inventory, met_parts, strict=True):
        study = table["study"]
        table["deduplicated_primary_tumors"] = int(samples.loc[samples.study.eq(study), "model_keep"].sum())
        table["gem_genes_unique"] = int(sum(len(gene_map.get(g, ()))==1 for g in
                                            rna_parts[STUDIES.index(study)].columns))
        name_set = set(y.columns)
        table["gem_metabolites_unique"] = int(sum(r["status"].startswith("matched") and r["author_name"] in name_set
                                                  for r in met_registry))
    names_overlap = {a: {b: len(set(met_parts[i].columns) & set(met_parts[j].columns))
                         for j, b in enumerate(STUDIES)}
                     for i, a in enumerate(STUDIES)}
    for study, y in zip(STUDIES, met_parts, strict=True):
        snap = y.reindex(columns=compounds).to_numpy(np.float32)
        np.savez_compressed(output / f"met_{study}.npz", y=snap, observed=np.isfinite(snap))
    np.save(output / "rna_tpm.npy", x_union)
    samples[["sample_id","RNAID","MetabID","case","profile","study","cancer","tissue","cell_line",
             "rna_unit","metabolite_unit","platform","source_metadata","patient_link",
             "primary_eligible","model_keep"]].to_csv(output / "sample_registry.local.csv", index=False)
    pd.DataFrame(gene_registry).to_csv(output / "gene_registry.csv", index=False)
    json_file(output / "metabolite_registry.json", met_registry)
    report = {"studies": inventory, "pair_count": len(samples), "primary_pair_count": int(samples.model_keep.sum()),
              "cross_study_case_matches": int(samples.groupby("case").study.nunique().gt(1).sum()),
              "cross_study_exact_rna_profiles": int(samples.groupby("profile").study.nunique().gt(1).sum()),
              "rna_union_genes": len(genes), "rna_common_gene_headers": len(overlap_genes),
              "metabolite_union": len(compounds), "all_study_metabolite_header_overlap":
              len(set.intersection(*(set(y.columns) for y in met_parts))),
              "metabolite_header_overlap": names_overlap, "feature_quarantine": coverage, "source_sha256": sources}
    return report


def prepare(source, author, output):
    output.mkdir(parents=True, exist_ok=False)
    gem = source / "human-gem"
    network = load_network(gem)
    axes = export_matrix(network, output)
    json_file(output / "network_axes.json", axes)
    json_file(output / "network_registry.json", network)
    info = assemble_unitedmet(source / "unitedmet", author / "data/MasterMapping_ccRCC.csv", network, output)
    info["human_gem"] = {"version": "2.1.1", "reactions": len(axes["reactions"]), "species": len(axes["species"]),
                         "genes": len(network["genes"]), "compartments": len(network["compartments"]),
                         "gpr_reactions": sum(v["gpr"] is not None for v in network["reactions"].values()),
                         "reversible_reactions": sum(v["reversible"] for v in network["reactions"].values()),
                         "stoichiometry_nnz": axes["matrix_nnz"],
                         "source_sha256": {p.name: sha256(p) for p in gem.iterdir() if p.is_file()}}
    json_file(output / "inventory.json", info)
    print(json.dumps({k: info[k] for k in ("pair_count","primary_pair_count","rna_common_gene_headers",
                                           "metabolite_union","human_gem")}), flush=True)
