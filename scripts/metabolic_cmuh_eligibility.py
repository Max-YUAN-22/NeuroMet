"""Screen CMUH accessions and lipid metadata before cross-cohort outcome access."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import re

import numpy as np

from data_pipeline.download import file_digest
from scripts.metabolic_cmuh_audit import CROSSWALK_SHA256, RNA_SOURCES


PREBULK_SHA256 = "c326b75b824c86cf24e0b46f473a67bbc5ef4f3699bacd92aa2a9c9762abd492"
PDC_ONTOLOGY_SHA256 = "994cd06f955469a9778f32bc1ed2b21b75ead51239e3aaca6b57034d745093dd"
PREBULK_ROWS = 581503
KNOWN = "reliable_compound_or_lipid_identity"
LIPID_PANELS = ("PDC000741_Negative", "PDC000741_Positive")
ANNOTATION_FIELDS = {"study_id", "analysis_id", "analysis_summary", "metabolite_name", "refmet_name", "refmet_id"}
# Reported by lipid class in the CMUH paper, doi:10.1186/s12929-025-01178-y.
CMUH_IONS = {"CE": "[M+NH4]+", "TG": "[M+NH4]+", "CL": "[M-H]-", "LPE": "[M-H]-", "LPC": "acetate anion"}


def prebulk_overlap(sample_map, series, samples):
    """Compare aliases and original-paper PreBULK splits to the candidate roster."""
    with sample_map.open(newline="") as stream:
        registered = set()
        splits, series_hits, sample_hits = Counter(), Counter(), Counter()
        for index, row in enumerate(csv.DictReader(stream)):
            geo = row["geo_accession"]
            split = row["split"]
            if (int(row["prebulk_row"]) != index or geo in registered or not re.fullmatch(r"GSM\d+", geo)
                    or split not in ("train", "test") or not row["series_id"]):
                raise ValueError("Invalid accession or row in the original PreBULK map")
            registered.add(geo)
            splits[split] += 1
            if series.intersection(re.findall(r"GSE\d+", row["series_id"])):
                series_hits[split] += 1
            if {geo, row["sample"]} & samples:
                sample_hits[split] += 1
    return {"rows_by_split": dict(splits), "series_hits_by_split": {k: series_hits[k] for k in splits},
            "sample_hits_by_split": {k: sample_hits[k] for k in splits}}


def workbench_annotations(path):
    annotations = list(json.loads(path.read_text()).values())
    if (len(annotations) != 2324 or any(set(row) != ANNOTATION_FIELDS or row["study_id"] != "ST005107"
                                      or row["analysis_id"] != "AN008693" for row in annotations)):
        raise ValueError("Expected the ST005107 feature-annotation response")
    names = {row["metabolite_name"] for row in annotations}
    ids = Counter(row["refmet_id"] for row in annotations if row["refmet_id"])
    if len(names) != len(annotations) or "" in names or any(not re.fullmatch(r"RM\d+", value) for value in ids):
        raise ValueError("Invalid feature names or RefMet accessions")
    resolved = [row for row in annotations if row["refmet_id"] and row["refmet_name"]]
    report = {"features": len(annotations), "features_with_refmet_id": sum(ids.values()),
              "unique_refmet_ids": len(ids), "ambiguous_refmet_ids": sum(count > 1 for count in ids.values()),
              "reported_unordered_chains_mapped_to_slash": sum(
                  "_" in row["metabolite_name"] and "/" in row["refmet_name"] for row in annotations)}
    return report, names, resolved


def pdc_ontology_overlap(path, submitted, annotations):
    """Count literal name candidates across source-wide catalogs, without releasing endpoint IDs."""
    with path.open(newline="") as stream:
        ontology = list(csv.DictReader(stream))
    if (len(ontology) != 919 or len({row["Unique_name"] for row in ontology}) != len(ontology)
            or any(not row["Unique_name"] or not row["Lipid_name"] for row in ontology)):
        raise ValueError("Unexpected PDC000741 source lipid ontology")
    names = Counter(row["Lipid_name"] for row in ontology)
    refmet = Counter(row["refmet_name"] for row in annotations)
    refmet_overlap = names.keys() & refmet.keys()
    report = {"source_features": len(ontology), "distinct_source_names": len(names),
              "literal_submitted_name_overlap": len(names.keys() & submitted),
              "literal_refmet_name_overlap": len(refmet_overlap),
              "one_to_one_literal_refmet_names": sum(names[name] == refmet[name] == 1 for name in refmet_overlap)}
    return report, {row["Lipid_name"]: row for row in ontology if names[row["Lipid_name"]] == 1}


def archived_lipid_axes(archive_path, target_path):
    archive, annotations = (json.loads(p.read_text()) for p in (archive_path, target_path))
    if archive["scope_sha256"] != annotations["scope_sha256"]:
        raise ValueError("Published target audit differs from the archived evaluation scope")
    panels = {}
    for name in LIPID_PANELS:
        targets = annotations["studies"][name]["targets"]
        if (name not in archive["panels"] or len(targets) != 128
                or len({row["feature_index"] for row in targets}) != len(targets)
                or any(row["assay"] != "lipid" for row in targets)):
            raise ValueError("Published target audit does not cover the expected lipid coordinates")
        panels[name] = {"coordinates": len(targets), "identity_categories": dict(Counter(row["identity"] for row in targets)),
                        "reliable_with_exact_identifier": sum(row["identity"] == KNOWN and bool(
                            row.get("exact_shared_identifier")) for row in targets),
                        "reliable_with_name_and_formula": sum(row["identity"] == KNOWN and bool(
                            row.get("name_formula_candidate")) for row in targets)}
    return {"archived_scope_sha256": archive["scope_sha256"], "panels": panels}


def coordinate_candidates(mapping, protocol, quality, audited_scope, ontology, annotations, refmet_details):
    mapping_hash = file_digest(mapping)
    data, run, targets, details = (json.loads(p.read_text()) for p in (mapping, protocol, quality, refmet_details))
    if (run["mapping_sha256"] != mapping_hash or audited_scope != data["scope_sha256"]
            or audited_scope != run["scope_sha256"] or data["quality_source_sha256"] != file_digest(quality)
            or data["rule"]["target_labels_used_to_resolve_identity"]):
        raise ValueError("The published coordinate map differs from its run and scope receipts")

    counts = Counter(row["refmet_name"] for row in annotations)
    unique = {row["refmet_name"]: row for row in annotations if counts[row["refmet_name"]] == 1}
    candidates = []
    for panel in LIPID_PANELS:
        axis = data["panels"][panel]
        expected = [row["feature_index"] for row in targets["studies"][panel]["targets"]]
        if [row["target"] for row in axis] != expected:
            raise ValueError(f"The published target order differs for {panel}")
        for row in axis:
            name = row["original_name"]
            if name not in ontology or name not in unique:
                continue
            source = ontology[name]["Unique_name"]
            cmuh = unique[name]
            submitted = cmuh["metabolite_name"]
            # Admit only explicit composition shorthand, with the documented TAG/TG spelling difference.
            standardized = submitted.replace("TAG ", "TG ", 1) if submitted.startswith("TAG ") else submitted
            ref = details.get(name, {})
            formula_agrees = bool(row["formula"]) and ref.get("name") == name and ref.get("formula") == row["formula"]
            positive_adduct = source.endswith("+")
            negative_adduct = source.endswith("-")
            cmuh_adduct = CMUH_IONS.get(name.split(" ", 1)[0])
            candidates.append({"panel": panel, "target_index": row["target"], "original_id": row["original_identifier"],
                               "name": name, "formula": row["formula"], "pdc_feature": source,
                               "cmuh_submitted_name": submitted, "refmet_id": cmuh["refmet_id"],
                               "cmuh_reported_adduct": cmuh_adduct,
                               "formula_agrees": formula_agrees,
                               "submitted_composition_agrees": standardized == name + ";0",
                               "ontology_polarity_agrees": (positive_adduct if panel.endswith("Positive") else negative_adduct),
                               "same_reported_adduct": cmuh_adduct is not None and source.endswith(cmuh_adduct)})
    concordant = [row for row in candidates if row["formula_agrees"] and row["submitted_composition_agrees"]
                  and row["ontology_polarity_agrees"]]
    return {"records": candidates, "coordinates_with_name_overlap": len(candidates),
            "unique_names_with_overlap": len({row["name"] for row in candidates}),
            "coordinates_with_name_and_formula_agreement": sum(row["formula_agrees"] for row in candidates),
            "coordinates_with_composition_formula_and_polarity_agreement": len(concordant),
            "concordant_refmet_ids": sorted({row["refmet_id"] for row in concordant}),
            "same_reported_adduct_refmet_ids": sorted(row["refmet_id"] for row in concordant if row["same_reported_adduct"])}


def query_axis_coverage(mapping, rna):
    fit_axis = json.loads(mapping.read_text())["gene_axis"]
    with np.load(rna, allow_pickle=False) as pack:
        axis = pack["gene"]
    if len(fit_axis) != len(set(fit_axis)) or axis.ndim != 1 or len(axis) != len(set(axis)):
        raise ValueError("RNA gene axes must be unique")
    missing = sorted(set(fit_axis) - set(axis))
    return {"v12_genes": len(fit_axis), "cmuh_genes": len(axis), "matched": len(fit_axis) - len(missing),
            "missing_v12_genes": missing}


def audit(crosswalk, sample_map, annotations, archive, targets, pdc_ontology, mapping, protocol, refmet, rna):
    sources = {name: file_digest(path) for name, path in {
        "cmuh_crosswalk": crosswalk, "prebulk_sample_map": sample_map, "workbench_annotations": annotations,
        "original_kernel_archive": archive, "published_target_audit": targets, "pdc741_ontology": pdc_ontology,
        "published_mapping": mapping, "published_protocol": protocol, "refmet_compound_details": refmet,
        "cmuh_rna": rna}.items()}
    for key, expected in (("cmuh_crosswalk", CROSSWALK_SHA256), ("prebulk_sample_map", PREBULK_SHA256),
                          ("pdc741_ontology", PDC_ONTOLOGY_SHA256)):
        if sources[key] != expected:
            raise ValueError(f"{key} differs from the audited public input")

    series = {spec[1] for spec in RNA_SOURCES.values()}
    with crosswalk.open(newline="") as stream:
        rna_records = [row for row in csv.DictReader(stream) if row["has_transcriptome"] == "Y"]
    samples = {row["transcriptome_gsm"] for row in rna_records}
    if len(samples) != len(rna_records) or any(not re.fullmatch(r"GSM\d+", value) for value in samples):
        raise ValueError("Expected unique CMUH RNA accessions")
    overlap = prebulk_overlap(sample_map, series, samples)
    if sum(overlap["rows_by_split"].values()) != PREBULK_ROWS:
        raise ValueError("Incomplete original-paper PreBULK map")

    lipid_report, submitted, resolved = workbench_annotations(annotations)
    ontology_report, ontology = pdc_ontology_overlap(pdc_ontology, submitted, resolved)
    archived = archived_lipid_axes(archive, targets)
    return {"inputs_sha256": sources, "candidate_geo_series": sorted(series), "candidate_geo_samples": len(samples),
            "original_paper_prebulk": overlap, "latest_checkpoint_pretraining_exclusion_verified": False,
            "workbench_lipid_annotations": lipid_report, "archived_lipid_annotations": archived,
            "pdc741_source_lipid_ontology": ontology_report,
            "frozen_lipid_coordinate_candidates": coordinate_candidates(
                mapping, protocol, targets, archived["archived_scope_sha256"], ontology, resolved, refmet),
            "query_axis_coverage": query_axis_coverage(mapping, rna), "assay_values_accessed": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("crosswalk", "sample-map", "annotations", "archive", "targets", "pdc-ontology",
                "mapping", "protocol", "refmet", "rna", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = vars(parser.parse_args())
    out = args.pop("out")
    if out.exists():
        raise FileExistsError(out)
    report = audit(**args)
    with out.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
