"""Trace the archived SKCM fitting panels to public, outcome-free source metadata."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
import struct

import numpy as np

from data_pipeline.download import file_digest
from metacompass.expanded_cptac import biological, gdc_rna_rows, specimen_key
from metacompass.expanded_registry import key as donor_key
from metacompass.metabolic_v12_input_audit import EVIDENCE, evidence, read_json
from metacompass.v8_optimization import internal_donor_mask


STUDIES = ("PDC000739", "PDC000740", "PDC000741")
METABOLITE_PANELS = {
    "PDC000739_RP_Negative": "RP_neg",
    "PDC000739_RP_Positive": "RP_pos",
    "PDC000740_HILIC_Negative": "HIL_neg",
    "PDC000740_HILIC_Positive": "HIL_pos",
}
LIPID_PANELS = ("PDC000741_Negative", "PDC000741_Positive")
BASELINE_WORKBOOKS = ("mela_metabs_log2.xlsx", "mela_lipids_log2_sum.xlsx")
ARCHIVE_ID = "d4659d00-ae1d-11f1-b328-0a200668d9ef"


def public_specimens(path, accession):
    data = read_json(path)
    study, = data["study"]
    if study["pdc_study_id"] != accession:
        raise ValueError(f"PDC accession differs for {path.name}")
    specimens = data["biospecimenPerStudy"]
    by_aliquot = {row["aliquot_id"]: row for row in specimens}
    if len(by_aliquot) != len(specimens) or len({row["case_id"] for row in specimens}) != study["cases_count"]:
        raise ValueError(f"Incomplete or repeated PDC biospecimen metadata for {accession}")
    design = data["studyExperimentalDesign"]
    runs = {row["study_run_metadata_id"] for row in design}
    analytes = Counter()
    for run in design:
        aliquot, = run["label_free"]
        row = by_aliquot.get(aliquot["aliquot_id"])
        if row is None or row["aliquot_submitter_id"] != aliquot["aliquot_submitter_id"]:
            raise ValueError(f"PDC assay runs do not reproduce the aliquot metadata for {accession}")
        analytes[aliquot["aliquot_id"]] += 1
    if len(runs) != len(design) or any(analytes[key] != 2 for key in by_aliquot):
        raise ValueError(f"Unexpected PDC run coverage for {accession}")
    keys = {specimen_key(row) for row in specimens if biological(row)}
    return keys, specimens, {"study_version_uuid": study["study_id"], "assay_runs": len(runs),
                             "pdc_aliquots": len(specimens), "unambiguous_specimen_keys": len(keys)}


def sample_trace(folder):
    sources = {acc: public_specimens(folder / f"{acc}.json", acc) for acc in STUDIES}
    pdc_rows = sources["PDC000741"][1]
    roster = read_json(folder / "PDC000741-case-metadata.json")
    published = {(case["case_id"], sample["sample_id"], aliquot["aliquot_id"])
                 for case in roster for sample in case["samples"] for aliquot in sample["aliquots"]}
    if published != {(r["case_id"], r["sample_id"], r["aliquot_id"]) for r in pdc_rows}:
        raise ValueError("PDC case and aliquot interfaces disagree")
    hits = read_json(folder / "gdc_files.json")
    if not hits or len({r["file_id"] for r in hits}) != len(hits) or any(
            r["access"] != "open" or r["analysis"]["workflow_type"] != "STAR - Counts"
            or not re.fullmatch(r"[0-9a-f]{32}", r["md5sum"]) for r in hits):
        raise ValueError("GDC metadata do not describe distinct open STAR quantifications")
    rows, unresolved = gdc_rna_rows(hits)
    files_by_specimen = defaultdict(list)
    for row in rows:
        files_by_specimen[specimen_key(row)].append(row)
    candidates = {}
    reports = {}
    for acc, (keys, _, report) in sources.items():
        selected = {key: files_by_specimen[key][0] for key in keys if len(files_by_specimen[key]) == 1}
        candidates[acc] = {(key, value["gdc_file_id"]) for key, value in selected.items()}
        reports[acc] = {**report, "unique_gdc_file_joins": len(selected),
                        "specimen_keys_without_gdc_join": sum(not files_by_specimen[key] for key in keys),
                        "specimen_keys_with_multiple_gdc_files": sum(len(files_by_specimen[key]) > 1 for key in keys),
                        "gdc_project_and_sample_type": dict(Counter(
                            f'{value["gdc_project"]} / {value["gdc_sample_type"]}' for value in selected.values()
                        ))}
    common = set.intersection(*candidates.values())
    donors = sorted({case for (case, _), _ in common})
    donor_hashes = np.asarray([donor_key(f"tumor/{case}") for case in donors])
    # The fresh-donor rule is the fallback in expanded_corpus. The frozen
    # release can override it with original assignments and protected donors.
    outer = np.array([int(digest[:2], 16) < 51 for digest in donor_hashes], dtype=bool)
    inner = internal_donor_mask(donor_hashes, outer) if donors else outer
    roles = {"fitting": int((~(outer | inner)).sum()), "inner_validation": int(inner.sum()),
             "outer_development": int(outer.sum())}
    return {
        "studies": reports,
        "common_specimen_file_joins": len(common),
        "common_distinct_donors": len(donors),
        "gdc_public_files": len(hits),
        "gdc_files_with_resolved_specimen": len(rows),
        "gdc_files_with_unresolved_specimen": len(unresolved),
        "pdc_cases_audited_through_second_interface": len(roster),
        "pdc_linked_gdc_sample_uuids": sum(bool(sample["gdc_sample_id"]) for row in roster for sample in row["samples"]),
        "join_key": "case submitter ID and sample submitter ID; GDC associated-entity match",
        "candidate_fresh_donor_partition": roles,
        "archived_fit_membership_verified": False,
    }


def source_catalogs(folder):
    source = read_json(folder / "pdc-source-ontologies.json")
    index = read_json(folder / "pdc741-supplement-members.json")
    if source["file_id"] != ARCHIVE_ID or index["file_id"] != ARCHIVE_ID:
        raise ValueError("Wrong PDC supplementary archive")
    entries = {entry["name"]: entry for entry in index["members"] if entry["length"] > 0}
    catalogs = {}
    for filename in ("metabolite_ontologies.csv", "lipid_ontologies.csv"):
        receipt = source["members"][filename]
        path = folder / filename
        if file_digest(path) != receipt["sha256"] or entries[receipt["path"]]["crc32"] != receipt["crc32"]:
            raise ValueError(f"PDC annotation member differs from source receipt: {filename}")
        with path.open(newline="") as stream:
            records = list(csv.DictReader(stream))
        names = {r["Unique_name"] for r in records}
        if len(names) != len(records) or "" in names:
            raise ValueError(f"Repeated or missing feature IDs in {filename}")
        catalogs[filename] = records
    workbooks = {Path(entry["name"]).name: entry for entry in entries.values()
                 if Path(entry["name"]).name in BASELINE_WORKBOOKS}
    if set(workbooks) != set(BASELINE_WORKBOOKS):
        raise ValueError("Archived SKCM baseline workbooks are absent from the PDC directory")
    validation = [name for name in entries if "/Validation_cohort/" in name]
    return catalogs, {
        "archive": source["archive"], "file_id": ARCHIVE_ID, "baseline_workbook_entries": workbooks,
        "validation_expression_entries": sorted(name for name in validation if "/gene_expression/" in name),
        "validation_metabolomics_entries": sorted(name for name in validation if "/Metabolomics/" in name),
    }


def axis_trace(catalogs):
    mapping_path = EVIDENCE / "published-benchmark/mapping.json"
    protocol = read_json(EVIDENCE / "published-benchmark/run-protocol.json")
    mapping = read_json(mapping_path)
    _, archive, _ = evidence()
    core = read_json(EVIDENCE.parent / "expanded-corpus-v12/release_core.json")["metabolic_v12"]["panels"]
    v1 = read_json(EVIDENCE.parent / "expanded-corpus-v1/release_summary.json")["core"]["new_panels"]
    if (file_digest(mapping_path) != protocol["mapping_sha256"] or mapping["scope_sha256"] != archive["scope_sha256"]
            or protocol["prepared_split_sha256"] != archive["split_sha256"]):
        raise ValueError("Published mapping differs from the original run receipts")
    metabolites = catalogs["metabolite_ontologies.csv"]
    lipids = catalogs["lipid_ontologies.csv"]
    lipid_names = Counter(row["Lipid_name"] for row in lipids)
    lipid_ids = {row["Unique_name"] for row in lipids}
    panels = {}
    for name in (*METABOLITE_PANELS, *LIPID_PANELS):
        targets = mapping["panels"][name]
        positions = [row["target"] for row in targets]
        order = hashlib.sha256(struct.pack(f"<{len(positions)}q", *positions)).hexdigest()
        if order != archive["panels"][name]["probe_sha256"] or len(positions) != archive["probe_budget"]:
            raise ValueError(f"Public mapping differs from the frozen target order for {name}")
        names = [row["original_name"] for row in targets]
        panel = {"coordinates": len(positions), "target_order_sha256": order,
                 "archived_paired_profiles": core[name]["paired_profiles"],
                 "archived_fitting_profiles": archive["panels"][name]["fit_profiles"],
                 "archived_v1_partition_donors": {role: data["donors"] for role, data in v1[name]["splits"].items()}}
        if name in METABOLITE_PANELS:
            same_method = Counter(r["Metabolite_name"] for r in metabolites if r["Dataset"] == METABOLITE_PANELS[name])
            panel["source_annotation_rows"] = sum(same_method.values())
            panel["literal_name_matches"] = sum(same_method[target] > 0 for target in names)
            panel["literal_name_matches_with_multiple_features"] = sum(same_method[target] > 1 for target in names)
        else:
            panel["catalog_literal_name_matches"] = sum(target in lipid_names for target in names)
            panel["catalog_literal_feature_id_matches"] = sum(target in lipid_ids for target in names)
            panel["catalog_literal_matches_name_or_id"] = sum(target in lipid_names or target in lipid_ids for target in names)
        panels[name] = panel
    annotations = Counter()
    for row in lipids:
        ion = re.search(r"\[M[^\]]*\]([+-])", row["Unique_name"])
        annotations[ion[1] if ion else "not_encoded"] += 1
    return {"scope_sha256": archive["scope_sha256"], "panels": panels,
            "lipid_catalog_rows": len(lipids), "lipid_catalog_adduct_sign_annotations": dict(annotations)}


def audit(folder):
    catalogs, source = source_catalogs(folder)
    files = (*[f"{acc}.json" for acc in STUDIES], "gdc_files.json", "PDC000741-case-metadata.json",
             "pdc741-supplement-members.json", "pdc-source-ontologies.json", *catalogs)
    samples, axis = sample_trace(folder), axis_trace(catalogs)
    roles = samples["candidate_fresh_donor_partition"]
    samples["partition_counts_match_v1_and_archived_v12_fit_counts"] = all(
        roles == panel["archived_v1_partition_donors"] and roles["fitting"] == panel["archived_fitting_profiles"]
        for panel in axis["panels"].values()
    )
    return {"specimen_trace": samples, "supplement": source, "target_axis_trace": axis,
            "assay_and_rna_arrays_decoded": False,
            "inputs_sha256": {name: file_digest(folder / name) for name in files}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = audit(args.metadata)
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
