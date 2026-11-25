import json

import pytest

from data_pipeline.download import file_digest
from scripts.metabolic_cmuh_eligibility import LIPID_PANELS, archived_lipid_axes, coordinate_candidates, prebulk_overlap


def test_prebulk_audit_counts_series_and_sample_aliases_by_split(tmp_path):
    path = tmp_path / "samples.csv"
    path.write_text(
        "prebulk_row,geo_accession,series_id,split,sample\n"
        "0,GSM1,GSE11,train,GSM1\n"
        "1,GSM2,GSE12|GSE13,train,GSM4\n"
        "2,GSM3,GSE11,test,GSM3\n"
    )
    counts = prebulk_overlap(path, {"GSE13"}, {"GSM3", "GSM4"})
    assert counts == {"rows_by_split": {"train": 2, "test": 1},
                      "series_hits_by_split": {"train": 1, "test": 0},
                      "sample_hits_by_split": {"train": 1, "test": 1}}
    path.write_text(path.read_text() + "3,GSM1,GSE11,test,GSM1\n")
    with pytest.raises(ValueError, match="accession or row"):
        prebulk_overlap(path, {"GSE13"}, {"GSM4"})


def test_lipid_axis_audit_rejects_different_archived_scope(tmp_path):
    archive = tmp_path / "kernel.json"
    annotations = tmp_path / "targets.json"
    archive.write_text(json.dumps({"scope_sha256": "scope-a"}))
    annotations.write_text(json.dumps({"scope_sha256": "scope-b"}))
    with pytest.raises(ValueError, match="evaluation scope"):
        archived_lipid_axes(archive, annotations)


def test_coordinate_audit_requires_matching_scope_formula_and_adduct(tmp_path):
    mapping, protocol, targets, details = (tmp_path / name for name in (
        "mapping.json", "protocol.json", "targets.json", "refmet.json"))
    name = "TG 51:4"
    formula = "C54H96O6"
    targets.write_text(json.dumps({"studies": {panel: {"targets": [{"feature_index": 4}]} for panel in LIPID_PANELS}}))
    mapping.write_text(json.dumps({"scope_sha256": "scope", "quality_source_sha256": file_digest(targets),
        "rule": {"target_labels_used_to_resolve_identity": False}, "panels": {
            panel: [{"target": 4, "original_identifier": f"{panel}:6", "original_name": name, "formula": formula}]
            for panel in LIPID_PANELS}}))
    protocol.write_text(json.dumps({"scope_sha256": "scope", "mapping_sha256": file_digest(mapping)}))
    details.write_text(json.dumps({name: {"name": name, "formula": formula}}))
    arguments = (mapping, protocol, targets, "scope", {name: {"Unique_name": name + "_[M+NH4]+"}},
                 [{"refmet_name": name, "metabolite_name": "TAG 51:4;0", "refmet_id": "RM1"}], details)
    report = coordinate_candidates(*arguments)
    assert report["coordinates_with_name_and_formula_agreement"] == 2
    assert report["coordinates_with_composition_formula_and_polarity_agreement"] == 1
    assert report["same_reported_adduct_refmet_ids"] == ["RM1"]

    details.write_text(json.dumps({name: {"name": name, "formula": "different"}}))
    assert coordinate_candidates(*arguments)["same_reported_adduct_refmet_ids"] == []
    mapping.write_text(mapping.read_text() + "\n")
    with pytest.raises(ValueError, match="run and scope receipts"):
        coordinate_candidates(*arguments)
