import json
from types import SimpleNamespace

import numpy as np
import pytest

from data_pipeline.download import file_digest
from metacompass.metabolic_cmuh_forecasts import PANEL, query_inputs, select_endpoints
from metacompass.metabolic_formal_baselines import fitting_assay_values
from metacompass.v8_upstream import CHECKPOINT, WEIGHTS


@pytest.mark.parametrize("order", ["C", "F"])
def test_fit_assay_zip_only_converts_values_in_fitting_rows(tmp_path, monkeypatch, order):
    path = tmp_path / "assay.npz"
    y = np.array([[1, np.nan], [999, 999], [3, 4], [999, 999]], dtype=np.float32, order=order)
    np.savez_compressed(path, targets=y)
    convert = np.frombuffer

    def check(*args, **kwargs):
        values = convert(*args, **kwargs)
        if values.dtype == np.float32:
            assert np.all(values != 999)
        return values

    monkeypatch.setattr(np, "frombuffer", check)
    np.testing.assert_equal(fitting_assay_values(path, [True, False, True, False], len(y)), y[[0, 2]])


def test_query_aligns_measured_rna_and_leaves_outcome_array_unread(tmp_path):
    rna, frozen, audit = (tmp_path / name for name in ("rna.npz", "embedding.npy", "audit.json"))
    np.savez(rna, x=np.array([[1., 3.], [7., 15.]]), gene=["A", "B"], lipidomics_mb_sample_id=["S1", "S2"],
             anonymized_patient_id=["D1", "D1"], tissue_type=["TP", "NT"], outcome=np.array([object()]))
    embedding = np.zeros((2, 768), dtype=np.float32)
    np.save(frozen, embedding)
    audit.write_text(json.dumps({"rna_sha256": file_digest(rna), "rna_shape": [2, 2], "assay_values_accessed": False,
        "frozen_features": {"weight_sha256": WEIGHTS, "upstream": {"checkpoint": CHECKPOINT},
                            "pooling": "mean-observed-v1", "sha256": file_digest(frozen)}}))
    x, h, roster = query_inputs(rna, frozen, audit, ["B", "A"])
    np.testing.assert_array_equal(x, [[2., 1.], [4., 3.]])
    np.testing.assert_array_equal(h, embedding)
    assert roster["sample"].tolist() == ["S1", "S2"]

    with pytest.raises(ValueError, match="missing genes"):
        query_inputs(rna, frozen, audit, ["A", "C"])


def test_endpoint_coordinate_matches_both_fitting_selection_and_native_axis():
    panel = SimpleNamespace(targets=np.array([2, 0]))
    row = {"panel": PANEL, "refmet_id": "RM1", "target_index": 0, "original_id": "source-1",
           "formula_agrees": True, "ontology_polarity_agrees": True, "submitted_composition_agrees": True,
           "same_reported_adduct": True}
    eligibility = {"assay_values_accessed": False,
                   "inputs_sha256": {"original_kernel_archive": "archive", "cmuh_rna": "rna"},
                   "archived_lipid_annotations": {"archived_scope_sha256": "scope"},
                   "frozen_lipid_coordinate_candidates": {"same_reported_adduct_refmet_ids": ["RM1"], "records": [row]}}
    columns, names = select_endpoints(eligibility, "archive", "scope", "rna", panel, ["source-1", "source-2"])
    assert columns.tolist() == [1]
    assert names.tolist() == ["RM1"]
    with pytest.raises(ValueError, match="Inconsistent frozen coordinate"):
        select_endpoints(eligibility, "archive", "scope", "rna", panel, ["source-2", "source-1"])
