from hashlib import sha256
from io import StringIO
import json
from pathlib import Path

import numpy as np
import pytest

from metacompass import metabolic_cmuh_workbench as workbench


def test_official_gate_matches_published_prediction_scope():
    archive = Path(__file__).resolve().parents[1] / "docs/metabolic-performance-results/round2/nested-bulkformer.json"
    assert json.loads(archive.read_text())["scope_sha256"] == workbench.ARCHIVED_SCOPE


def test_mwtab_import_aligns_columns_and_keeps_deposit_blanks_unobserved(monkeypatch):
    header = "# Study ST005107\nMS_METABOLITE_DATA:UNITS\tpmol\n"
    monkeypatch.setattr(workbench, "HEADER_SHA256", sha256(header.encode()).hexdigest())
    text = (header + f"{workbench.START}\nSamples\tcol2\tcol3\tcol1\nFactors\tA\tB\tC\n"
            "unrequested lipid\tnever\tread\tas-numbers\n"
            "a\t3\toutside-roster\t0\n"
            f"b\t\toutside-roster\t1\n{workbench.END}\n")
    values, observed = workbench.extract_measured(StringIO(text), {"s1": "col1", "s2": "col2", "s3": "col3"},
                                                   {"RM1": "a", "RM2": "b"}, ["s1", "s2"], ["RM2", "RM1"])
    np.testing.assert_equal(values, [[1, 0], [np.nan, 3]])
    np.testing.assert_array_equal(observed, [[True, True], [False, True]])

    with pytest.raises(ValueError, match="metadata differs"):
        workbench.read_structure(StringIO(text.replace("pmol", "mol-percent")))


def test_official_import_rejects_a_simulated_scope_before_reading_outcomes(tmp_path, monkeypatch):
    monkeypatch.setattr(workbench, "prediction_inputs", lambda _: ({"scope_sha256": "simulated"}, [], [], [], [], {}))
    with pytest.raises(ValueError, match="original v1.2 prediction lock"):
        workbench.import_workbench(tmp_path / "lock", tmp_path / "eligibility", tmp_path / "crosswalk",
                                   tmp_path / "missing-mwtab", tmp_path / "outcome")
