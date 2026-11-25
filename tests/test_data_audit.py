"""Synthetic fixtures for audit behavior. These are not clinical research data."""

from pathlib import Path

import pytest

from data_pipeline.source_manifest import audit, phase0_readiness
from data_pipeline.verify import clinical, tpm_matrix

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "sources.csv"


def test_absent_inputs_stay_listed(tmp_path):
    result = audit(CONFIG, tmp_path / "absent", tmp_path / "reports", [], download=False)
    assert not any(row["downloaded"] for row in result["resources"])
    assert result["gate_0"]["split_approved_cohorts"] == 0
    assert result["gate_0"]["split_approved_proteomics_studies"] == 0


def test_only_explicit_download_ids_are_allowed(tmp_path):
    with pytest.raises(ValueError, match="explicit"):
        audit(CONFIG, tmp_path, tmp_path, [], download=True)
    with pytest.raises(ValueError, match="non-downloadable"):
        audit(CONFIG, tmp_path, tmp_path, ["imvigor210"], download=True)


@pytest.mark.parametrize("contents", (
    "<html>Request access</html>\n",
    "Index\tcancer_code\tA1BG\ns1\t0\tNaN\n",
    "Index\tcancer_code\tA1BG\ns1\t0\t2\ns1\t0\t4\n",
    "Index\tcancer_code\tA1BG\ns1\t33\t1\n",
))
def test_tpm_rejects_invalid_files(tmp_path, contents):
    file = tmp_path / "matrix.tsv"
    file.write_text(contents)
    with pytest.raises(ValueError):
        tpm_matrix(file, genes_in_rows=False)


def test_clinical_requires_unique_sample_not_unique_patient(tmp_path):
    file = tmp_path / "clinical.tsv"
    file.write_text("Index\tSample_id\tresponse_label\tRECIST\tTiming\tICI\tpatient_id\n"
                    "s1\ts1\tR\tPR\tPre\tanti-PD1\tp1\n"
                    "s2\ts2\tR\tPR\tPost\tanti-PD1\tp1\n")
    rows = clinical(file)
    assert len(rows) == 2
    assert {row["patient_id"] for row in rows} == {"p1"}


def test_manifest_never_counts_html_as_download_verified_data(tmp_path):
    (tmp_path / "compass_gide_tpm.tsv").write_text("<html>Temporary error</html>")
    result = audit(CONFIG, tmp_path, tmp_path / "reports", [], download=False)
    resource = next(row for row in result["resources"] if row["source_id"] == "gide_tpm")
    assert resource["state"] == "downloaded"
    assert resource["sample_count_verified"] is None

def test_phase_zero_inventory_reports_which_qc_is_pending():
    assert phase0_readiness([], [])["status"] == "pending_source_qc"
    assert phase0_readiness([{"qc_status": "schema_verified"}], [])["status"] == "pending_fold_qc"
