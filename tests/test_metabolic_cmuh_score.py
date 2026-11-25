import json

import numpy as np
import pytest

from metacompass.metabolic_cmuh_score import grade, measured_outcomes, score_locked, within_donor


def test_scoring_aligns_explicit_sample_target_ids_and_ignores_fill_values(tmp_path):
    path = tmp_path / "outcomes.npz"
    np.savez(path, sample=["S2", "S1"], refmet=["RM2", "RM1"], pmol=[[2., 8.], [999., 4.]],
             observed=[[True, True], [False, True]])
    data = measured_outcomes(path, ["S1", "S2"], ["RM1", "RM2"])
    np.testing.assert_equal(data, [[4., np.nan], [8., 2.]])
    with pytest.raises(ValueError, match="outcome axes"):
        measured_outcomes(path, ["S1", "S3"], ["RM1", "RM2"])


def test_within_donor_uses_log_ratios_of_positive_paired_observations():
    y = np.array([[8., 0.], [32., 2.], [4., 8.], [8., 4.], [9., 9.]])
    donors = np.array(["a", "b", "a", "b", "c"])
    tissues = np.array(["TP", "TP", "NT", "NT", "TP"])
    delta, paired, forecast = within_donor(y, donors, tissues, {"raw": y})
    np.testing.assert_array_equal(paired, ["a", "b"])
    np.testing.assert_equal(delta, [[1., np.nan], [2., -1.]])
    np.testing.assert_equal(forecast["raw"], [[4., -8.], [24., -2.]])


def test_paired_donor_grading_uses_same_support_and_retains_negative_effects():
    y = np.repeat(np.arange(1., 15.)[:, None], 2, axis=1)
    y[7:, 1] = np.nan
    forecasts = {name: np.nan_to_num(y * sign) for name, sign in (("raw", -1), ("raw_frozen", 1), ("raw_best_rna", 1))}
    donors = np.array([f"d{i}" for i in range(len(y))])
    result = grade(y, donors, np.array(["RM1", "RM2"]), forecasts)
    assert result["supported_targets"] == ["RM1"]
    assert result["observed_donors_by_target"] == {"RM1": 14, "RM2": 7}
    assert result["contrasts"]["vs_ridge"]["delta"] == pytest.approx(2)
    assert result["contrasts"]["vs_ridge"]["ci95"] == pytest.approx([2, 2])
    assert result["contrasts"]["vs_best_rna_control"]["delta"] == 0

    forecasts["raw_frozen"] = forecasts["raw"]
    negative = grade(y, donors, np.array(["RM1", "RM2"]), forecasts)
    assert negative["contrasts"]["vs_best_rna_control"]["delta"] == pytest.approx(-2)


def test_tampered_lock_is_rejected_before_opening_outcomes(tmp_path):
    (tmp_path / "predictions.npz").write_bytes(b"tampered")
    (tmp_path / "completed.json").write_text(json.dumps({"prediction_sha256": "original"}))
    with pytest.raises(ValueError, match="RNA-only lock"):
        score_locked(tmp_path, tmp_path / "absent.npz", tmp_path / "absent.json")
