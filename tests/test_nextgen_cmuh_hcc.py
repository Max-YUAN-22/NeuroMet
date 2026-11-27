import hashlib
import json

import numpy as np
import pytest

from data_pipeline.download import file_digest
from metacompass import nextgen_cmuh_hcc as cmuh
from metacompass.nextgen_data import Profiles, seal


def cohort():
    donor = np.tile([f"d{i}" for i in range(30)], 2)
    tissue = np.repeat(["TP", "NT"], 30)
    sample = np.char.add(donor, tissue)
    fold = cmuh.donor_folds(donor)
    return donor, tissue, sample, fold


def test_cmuh_outer_track_roles_keep_tissues_of_a_donor_together():
    donor, tissue, _, fold = cohort()
    tp, nt = cmuh.paired_indices(donor, tissue, fold)
    np.testing.assert_array_equal(fold[tp], fold[nt])
    for track, expected in (("A", 30), ("B", 30), ("C", 60)):
        masks = []
        for outer in range(3):
            fit, held = cmuh.roles(donor, tissue, fold, track, outer)
            assert not set(donor[fit]) & set(donor[held])
            masks.append(held)
        assert np.stack(masks).sum() == expected
        assert np.stack(masks).sum(0).max() == 1
    fold[tp[0]] = (fold[tp[0]] + 1) % 3
    with pytest.raises(ValueError, match="different held folds"):
        cmuh.paired_indices(donor, tissue, fold)


def test_cmuh_parser_keeps_blanks_and_parses_only_requested_samples(tmp_path, monkeypatch):
    header = "verified absolute pmol\n"
    monkeypatch.setattr(cmuh, "HEADER_SHA256", hashlib.sha256(header.encode()).hexdigest())
    path = tmp_path / cmuh.TABLE
    path.write_text(header + "MS_METABOLITE_DATA_START\nSamples\tA\tB\tC\nFactors\tx\ty\tz\t\n"
                    "Lipid1\t1.3\t\tunopened\nLipid2\t0\t7\nMS_METABOLITE_DATA_END\n")
    design = {"inputs_sha256": {cmuh.TABLE: file_digest(path)}, "targets": ["Lipid1", "Lipid2"],
              "assay_columns": ["A", "B", "C"], "crosswalk": {"aa": "A", "bb": "B", "cc": "C"},
              "trailing_blank_coordinates": {"Lipid2": ["C"]}}
    tbl = cmuh.read_labels(tmp_path, design, ["bb", "aa"])
    np.testing.assert_allclose(tbl, [[np.nan, np.log1p(7)], [np.log1p(1.3), 0.]])
    with pytest.raises(ValueError):
        cmuh.read_labels(tmp_path, design, ["cc"])


def test_cmuh_pair_difference_propagates_missing_and_has_exact_log2_ratio():
    z = np.log1p([[3., np.nan, 0.], [1., 2., 1.]])
    tp, nt = np.array([0]), np.array([1])
    np.testing.assert_allclose(cmuh.paired_difference(z, tp, nt), [[np.log(2), np.nan, -np.log(2)]])
    np.testing.assert_allclose(cmuh.paired_difference(z, tp, nt, True), [[np.log2(3), np.nan, np.nan]])


def test_cmuh_scorer_verifies_every_forecast_before_reading_labels(tmp_path, monkeypatch):
    donor, tissue, sample, fold = cohort()
    data = Profiles(np.ones((len(donor), 1)), sample, donor, np.repeat("CMUH", len(donor)),
                    np.array(["ENSG1"]), np.array(["lipid"]))
    (tmp_path / "design.json").write_text("{}")
    monkeypatch.setattr(cmuh, "load_design", lambda p: ({}, data, tissue, fold))
    monkeypatch.setattr(cmuh, "read_labels", lambda *args: pytest.fail("Outcomes read before all locks verified"))
    root = tmp_path / "forecasts"
    training = tmp_path / "training"
    training.mkdir()
    manifest = {"design_sha256": file_digest(tmp_path / "design.json"), "fit_packet_sha256": {}}
    for track in cmuh.TRACKS:
        for outer in range(3):
            train, test = cmuh.roles(donor, tissue, fold, track, outer)
            evidence = {"query_outcomes_read": 0, "git_sha": "synthetic", "seed": [], "inner_cv_scores": {},
                        "selected_hyperparams": {}, "trainable_params": {}, "gpu_model": "CPU", "wall_seconds": 0,
                        "design_sha256": file_digest(tmp_path / "design.json"), "track": track, "outer": outer,
                        "fit_samples_sha256": hashlib.sha256("\n".join(sample[train]).encode()).hexdigest(),
                        "fit_labels_sha256": f"mock-{track}-{outer}"}
            manifest["fit_packet_sha256"][f"{track}-outer-{outer}.npz"] = evidence["fit_labels_sha256"]
            seal(root / track / f"outer-{outer}", data.take(test),
                 {name: np.zeros((test.sum(), 1)) for name in cmuh.METHODS}, evidence)
    with (root / "C/outer-2/predictions.npz").open("ab") as stream:
        stream.write(b"modified")
    (training / "completed.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="fingerprint"):
        cmuh.score(tmp_path, tmp_path, training, root, tmp_path / "score")
    assert not (tmp_path / "score").exists()
