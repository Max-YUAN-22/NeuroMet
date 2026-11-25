"""Synthetic fixtures for model, data QC, evaluation and leakage regression tests."""

import numpy as np
import pandas as pd
import pytest
import torch

from data_pipeline.compass_cohorts import align_rose, binary_metrics
from data_pipeline.stage_b import Study, split_approval
from metacompass.protein import arrays, fit_transforms, partition_cases, protein_target, standardize_rna
from models.metabolic import MetabolicEncoder, PathwayAttention, masked_protein_loss


def test_pool_ignores_unmeasured_values_and_has_finite_empty_tokens():
    membership = torch.tensor([[True, False, False], [False, True, True]])
    pool = PathwayAttention(membership, 8)
    measured = torch.tensor([[True, False, False]])
    first, present = pool(torch.tensor([[2.0, float("nan"), 100.0]]), measured)
    second, _ = pool(torch.tensor([[2.0, 1.0, 200.0]]), measured)
    torch.testing.assert_close(first, second)
    assert present.tolist() == [[True, False]]
    assert torch.count_nonzero(first[:, 1]) == 0
    model = MetabolicEncoder(membership, width=8, heads=2)
    mean, logvar, latent = model(torch.ones(1, 3), torch.zeros(1, 3, dtype=torch.bool))
    assert mean.shape == logvar.shape == (1, 2)
    assert latent.shape == (1, 2, 8)
    assert torch.isfinite(mean).all() and logvar.abs().max() <= 4


@pytest.mark.parametrize("loss", ["huber", "nll"])
def test_masked_targets_do_not_poison_gradients(loss):
    mean = torch.tensor([[0.5, 7.0]], requires_grad=True)
    logvar = torch.zeros((1, 2), requires_grad=True)
    value = masked_protein_loss(mean, logvar, torch.tensor([[1.5, float("nan")]]), loss)
    torch.testing.assert_close(value, torch.tensor(0.5))
    value.backward()
    assert mean.grad.tolist() == [[-1, 0]]
    if loss == "nll":
        assert logvar.grad[0, 1] == 0


def test_split_blocks_overlap_unreviewed_scale_and_invalid_membership():
    reports = {"A": {"state": "case_qc_pass", "cancer": "X", "provenance": {"normalization": "recorded", "local_preprocessing": "train_only_tidy"}},
               "B": {"state": "case_qc_pass", "cancer": "X", "provenance": {"normalization": "recorded", "local_preprocessing": "train_only_tidy"}}}
    groups = {"train": [("A", "1")], "validation": [("A", "2")], "test": [("A", "3")]}
    identity = {"A": {i: (i, f"s{i}", f"a{i}") for i in "123"}, "B": {"1": ("1", "s5", "a5")}}
    assert split_approval(groups, reports, "patient_held_out", identity)["split_approved"]
    outside = {**groups, "test": [("A", "unknown")]}
    assert "failed eligibility" in str(split_approval(outside, reports, "patient_held_out", identity))
    bad = {**groups, "test": [("B", "1")]}
    decision = split_approval(bad, reports, "cancer_held_out", identity)
    assert not decision["split_approved"]
    assert "patient overlap" in str(decision) and "scale" in str(decision) and "test cancer" in str(decision)


def test_heldout_values_never_enter_training_statistics():
    cfg = {"protocol": "study_held_out", "test_studies": ["B"], "train_studies": ["A"],
           "split_seed": 1, "validation_fraction": .2, "min_train_gene_fraction": .5,
           "min_protein_fraction": 1, "min_proteins": 2}
    membership = np.array([[True, True]])
    train = np.arange(1, 17).reshape(8, 2).astype(float)
    studies = {"A": Study(train, train.copy(), list("abcdefgh"), {"cancer": "X"}, []),
               "B": Study(np.ones((2, 2)), np.ones((2, 2)), list("ij"), {"cancer": "Y"}, [])}
    split = partition_cases(studies, cfg)
    before = fit_transforms(*arrays(studies, split["train"]), membership, cfg)
    studies["B"].rna[:] = 1e9
    studies["B"].protein[:] = np.nan
    x, y = arrays(studies, split["test"])
    assert not np.isfinite(protein_target(y, membership, cfg, before)).any()
    assert standardize_rna(x, before)[0].min() > 10
    after = fit_transforms(*arrays(studies, split["train"]), membership, cfg)
    for key in before:
        np.testing.assert_array_equal(before[key], after[key])


def test_rose_missing_genes_must_match_explicit_policy():
    raw = pd.DataFrame({"A": [4], "old_B": [100]})
    x = align_rose(raw, ["B", "A"], ["B"], 1)
    assert list(x.columns) == ["cancer_code", "B", "A"]
    assert x.iloc[0].tolist() == [1, 0, 4]
    with pytest.raises(ValueError, match="reviewed allowlist"):
        align_rose(raw, ["B", "A", "C"], ["B"], 1)


def test_binary_metrics_defines_auprc_as_average_precision():
    out = binary_metrics([1, 0, 1, 0], [.9, .8, .7, .6])
    assert out["auroc"] == .75
    assert out["auprc_average_precision"] == pytest.approx(5/6)


def test_reviewed_transfer_tracks_test_reference_exposure_and_checks_source_hash():
    from copy import deepcopy

    reports = {
        s: {"state": "case_qc_pass", "cancer": "UCEC", "protein": {"sha256": s},
            "provenance": {"normalization": "sample-only center", "local_preprocessing": "train_only_tidy",
                           "comparison_group": "shared", "reference_pool_source_study": "A",
                           "cross_study_identity_evidence": "verified", "quantitation_scale_evidence": "verified",
                           "protein_sha256": s}} for s in ("A", "B")
    }
    identity = {
        "A": {"1": ("1", "s1", "a1"), "2": ("2", "s2", "a2")},
        "B": {"3": ("3", "s3", "a3"), "4": ("4", "s4", "a4")},
    }
    forward = {"train": [("A", "1")], "validation": [("A", "2")], "test": [("B", "3"), ("B", "4")]}
    assert split_approval(forward, reports, "study_held_out", identity)["split_approved"]
    mismatched = deepcopy(reports)
    mismatched["B"]["protein"]["sha256"] = "changed"
    assert not split_approval(forward, mismatched, "study_held_out", identity)["split_approved"]
    reverse = {"train": [("B", "3")], "validation": [("B", "4")], "test": [("A", "1"), ("A", "2")]}
    assert not split_approval(reverse, reports, "study_held_out", identity)["split_approved"]
    gate = split_approval(reverse, reports, "study_held_out", identity, allow_test_reference_pool=True)
    assert gate["split_approved"] and gate["reference_pool_uses_test_study_material"]


def test_rna_export_reader_preserves_missingness_and_rejects_duplicate_columns(tmp_path):
    from metacompass.protein import read_prediction_rna

    path = tmp_path / "rna.tsv"
    path.write_text("Index\tA\n001\t2\n")
    frame = read_prediction_rna(path, ["B", "A"], .5)
    assert frame.index.tolist() == ["001"]
    assert np.isnan(frame.iloc[0, 0])
    path.write_text("Index\tA\tA\n001\t2\t3\n")
    with pytest.raises(ValueError, match="duplicate"):
        read_prediction_rna(path, ["B", "A"], .5)
