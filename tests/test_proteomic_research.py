"""Synthetic coverage, residual and leakage checks for protein transfer."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from metacompass.proteomic_transfer import crossfit_residual, normalize_protein, split_groups
from models.proteomic_transfer import ProteinStudent, masked_huber, paired_contrastive


def test_masked_protein_only_observed_positions_have_gradients():
    prediction = torch.tensor([[1., 2.]], requires_grad=True)
    target = torch.tensor([[0., torch.nan]])
    assert masked_huber(prediction, target).item() == .5
    masked_huber(prediction, target).backward()
    assert prediction.grad.tolist() == [[1., 0.]]
    assert paired_contrastive(torch.eye(3), torch.eye(3), .2) < paired_contrastive(
        torch.eye(3), torch.eye(3).roll(1, 0), .2)
    model = ProteinStudent(8, torch.eye(2), 2, 4, 1)
    assert [tensor.shape for tensor in model(torch.ones(3, 2, 8), 1)] == [(3,2), (3,2), (3,1), (3,4)]


def test_external_batch_does_not_fit_protein_scale():
    train = np.array([[0., 10.], [2., np.nan], [4., np.nan]])
    one = normalize_protein(train, np.array([[2., 200.]]), 2)
    two = normalize_protein(train, np.array([[2., 200.], [999., 999.]]), 2)
    assert one[0,0] == two[0,0] == 0
    assert np.isnan(two[:,1]).all()


def test_cross_fitted_prediction_cannot_use_own_outcome():
    x = np.arange(20, dtype=float).reshape(-1, 1)
    y = 2 * x + np.cos(x)
    altered = y.copy()
    altered[8] += 20
    a = crossfit_residual(x, y, 9, 1.)
    b = crossfit_residual(x, altered, 9, 1.)
    assert a[8,0] + 20 == pytest.approx(b[8,0])


def test_pretrained_outer_patient_blocks_protein_split():
    studies = {"train": SimpleNamespace(patients=["A"]),
               "heldout": SimpleNamespace(patients=["TCGA-AA-AAAA-01A"])}
    config = {"anchor": "train", "external": "heldout", "scope": "ucec_only"}
    with pytest.raises(ValueError, match="exposed"):
        split_groups(studies, config, ["TCGA-AA-AAAA"])
