"""Fold boundary and device-selection regressions."""

import numpy as np
import pytest
import torch

from metacompass.clinical_optimization import feature_variants, inner_split
from metacompass.transfer_optimization import derangement, embedding_stats
from models.compass_adapter import resolve_device


def test_auto_device_priority_and_explicit_metal(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert resolve_device("auto") == "cuda"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_device("auto") == resolve_device("mps") == "mps"
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert resolve_device("auto") == "cpu"
    with pytest.raises(ValueError, match="Requested MPS"):
        resolve_device("mps")


def test_inner_selection_and_feature_controls_isolate_outer_cases():
    y = np.tile([0, 1], 12)
    groups = np.repeat(["cohort-a", "cohort-b"], 12)
    outer = groups == "cohort-b"
    cfg = {"validation_fraction": .34, "seed": 21}
    fit, dev = inner_split(~outer, y, groups, cfg)
    flipped = y.copy()
    flipped[outer] = 1 - flipped[outer]
    other_fit, other_dev = inner_split(~outer, flipped, groups, cfg)
    np.testing.assert_equal([fit, dev], [other_fit, other_dev])
    assert not (fit & dev | dev & outer | fit & outer).any()
    features = torch.arange(24, dtype=torch.float32).reshape(24, 1, 1)
    shuffled, constant = feature_variants(features, groups, fit, dev, outer, 21)
    for split in (fit, dev, outer):
        torch.testing.assert_close(shuffled[split].flatten().sort().values, features[split].flatten())
        assert (shuffled[split] != features[split]).all()
    assert torch.all(constant == features[fit].mean())


def test_shuffled_transfer_has_zero_true_matches_and_collapse_is_detected():
    order = derangement(16, np.random.default_rng(4))
    assert set(order) == set(range(16)) and (np.arange(16) != order).all()
    assert embedding_stats([torch.ones(4, 2)])["effective_rank"] == 0.
    assert embedding_stats([torch.eye(4)])["effective_rank"] > 2.
