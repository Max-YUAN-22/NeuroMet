"""Synthetic tests for the single-feature sweep and fold-specific OOD gate."""

import numpy as np
import torch

from metacompass.perturbation import change_dosage, select_controls


def test_perturbation_preserves_other_columns_and_flags_ood():
    original = torch.tensor([[1., 2.], [0., 2.], [torch.nan, 5.]])
    changed, measured, prior, after = change_dosage(original, 0, 4, 0, 2)
    torch.testing.assert_close(original[:, 1], changed[:, 1])
    assert measured.tolist() == [True, True, False]
    assert not prior.any()
    assert after.tolist() == [True, False, False]
    identity, _, _, _ = change_dosage(original, 0, 1, 0, 2)
    torch.testing.assert_close(identity, original, equal_nan=True)


def test_controls_exclude_target_panel_and_low_coverage():
    cfg = {"min_training_coverage": .85, "controls_per_target": 2, "nearest_control_candidates": 3}
    picked = select_controls(np.array([1., 2., 1.2, 2.2, 2.3]),
                             np.array([1., 1., .1, 1., 1.]),
                             0, [0,1], np.random.default_rng(3), cfg)
    assert set(picked) == {3,4}
