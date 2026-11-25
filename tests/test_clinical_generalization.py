"""Synthetic fixtures for new clinical separation and conditional routing."""

import numpy as np
import torch

from metacompass.clinical_comparators import select_linear
from metacompass.clinical_optimization import optimize_head
from models.clinical_research import ClinicalResidual


def test_conditional_head_preserves_exact_zero_residual():
    base = torch.tensor([.2, -.3, .7])
    immune, metabolic = torch.randn(3, 4, 32), torch.randn(3, 3, 8)
    head = ClinicalResidual(8, width=8, heads=2, conditional=True)
    scores, main, interaction = head(base, immune, metabolic)
    assert torch.equal(scores, base)
    assert torch.count_nonzero(main) == torch.count_nonzero(interaction) == 0


def test_linear_selection_uses_validation_and_ignores_outer_labels():
    x = np.array([[-2.], [2.], [-1.], [1.], [4.], [-4.]])
    y = np.array([0, 1, 0, 1, 0, 1])
    fit = np.array([True] * 2 + [False] * 4)
    development = np.array([False] * 2 + [True] * 2 + [False] * 2)
    groups = np.array(["training"] * 4 + ["outer"] * 2)
    a, record = select_linear(x, y, fit, development, groups, [.1, 1.], 15)
    y[~(fit | development)] = 1 - y[~(fit | development)]
    b, second_record = select_linear(x, y, fit, development, groups, [.1, 1.], 15)
    assert record == second_record
    np.testing.assert_array_equal(a.coef_, b.coef_)


def test_selected_conditional_head_logs_outer_gradients_without_using_outer_labels():
    torch.manual_seed(8)
    groups = np.array(["dev"] * 6 + ["test"] * 2)
    fit = np.arange(8) < 4
    validation = (np.arange(8) >= 4) & (np.arange(8) < 6)
    test = groups == "test"
    data = (torch.randn(8), torch.randn(8, 4, 32), torch.randn(8, 3, 8))
    y = torch.tensor([0., 1., 0., 1., 0., 1., 0., 1.])
    config = {"seed": 13, "threads": 1, "width": 8, "heads": 2,
              "lr": .01, "epochs": 3, "residual_l2": .01, "weight_decay": .01}
    results = []
    for labels in (y, torch.cat((y[:6], 1 - y[6:]))):
        _, state, curve = optimize_head(*data, labels, fit, validation, groups, config, "cpu",
                                        None, True, conditional=True, testing=test)
        selected = next(row for row in curve if row["is_best"])
        assert np.isfinite(selected["heldout_input_gradient_metabolic_median"])
        assert np.isfinite(selected["heldout_input_gradient_immune_median"])
        results.append(state)
    assert all(torch.equal(value, results[1][key]) for key, value in results[0].items())
