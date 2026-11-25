from types import SimpleNamespace

import numpy as np
import torch

from metacompass.metabolic_fast import (adaptive_paths, add_kernels, normalize_ranks, output_projection, paired_bootstrap,
                                        solve_bank, train_residual, verify_anchor)
from metacompass.metabolic_formal_baselines import scale_targets
from metacompass.v6_baselines import features, kernels


def test_reference_and_zero_weight_bank_preserve_masked_ridge():
    rng = np.random.default_rng(6)
    x = rng.normal(size=(15, 20)).astype(np.float32)
    q = rng.normal(size=(5, 20)).astype(np.float32)
    y = rng.normal(size=(15, 5)).astype(np.float32)
    y[[1, 7], 1] = np.nan
    y[:8, 2] = np.nan
    y[:, 3] = 4.5
    y[[3, 8], 4] = np.nan
    donors = np.array([f"donor-{j // 2}" for j in range(len(x))])
    bank = kernels(x, q, "linear")
    production = solve_bank(*bank, y, donors, (.05,))[.05]
    assert verify_anchor(*bank, y, donors, .05, production) < 1e-8
    np.testing.assert_array_equal(production[:, 3], 4.5)
    assert np.isnan(production[:, 2]).all()
    selected = add_kernels(bank, kernels(x, q, "rbf"), 0.)
    np.testing.assert_array_equal(solve_bank(*selected, y, donors, (.05,))[.05], production)


def test_projections_and_residual_keep_fallback_and_unsupported_targets():
    rng = np.random.default_rng(51)
    fit = rng.normal(size=(12, 4)).astype(np.float32)
    query = rng.normal(size=(5, 4)).astype(np.float32)
    fit[:, 1] = np.nan
    query[:, 1] = np.nan
    donors = np.array([f"donor-{k}" for k in range(12)])
    np.testing.assert_array_equal(output_projection(fit, query, donors, 1, 0), query)
    np.testing.assert_array_equal(output_projection(fit, query, donors, 4, 1), query)
    projected = output_projection(fit, query, donors, 1, 1)
    assert np.isnan(projected[:, 1]).all()
    centered = projected[:, [0, 2, 3]] - projected[0, [0, 2, 3]]
    assert np.linalg.matrix_rank(centered, tol=1e-6) == 1
    t = torch.as_tensor(rng.normal(size=(12, 3)), dtype=torch.float32)
    q = torch.as_tensor(rng.normal(size=(5, 3)), dtype=torch.float32)
    correction = train_residual(t, q, fit, donors, 2, (3019, 3027))
    assert np.isfinite(correction).all() and correction.shape == (2, 5, 4)
    np.testing.assert_array_equal(correction[:, :, 1], 0)
    assert np.linalg.matrix_rank(correction[0], tol=1e-6) <= 2


def test_paired_bootstrap_is_invariant_to_panel_row_order():
    rng = np.random.default_rng(20)
    y = rng.normal(size=(10, 6))
    donor = np.array([f"donor-{k}" for k in range(len(y))])
    a = SimpleNamespace(task="abundance", dev_donors=donor)
    b = SimpleNamespace(task="lipid", dev_donors=donor[::-1])
    c = SimpleNamespace(task="lipid", dev_donors=donor)
    truth = np.array([[[2., np.nan], [1., np.nan], [3., np.nan]]])
    ranked = normalize_ranks(truth, np.isfinite(truth))
    np.testing.assert_array_equal(ranked[0, :, 1], 0.)
    forecasts = {"Ridge": y[None] + .9 * rng.normal(size=(1, *y.shape)), "test": y[None]}
    forward = paired_bootstrap([(a, y, forecasts), (c, y, forecasts)], 40, 3019)
    reverse = paired_bootstrap([(a, y, forecasts), (b, y[::-1], {k: v[:, ::-1] for k, v in forecasts.items()})], 40, 3019)
    assert forward == reverse


def test_fully_pooled_adaptive_ridge_reproduces_exact_supported_anchor():
    rng = np.random.default_rng(763)
    x = rng.normal(size=(42, 13)).astype(np.float32)
    y = rng.normal(size=(42, 5)).astype(np.float32)
    y[:-4, -1] = np.nan
    donor = np.array([f"donor-{i // 2}" for i in range(len(x))])
    query = rng.normal(size=(7, 13)).astype(np.float32)
    result, (view, alpha) = adaptive_paths(x, query, y, donor, False, (0., np.inf))
    a, b, _ = features(x, query, view)
    normalized, _ = scale_targets(y, y[:0], False)
    expected = solve_bank(*kernels(a, b, "linear"), normalized, donor, (alpha,))[alpha]
    np.testing.assert_array_equal(result[np.inf], expected)
    assert np.array_equal(np.isfinite(result[0.]), np.isfinite(expected))
