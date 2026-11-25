import numpy as np
import pytest

from scripts.metabolic_cardiac_phenotype_audit import blocked_permutation, decompose


def test_rank_decomposition_separates_group_order_and_within_group_order():
    y = np.array([0., 1., 2., 3., 10., 11., 12., 13.])[:, None]
    groups = ["young"] * 4 + ["old"] * 4
    between_only = np.repeat([0., 1.], 4)[:, None]
    within_only = np.tile(np.arange(4, dtype=float), 2)[:, None]
    between = decompose(y, {"prediction": between_only}, groups)["methods"]["prediction"]
    assert between["pooled_rho"] > .8
    assert between["within_rho_contribution"] == pytest.approx(0.)
    assert between["between_rho_contribution"] == pytest.approx(between["pooled_rho"])
    assert between["conditional_rho"] is None

    within = decompose(y, {"prediction": within_only}, groups)["methods"]["prediction"]
    assert within["between_rho_contribution"] == pytest.approx(0.)
    assert within["within_rho_contribution"] == pytest.approx(within["pooled_rho"])
    assert within["conditional_rho"] == pytest.approx(1.)


def test_exact_donor_permutation_preserves_joint_missingness_and_strata():
    cost = np.eye(5)
    groups = ["young", "young", "young", "old", "old"]
    observed = np.array([[True, True], [True, True], [True, False], [True, False], [True, False]])
    report = blocked_permutation(cost, groups, observed, maximum=4)
    assert report["exchangeability_block_sizes"] == [2, 2, 1]
    assert report["moving_donors"] == 4
    assert report["permutations"] == 4
    assert report["two_sided_p"] == .25
