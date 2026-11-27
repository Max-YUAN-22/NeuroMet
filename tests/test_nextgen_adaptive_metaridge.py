from dataclasses import replace

import numpy as np
import pytest
from sklearn.linear_model import Ridge

from metacompass.nextgen_adaptive_metaridge import AdaptiveMetaRidge, analytical_donor_loo, forecast, mixed_kernel, option_grid, quantile_match
from metacompass.nextgen_data import Profiles, available_mean, target_rhos


@pytest.mark.parametrize("repeat", (1, 3))
def test_donor_hat_matrix_agrees_with_brute_force_ridge(repeat):
    rng = np.random.default_rng(14)
    x, y = rng.normal(size=(21, 5)), rng.normal(size=(21, 3))
    donor = np.arange(len(x)) // repeat
    weights = rng.uniform(.5, 1.5, len(x))
    brute = np.empty_like(y)
    for d in np.unique(donor):
        fit = donor != d
        brute[~fit] = Ridge(alpha=.8).fit(x[fit], y[fit], sample_weight=weights[fit]).predict(x[~fit])
    analytic = analytical_donor_loo(x @ x.T, y, donor, .8, weights)
    assert np.max(np.abs(brute - analytic)) < 1e-6


def dataset(duplicate=False):
    rng = np.random.default_rng(814)
    x = rng.normal(size=(168, 100))
    aux = rng.normal(size=x.shape)
    y = np.column_stack((x[:, :4], aux[:, :4])) + .08 * rng.normal(size=(len(x), 8))
    ids = np.array([f"p{i}" for i in range(len(x))])
    data = Profiles(x, ids, ids, np.repeat(["A", "B", "C", "D"], [42] * 4),
                    np.array([f"g{i}" for i in range(x.shape[1])]), np.array([f"y{i}" for i in range(y.shape[1])]),
                    tokens=x.copy() if duplicate else aux)
    return data.take(slice(0, 126)), y[:126], data.take(slice(126, None)), y[126:]


def test_target_adaptation_improves_with_complementary_views():
    a, y, b, actual = dataset()
    model = AdaptiveMetaRidge(views=("bulkformer",), weights=(.5, 8/9, 32/33), penalties=(.05, .5))
    predicted, info = model.fit_predict(a, y, b, strategy="study")
    result = {k: available_mean(target_rhos(actual, v, b.donor, b.study)) for k, v in predicted.items()}
    assert info["selected_hyperparams"]["gamma"] > 0
    assert result["predictions"] > result["global_kernel"] + .10
    assert result["predictions"] > result["raw_kernel_ridge"] + .20
    assert np.isfinite(predicted["predictions"]).all()


def test_duplicate_view_reduces_to_ridge_and_is_inductive():
    a, y, b, _ = dataset(duplicate=True)
    model = AdaptiveMetaRidge(views=("bulkformer",), penalties=(.05, .5))
    predicted, info = model.fit_predict(a, y, b, strategy="study")
    assert info["selected_hyperparams"]["gamma"] == 0
    assert all(v["weight"] == 0 for v in info["selected_hyperparams"]["by_target"].values())
    np.testing.assert_array_equal(predicted["predictions"], predicted["raw_kernel_ridge"])
    single, other = model.fit_predict(a, y, b.take(slice(0, 1)), strategy="study")
    assert info == other
    np.testing.assert_allclose(single["predictions"], predicted["predictions"][:1], atol=1e-6)
    with pytest.raises(ValueError, match="donor"):
        model.fit_predict(a, y, replace(b, donor=a.donor[:len(b.x)]), strategy="study")


def test_unlabeled_quantile_match_is_cohort_local():
    train = np.arange(8.).reshape(4, 2)
    query = np.vstack((train * 100 + 100, train * 50 - 100))
    matched = quantile_match(train, query, np.repeat(["a", "b"], 4))
    np.testing.assert_array_equal(matched[:4], matched[4:])
    assert np.max(abs(matched[:4] - train)) < 1


def test_default_grid_has_all_requested_penalties_and_mix_weights():
    model = AdaptiveMetaRidge()
    assert model.penalties == (.05, .25, 1., 4., 16.)
    assert model.weights == (0., .2, .4, .6, .8, 1.)
    assert len(option_grid(("rank", "rbf", "metabolic"), model.penalties, model.weights)) == 105

@pytest.mark.parametrize("theta, expected", [(0., "raw"), (1., "ranknet")])
def test_convex_endpoints_match_pure_kernel_ridge(theta, expected):
    rng = np.random.default_rng(210)
    raw, aux = rng.normal(size=(20, 5)), rng.normal(size=(20, 7))
    raw_q, aux_q = rng.normal(size=(7, 5)), rng.normal(size=(7, 7))
    bank = {"raw": (raw @ raw.T, raw_q @ raw.T), "ranknet": (aux @ aux.T, aux_q @ aux.T)}
    option = (("ranknet",), theta, .25)
    for component in (0, 1):
        np.testing.assert_array_equal(mixed_kernel(bank, option, component), bank[expected][component])
    y = rng.normal(size=(20, 2))
    donor = np.arange(len(y))
    train, test = (raw, raw_q) if expected == "raw" else (aux, aux_q)
    np.testing.assert_allclose(forecast(bank, [option], np.zeros(2, int), y, donor),
                               Ridge(alpha=.25).fit(train, y).predict(test), atol=1e-12)
