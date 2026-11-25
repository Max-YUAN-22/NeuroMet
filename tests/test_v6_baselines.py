import numpy as np
from sklearn.linear_model import Ridge

from metacompass.v5_experiment import _source_weights
from metacompass.v6_baselines import features, kernel_predict, kernels, stable_correlations


def test_masked_kernel_ridge_matches_weighted_primal_with_intercept():
    rng = np.random.default_rng(18)
    x = rng.normal(size=(30, 12))
    q = rng.normal(size=(3, 12))
    y = rng.normal(size=(30, 3))
    y[:7, 1:] = np.nan
    source = np.repeat(["A", "B"], [10, 20])
    group = np.repeat(["a", "b", "c"], [10, 6, 14])
    k, t = kernels(x, q, "linear")
    pred = kernel_predict(k, t, y, source, group, np.ones(3, bool), [.25])[.25]
    for j in range(3):
        measured = np.isfinite(y[:, j])
        weights = _source_weights(source[measured], group[measured])
        model = Ridge(alpha=.25*x.shape[1]).fit(x[measured], y[measured, j], sample_weight=weights)
        np.testing.assert_allclose(pred[:, j], model.predict(q), rtol=1e-5, atol=1e-6)


def test_feature_filter_sees_missingness_before_imputation():
    x = np.array([[0., np.nan, 0.], [1., np.nan, 1.], [2., np.nan, 0.], [3., 2., 1.]])
    train, query, index = features(x, np.array([[np.nan, 1e9, 1.]]), "native")
    assert list(index) == [0, 2]
    assert train.shape == (4, 2)
    assert query[0, 0] == 0.


def test_constant_forecasts_keep_scorable_targets():
    y = np.arange(30.).reshape(10, 3)
    y[:3, 1] = np.nan
    y[:, 2] = 1.
    scored = stable_correlations(y, np.ones_like(y))
    np.testing.assert_equal(scored, [0., np.nan, np.nan])
