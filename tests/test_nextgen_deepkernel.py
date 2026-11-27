from dataclasses import replace

import numpy as np

from metacompass.nextgen_adaptive_metaridge import AdaptiveMetaRidge, kernel_bank
from metacompass.nextgen_data import Profiles, support
from metacompass.v6_baselines import features
from metacompass.nextgen_deepkernel import ENCODER, encode, encoder_targets, fit_deepkernel
from metacompass import nextgen_deepkernel
from metacompass.nextgen_fluxrank import options


def data():
    rng = np.random.default_rng(11)
    x = rng.normal(size=(60, 4)).astype(np.float32)
    ids = np.array([f"p{i}" for i in range(len(x))])
    study = np.repeat(["a", "b", "c", "d"], 15)
    profiles = Profiles(x, ids, ids, study, np.array(["a", "b", "c", "d"]), np.array(["x", "y", "z"]))
    y = np.column_stack((x[:, 0], x[:, 1], x[:, 2]))
    y[:33, 1] = np.nan
    y[:24, 2] = np.nan
    return profiles.take(slice(0, 45)), y[:45], profiles.take(slice(45, 60))


def test_encoder_excludes_low_support_and_normalizes_only_using_reference():
    fit, y, query = data()
    np.testing.assert_array_equal(encoder_targets(y, fit.donor), [True, False, True])
    z_fit, z_query = encode(fit, y, query, registry={"genes": {}}, device="cpu", seeds=(1, 2),
                            config=replace(ENCODER, steps=3, latent=4))
    assert z_fit.tokens.shape == (45, 8) and z_query.tokens.shape == (15, 8)
    np.testing.assert_allclose(z_fit.tokens.mean(0), 0, atol=2e-6)
    yt = y.copy()
    yt[np.isfinite(yt[:, 1]), 1] = 1e7
    other, _ = encode(fit, yt, query, registry={"genes": {}}, device="cpu", seeds=(1, 2),
                      config=replace(ENCODER, steps=3, latent=4))
    np.testing.assert_array_equal(other.tokens, z_fit.tokens)


def test_deep_kernel_never_encodes_from_inner_validation_or_query_labels():
    fit, y, q = data()
    calls = []
    coords = {sample: index for index, sample in enumerate(fit.sample)}

    def encoder(a, labels, b):
        assert not set(a.donor) & set(b.donor)
        assert set(a.sample) <= set(fit.sample)
        np.testing.assert_array_equal(labels, y[[coords[sample] for sample in a.sample]])
        calls.append((frozenset(a.sample), frozenset(b.sample)))
        return replace(a, tokens=a.x[:, :2]), replace(b, tokens=b.x[:, :2])

    result, evidence = fit_deepkernel(
        fit, y, q, strategy="study", registry={"genes": {}}, device="cpu", encoder=encoder,
        meta=AdaptiveMetaRidge(views=("ranknet",), weights=(.5,), penalties=(.25, 4.)),
    )
    assert len(calls) == 10
    for step in range(3):
        primary_fit, val = calls[step * 3]
        for nested_fit, nested_val in calls[step * 3 + 1:step * 3 + 3]:
            assert (nested_fit | nested_val) <= primary_fit
            assert not (nested_fit | nested_val) & val
    assert calls[-1] == (frozenset(fit.sample), frozenset(q.sample))
    assert evidence["selected_hyperparams"]["scored_deep_folds"] == 3
    assert set(result) == {"ranknet_ridge", "deepkernel_metaridge"}
    from sklearn.linear_model import Ridge

    a, b, _ = features(fit.x[:, :2], q.x[:, :2], "log")
    rows = np.isfinite(y[:, 1])
    alpha = evidence["selected_hyperparams"]["ridge_alpha"]
    # The 12-donor outcome is excluded from the encoder, but has a closed-form readout.
    assert rows.sum() == 12 and not encoder_targets(y, fit.donor)[1]
    expected = Ridge(alpha=alpha).fit(a[rows].astype(float) / np.sqrt(a.shape[1]), y[rows, 1]).predict(
        b.astype(float) / np.sqrt(a.shape[1])
    )
    np.testing.assert_allclose(result["ranknet_ridge"][:, 1], expected, atol=1e-6)
    for values in result.values():
        assert values.shape == (len(q.x), len(fit.targets))
        assert np.array_equal(np.isfinite(values[0]), support(y, fit.donor))


def test_flux_view_recomputes_features_within_each_reference_fold():
    fit, y, query = data()
    calls = []
    def flux(a, b):
        assert not set(a.donor) & set(b.donor)
        calls.append((len(a.x), len(b.x)))
        return a.x[:, :2] ** 2, b.x[:, :2] ** 2
    model = AdaptiveMetaRidge(views=("flux",), penalties=(.25,), weights=(.5,))
    pred, receipt = model.fit_predict(fit, y, query, strategy="study", flux=flux)
    assert calls == [(30, 15)] * 3 + [(45, 15)]
    assert pred["predictions"].shape == (15, 3)
    bank = kernel_bank(fit, query, np.zeros(len(fit.genes), bool), ("flux",), "inductive",
                       {"flux": flux(fit, query)})
    assert not np.allclose(bank["raw"][0], bank["flux"][0])


def test_v2_keeps_raw_forecast_and_z_scores_each_fold(monkeypatch):
    fit, y, query = data()
    query = replace(query, study=np.repeat(["d", "e", "f"], 5))
    raw = np.arange(45.0).reshape(15, 3)
    calls = []

    def candidate(a, labels, b, *, seeds, config, **kwargs):
        assert a is fit and b is query and labels is y
        calls.append((config.latent, seeds))
        return {"deepkernel_metaridge": raw + config.latent}, {
            "selected_hyperparams": {"gamma": 0.25, "encoder": {"latent": config.latent}},
            "inner_cv_scores": {"gamma": {"0.25": [config.latent / 200, 0.1]}},
        }

    monkeypatch.setattr(nextgen_deepkernel, "fit_deepkernel", candidate)
    values, details = nextgen_deepkernel.fit_deepkernel_v2(
        fit, y, query, strategy="donor", registry={"genes": {}}, device="cpu", standardize=True,
    )
    seeds = (3019, 3027, 3041, 3053, 3061)
    assert calls == [(16, seeds), (128, seeds)]
    assert details["selected_hyperparams"]["encoder"]["latent"] == 128
    np.testing.assert_array_equal(values["deepkernel_metaridge_v2_raw"], raw + 128)
    folds = values["deepkernel_metaridge_v2"].reshape(3, 5, 3)
    np.testing.assert_allclose(folds.mean(1), 0., atol=1e-12)
    np.testing.assert_allclose(folds.std(1), 1., atol=1e-12)
    assert any(config.latent == 128 for config in options("ranknet"))
