from dataclasses import replace
import inspect
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import spearmanr
import torch

from metacompass.nextgen_data import Profiles, read_packet, read_sealed, seal
from metacompass.nextgen_fluxrank import (
    FluxConfig, RNAView, _ridge_offset, adamw, cosine_schedule, fit_predict, options, train_once,
    validation_checkpoints,
)
from metacompass.v5_experiment import _source_weights
from metacompass.v6_baselines import features
from models.metabolic_fluxrank import FluxRankNet, SignedFlux, compile_graph

REGISTRY = {
    "genes": {g: {} for g in ("G1", "G2", "G3")},
    "metabolites": {"m1": {"metsNoComp": "M"}, "m2": {"metsNoComp": "M"}},
    "reactions": {
        "synthesis": {"gpr": {"and": [{"gene": "G1"}, {"gene": "G3"}]},
                      "products": [["m1", 2]], "substrates": []},
        "consumption": {"gpr": {"or": [{"gene": "G2"}, {"gene": "G3"}]},
                        "products": [], "substrates": [["m1", 1]]},
        "pure_transport": {"gpr": {"gene": "G1"}, "products": [["m2", 1]], "substrates": [["m1", 1]]},
    },
}


def example():
    rng = np.random.default_rng(940)
    x = rng.normal(size=(48, 6)).astype(np.float32)
    y = np.column_stack((1.4 * x[:, 0] - .7 * x[:, 1], x[:, 2] - x[:, 3])).astype(float)
    y[2, 0] = np.nan
    ids = np.array([f"p{i}" for i in range(len(x))])
    full = Profiles(x, ids, ids, np.repeat(["a", "b"], 24), np.array([f"G{i+1}" for i in range(6)]),
                    np.array(["mapped", "unmapped"]))
    return full, y


def test_signed_flux_monotone_gradient_and_unsigned_control():
    graph = compile_graph(REGISTRY, ["M", None], {"G1": 0, "G2": 1, "G3": 2})
    assert graph.edges == ((0, 0, 2.), (0, 1, -1.))
    layer = SignedFlux(3, 2, graph).double()
    x = torch.zeros(1, 3, dtype=torch.float64, requires_grad=True)
    y = layer(x)
    y[0, 0].backward()
    assert x.grad[0, 0] > 0 and x.grad[0, 1] < 0
    assert torch.isfinite(layer.edge_weight.grad).all()
    assert y[0, 1] == 0
    assert layer(torch.tensor([[1., 0., 0.]], dtype=x.dtype))[0, 0] > y[0, 0]
    assert layer(torch.tensor([[0., 1., 0.]], dtype=x.dtype))[0, 0] < y[0, 0]
    assert SignedFlux(3, 2, graph, unsigned=True).double()(torch.tensor([[0., 1., 0.]], dtype=x.dtype))[0, 0] > 0


def test_shared_model_uses_full_width_projection_and_gradient():
    graph = compile_graph(REGISTRY, ["M", None], {"G1": 0, "G2": 1, "G3": 2})
    model = FluxRankNet(19_062, 2, graph=graph)
    assert isinstance(model.input, torch.nn.Linear)
    assert model.input.weight.shape == (128, 19_062)
    y, z = model(torch.ones(3, 19_062))
    assert (y.shape, z.shape) == ((3, 2), (3, 32))
    y.square().sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert model.flux.edge_weight.grad.abs().sum() > 0


def test_flux_fit_has_no_overlap_and_selection_is_query_independent():
    torch.set_num_threads(2)
    full, y = example()
    fitting, query = full.take(slice(0, 36)), full.take(slice(36, None))
    config = FluxConfig(steps=3)
    kw = dict(registry=REGISTRY, parents=("M", None), arms=("fluxrank",), strategy="donor",
              device="cpu", seeds=(3019,), grids={"fluxrank": (config,)}, scale="none")
    with pytest.raises(ValueError, match="donor"):
        fit_predict(fitting, y[:36], replace(query, donor=fitting.donor[:12]), **kw)
    changed = replace(query, x=np.flip(query.x, 0).copy() * 1e4)
    a, info = fit_predict(fitting, y[:36], query, **kw)
    b, repeat = fit_predict(fitting, y[:36], query, **kw)
    _, other = fit_predict(fitting, y[:36], changed, **kw)
    assert info == repeat == other
    np.testing.assert_array_equal(a["fluxrank"], b["fluxrank"])
    assert np.isfinite(a["fluxrank"]).all()
    view = RNAView.fit(fitting.x, "log", 2, [2])
    assert 2 in view.index and abs(view.transform(changed.x)).max() <= 6


def test_fluxrank_overfits_two_small_cohorts_in_50_steps():
    torch.set_num_threads(2)
    full, y = example()
    fictitious_query = replace(full, sample=np.char.add("q", full.sample), donor=np.char.add("q", full.donor))
    config = FluxConfig(view="log", steps=50, gene_dropout=0, dropout=0, noise=0,
                        coral=0, anchor=.1, learning_rate=.01, weight_decay=0)
    p, _ = train_once(full, y, fictitious_query, config=config, arm="fluxrank", registry=REGISTRY,
                      parents=("M", None), seed=3019, device="cpu")
    for cohort in ("a", "b"):
        for j in range(y.shape[1]):
            ok = (full.study == cohort) & np.isfinite(y[:, j])
            assert spearmanr(y[ok, j], p[ok, j]).statistic > .95


def test_query_payload_rejected_and_export_immutable(tmp_path):
    data, y = example()
    query = tmp_path / "query.npz"
    arrays = {key: getattr(data, key) for key in inspect.signature(Profiles).parameters if key != "tokens"}
    np.savez(query, **arrays, y=y)
    with pytest.raises(ValueError, match="RNA-only"):
        read_packet(query, fitting=False)
    info = dict(git_sha="0" * 40, seed=3019, inner_cv_scores={}, selected_hyperparams={},
                trainable_params=1, gpu_model="CPU", wall_seconds=0, query_outcomes_read=0)
    path = tmp_path / "new"
    seal(path, data, {"predictions": y}, info)
    np.testing.assert_array_equal(read_sealed(path, data)["predictions"], y)
    with pytest.raises(FileExistsError):
        seal(path, data, {"predictions": y}, info)
    with (path / "predictions.npz").open("ab") as stream:
        stream.write(b"tampered")
    with pytest.raises(ValueError, match="fingerprint"):
        read_sealed(path, data)
    with pytest.raises(ValueError, match="archive"):
        seal(tmp_path / "course_benchmark" / "results" / "new", data, {"predictions": y}, info)


def test_residual_base_deletes_all_specimens_of_each_donor():
    from sklearn.linear_model import Ridge

    full, y = example()
    fit, query = full.take(slice(0, 36)), full.take(slice(36, None))
    fit = replace(fit, donor=np.repeat(fit.donor[::2], 2))
    a, b, _ = features(fit.x, query.x, "log")
    a, b = a.astype(float) / a.shape[1] ** .5, b.astype(float) / a.shape[1] ** .5
    training, test = _ridge_offset(fit, y[:36], query, 8, view="log", alpha=.25)
    for col in range(y.shape[1]):
        rows = np.isfinite(y[:36, col])
        weights = np.zeros(len(fit.donor))
        weights[rows] = _source_weights(fit.study[rows], fit.donor[rows])
        for donor in np.unique(fit.donor[rows]):
            hold = rows & (donor == fit.donor)
            keep = rows & ~hold
            model = Ridge(alpha=.25).fit(a[keep], y[:36, col][keep], sample_weight=weights[keep])
            np.testing.assert_allclose(training[hold, col], model.predict(a[hold]), atol=5e-7)
        model = Ridge(alpha=.25).fit(a[rows], y[:36, col][rows], sample_weight=weights[rows])
        np.testing.assert_allclose(test[:, col], model.predict(b), atol=5e-7)


def test_signed_branch_ignores_gene_dropout_and_is_exempt_from_decay():
    graph = compile_graph(REGISTRY, ["M", None], {"G1": 0, "G2": 1, "G3": 2})
    model = FluxRankNet(3, 2, graph=graph, gene_dropout=1., dropout=0., noise=.5)
    torch.testing.assert_close(torch.nn.functional.softplus(model.flux.edge_weight), torch.full((2,), .1))
    torch.testing.assert_close(model.flux_gate, torch.full((2,), .05))
    x = torch.tensor([[.8, -1., .1], [.2, -.1, .5]])
    pred, _ = model(x)
    zero, _ = model(torch.zeros_like(x))
    torch.testing.assert_close(pred - zero, .05 * model.flux(x))
    optimizer = adamw(model, FluxConfig(weight_decay=.12))
    decay = {id(p): g["weight_decay"] for g in optimizer.param_groups for p in g["params"]}
    assert len(decay) == len(list(model.parameters()))
    for name, parameter in model.named_parameters():
        module = model.get_submodule(name.rpartition(".")[0])
        exempt = name.startswith("flux") or name.endswith("bias") or isinstance(module, torch.nn.LayerNorm)
        expected = .01 if name == "flux_gate" else (0. if exempt else .12)
        assert decay[id(parameter)] == expected


def test_warmup_cosine_and_crossed_selection_grid():
    opt = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=.01)
    schedule = cosine_schedule(opt, 200)
    lr = [opt.param_groups[0]["lr"]]
    for _ in range(200):
        opt.step()
        schedule.step()
        lr.append(opt.param_groups[0]["lr"])
    assert np.all(np.diff(lr[:20]) > 0)
    assert lr[20] == pytest.approx(.01)
    assert np.all(np.diff(lr[20:]) < 0)
    assert lr[-1] == pytest.approx(0.)
    grid = options("fluxrank")
    assert len(grid) == 4
    assert {replace(c, view="log") for c in grid if c.view == "rank"} == {c for c in grid if c.view == "log"}
    assert validation_checkpoints(grid[0]) == (60, 100, 150, 200)


def test_selected_checkpoint_uses_inner_folds(monkeypatch):
    import metacompass.nextgen_fluxrank as module

    full, y = example()
    fit, query = full.take(slice(0, 36)), full.take(slice(36, None))
    calls = []
    def fake(a, y_train, b, *, config, checkpoints, **kwargs):
        assert not set(a.donor) & set(b.donor)
        calls.append((config.steps, checkpoints))
        ideal = y[np.asarray([int(s[1:]) for s in b.sample])]
        return {step: ideal if step == 60 else -ideal for step in checkpoints}, {"trainable_params": 0}
    monkeypatch.setattr(module, "train_checkpoints", fake)
    _, info = fit_predict(fit, y[:36], query, registry=REGISTRY, parents=("M", None), arms=("fluxrank",),
                          strategy="donor", device="cpu", seeds=(1,), grids={"fluxrank": (FluxConfig(),)})
    assert info["selected_hyperparams"]["fluxrank"]["checkpoint"] == 60
    assert calls == [(200, (60, 100, 150, 200))] * 3 + [(200, (60,))]

def test_flux_normalizes_signed_rows_before_readout():
    from models.metabolic_fluxrank import FluxGraph

    graph = FluxGraph((0, 1, 2), ((0, 0, 3.), (0, 1, -4.), (1, 2, 500.)))
    model = SignedFlux(3, 3, graph)
    torch.testing.assert_close(model.coefficient, torch.tensor([.6, -.8, 1.]))
    torch.testing.assert_close(model(torch.ones(1, 3)), torch.tensor([[-.02, .1, 0.]]))


def test_residual_delegates_view_and_penalty_to_reference_inner_folds(monkeypatch):
    import metacompass.nextgen_fluxrank as module

    full, y = example()
    fit, query = full.take(slice(0, 36)), full.take(slice(36, None))
    def select(x, a, donor, inherited):
        np.testing.assert_array_equal(donor, fit.donor)
        assert not inherited and not np.intersect1d(donor, query.donor).size
        return ("rank", 8.), False
    original = module._ridge_offset
    def offset(*args, **kw):
        assert kw == {"view": "rank", "alpha": 8.}
        return original(*args, **kw)
    monkeypatch.setattr(module, "choose_ridge", select)
    monkeypatch.setattr(module, "_ridge_offset", offset)
    pred, info = train_once(fit, y[:36], query, config=FluxConfig(steps=3, gain=0), arm="residual",
                             registry=REGISTRY, parents=("M", None), seed=3019, device="cpu")
    assert np.isfinite(pred).all() and info["ridge_view"] == "rank" and info["ridge_alpha"] == 8.
