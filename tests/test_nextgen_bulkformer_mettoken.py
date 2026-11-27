from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from metacompass import v8_upstream
from metacompass.nextgen_bulkformer_mettoken import (
    Settings, aligned_expression, extract, fit_models, metabolic_positions, source_axis,
)
from metacompass.nextgen_data import Profiles
from models.metabolic_bulkformer_mettoken import BulkFormerMetToken, MetabolicContext, MetTokenReadout

VOCAB = ("ENSG000001", "ENSG000002", "ENSG000003")
REGISTRY = {"genes": {VOCAB[0]: {}, VOCAB[2]: {}}}


class TinyBackbone(nn.Module):
    def __init__(self, lora):
        super().__init__()
        self.config = SimpleNamespace(dim=5)
        base = nn.Linear(1, 5)
        self.map = v8_upstream.LoRA(base, 2) if lora else base.requires_grad_(False)

    def forward(self, expression, *, return_gene_embeddings):
        assert return_gene_embeddings
        return {"gene_embeddings": self.map(expression[..., None])}


def data():
    rng = np.random.default_rng(21)
    x = rng.uniform(.1, 3, size=(48, 3)).astype(np.float32)
    x[0, 2] = np.nan
    y = np.nan_to_num(x[:, [0, 2]])
    sample = np.asarray([f"p{i}" for i in range(48)])
    full = Profiles(x, sample, sample, np.repeat(["r1", "r2", "q"], [18, 18, 12]),
                    np.array(VOCAB), np.array(["t1", "t2"]))
    return full.take(slice(36)), y[:36], full.take(slice(36, None))


def test_gene_axis_subset_and_frozen_cache_exact_visibility():
    fit, _, _ = data()
    positions = metabolic_positions(VOCAB, REGISTRY)
    np.testing.assert_array_equal(positions, [0, 2])
    np.testing.assert_array_equal(source_axis(np.array(["A", "B", VOCAB[2]]), VOCAB,
                                              {"A": VOCAB[0], "B": VOCAB[0]}), [-1, -1, 2])
    x = aligned_expression(fit, VOCAB, {}, "log1p")
    np.testing.assert_allclose(x.numpy()[1:], fit.x[1:], atol=2e-7)
    base = TinyBackbone(False)
    result = extract(base, x, positions, device=torch.device("cpu"), precision="float32", batch=8, groups=([0],))
    assert result.context.shape == (36, 2, 5)
    assert result.pooled.shape == (36, 10)
    assert result.global_mean.shape == (36, 5)
    assert not result.observed[0, 1] and (result.context[0, 1] == 0).all()
    np.testing.assert_allclose(result.pooled[0, :5], result.pooled[0, 5:])
    assert np.isfinite(result.global_mean).all()


def test_attention_ignores_missing_token_payload_and_lora_trains():
    device = torch.device("cpu")
    base = TinyBackbone(True)
    model = BulkFormerMetToken(MetabolicContext(base, [0, 2]), MetTokenReadout(5, 2, width=4)).to(device)
    model.train()
    assert not base.training
    x = torch.tensor([[1., 0., -10.], [2., 0., 4.]])
    pred, latent = model(x)
    pred.square().sum().backward()
    assert latent.shape == (2, 4)
    assert base.map.base.weight.grad is None
    assert base.map.out_projection.weight.grad.abs().sum() > 0
    tokens, mask = model.context(x)
    reference = model.readout(tokens, mask)[0]
    poisoned = tokens.masked_fill(~mask[..., None], torch.inf)
    torch.testing.assert_close(model.readout(poisoned, mask)[0], reference)
    assert torch.isfinite(model.readout(tokens, torch.zeros_like(mask))[0]).all()


@pytest.mark.parametrize("mode", ["frozen", "lora"])
def test_fit_uses_fresh_fold_models_and_never_selects_on_query(mode, monkeypatch):
    torch.set_num_threads(2)
    fit, y, query = data()
    loaded = []
    def load(directory, device, *, mode, rank, last, targets):
        loaded.append((mode, rank, last, targets))
        return TinyBackbone(mode == "lora"), VOCAB, {"mode": mode, "pinned": True}
    monkeypatch.setattr(v8_upstream, "load", load)
    settings = Settings(checkpoints=(2, 4), width=4, decay=(.05,), batch=8, block=18)
    kwargs = dict(weights=None, registry=REGISTRY, mapping={}, unit="log1p", mode=mode, config=settings,
                  strategy="study", seeds=(3019,), device=torch.device("cpu"), precision="float32")
    pred, info = fit_models(fit, y, query, **kwargs)
    assert all(v.shape == (len(query.x), 2) and np.isfinite(v).all() for v in pred.values())
    assert len(info["inner_cv_scores"]) == 2 and all(len(r["fold_rho"]) == 2 for r in info["inner_cv_scores"])
    assert loaded == [(mode, 8, 2, "attention")] * (4 if mode == "lora" else 1)
    other, receipt = fit_models(fit, y, replace(query, x=query.x * 2), **kwargs)
    assert info == receipt
    assert any(not np.allclose(v, other[k]) for k, v in pred.items())
    with pytest.raises(ValueError, match="donor"):
        fit_models(fit, y, replace(query, donor=fit.donor[:len(query.x)]), **kwargs)
