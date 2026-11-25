"""Check sparse support, local decoding, and native clinical projection."""
import numpy as np
import pytest
import torch

from metacompass.architecture_clinical import fit_readout, prepare_features
from metacompass.architecture_evaluation import representation_capacity
from models.pathway_routing import HierarchicalStudent, PathwayPool, PathwayProteinHead


@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_pool_is_missingness_aware_and_cannot_learn_off_registry_edges(device):
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    torch.manual_seed(44)
    mask = torch.as_tensor([[1., 0., 0.], [0., 1., 1.]], device=device)
    pool = PathwayPool(mask).to(device)
    v = torch.randn(3, 3, 16, device=device).requires_grad_(True)
    seen = torch.as_tensor([[1, 1, 1], [0, 0, 0], [0, 1, 1]], dtype=torch.bool, device=device)
    z = pool(v, v, seen)
    assert z.shape == (3, 2, 16)
    torch.testing.assert_close(z[0, 0], v[0, 0])
    assert not z[1].count_nonzero()
    assert not z[2, 0].count_nonzero()
    z.square().sum().backward()
    assert not pool.edge_weight.grad[~mask.bool()].count_nonzero()
    assert not v.grad[~seen].count_nonzero()


def test_local_program_decoder_only_observes_its_own_slot():
    head = PathwayProteinHead(16, torch.ones(3, 12), 2, True)
    q = torch.randn(2, 12, 16, requires_grad=True)
    _, _, p, _ = head.predict_projected(q, None)
    grad, = torch.autograd.grad(p[:, 0].sum(), q)
    assert grad[:, 5].count_nonzero()
    assert not grad[:, :5].count_nonzero()
    assert not grad[:, 6:].count_nonzero()


def test_routing_arms_register_identical_parameter_shapes():
    masks = (torch.eye(8), torch.eye(8), torch.eye(8))
    static = HierarchicalStudent(masks, 16, 2, 2, False)
    adaptive = HierarchicalStudent(masks, 16, 2, 2, True)
    assert {key: p.shape for key, p in static.named_parameters()} == {
        key: p.shape for key, p in adaptive.named_parameters()}


def test_native_standardization_preserves_token_axis_and_head_budget():
    torch.manual_seed(9)
    x = torch.randn(30, 8, 40)
    labels = np.tile([0, 1], 15)
    groups = np.repeat(["A", "B", "T"], 10)
    fit = ((np.arange(30) % 10) < 6) & (groups != "T")
    test = groups == "T"
    dev = ~(fit | test)
    y, params = prepare_features(x, fit, 16, 21, native=True)
    assert y.shape == x.shape
    assert params["projection"] is None
    change = x.clone()
    change[test] *= 9
    y2, _ = prepare_features(change, fit, 16, 21, native=True)
    torch.testing.assert_close(y[fit], y2[fit], atol=0, rtol=0)
    cfg = {"native_readout":True,"clinical_head_budget":120,"threads":2,"readout_width":16,
           "structured_head_width":32,"selection_seed":97,"lr":.001,"weight_decay":.01,
           "min_delta":1e-5,"min_epochs":2,"epochs":3,"patience":2,"residual_l2":.05,
           "schedule":{"factor":.5,"patience":1,"min_lr":1e-7}}
    _,info,state,_ = fit_readout(torch.randn(30),x,labels,groups,fit,dev,test,cfg,"cpu",31)
    assert info["parameters"] == 96
    assert state["rank"] == 2


def test_patient_effective_rank_detects_a_single_shared_direction():
    v = torch.arange(5, dtype=torch.float32)[:, None, None].expand(-1, 3, 8)
    assert representation_capacity(v)["patient_effective_rank"] == pytest.approx(1.0)
    assert representation_capacity(torch.ones_like(v))["patient_effective_rank"] == 0.0
