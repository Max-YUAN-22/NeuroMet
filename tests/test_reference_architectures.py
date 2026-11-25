"""Tests for reference-inspired membership, masking and matched fusion."""
import pytest
import torch

from metacompass.reference_clinical import GatedCrossAttention
from models.reference_metabolic import LocalMembership, ReferenceStudent


@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_reference_encoder_and_clinical_backward(device):
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("Requires native MPS")
    torch.manual_seed(97)
    genes = torch.tensor([[1., 1., 0], [0, 1., 1.]])
    masks = genes, torch.eye(2), genes
    x = torch.randn(8, 3, device=device)
    seen = torch.ones_like(x, dtype=torch.bool)
    seen[:, 1] = False
    hist = torch.randn(8, 2, 12, device=device)
    for kind in ("fixed", "sparse", "dynamic"):
        net = ReferenceStudent(masks, 12, 16, 2, 2, kind).to(device)
        net.eval()
        z = net.tokens(x, seen, hist)
        other = net.tokens(x.masked_fill(~seen, 3000), seen, hist)
        torch.testing.assert_close(z, other)
        z.square().mean().backward()
        if kind == "sparse":
            grad = net.encoder.direct.log_weights.grad
            assert not grad.masked_select(~genes.bool().to(device)).any()
            assert grad.abs().sum() > 0
        if kind == "dynamic":
            assert net.encoder.gate[0].weight.grad.abs().sum() > 0
            assert net.encoder.module_gate.weight.grad.isfinite().all()
    c = GatedCrossAttention(16, 16, 2, torch.zeros(5, 2)).to(device)
    fit = torch.randn(8, device=device)
    logit, pathway = c(fit, z.detach(), torch.randn(8, 5, 32, device=device))
    assert torch.equal(logit, fit)
    assert not pathway.any()
    logit.square().mean().backward()
    assert c.readout.grad.abs().sum() > 0


def test_missing_or_unconnected_features_have_zero_pool_gradient():
    pooled = LocalMembership(torch.tensor([[1., 0., 1.]]), True)
    x = torch.randn(2, 3, 8, requires_grad=True)
    y, observed = pooled(x, torch.tensor([[True,True,False],[False,True,False]]))
    assert observed.tolist() == [[True],[False]]
    y.square().mean().backward()
    assert not x.grad[:,1:].any()
