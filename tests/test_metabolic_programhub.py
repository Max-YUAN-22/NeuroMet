import pytest
import torch
from torch import nn

from models.metabolic_programhub import ProgramHub, _rank_gaussian


def _model(membership=None, **kwargs):
    torch.manual_seed(4)
    if membership is None:
        membership = torch.tensor([[1., 3., 0., 0.], [0., 1., 2., 0.], [0., 0., 0., 0.]])
    return ProgramHub(membership, torch.tensor([.4, 0., 1., 0.]), torch.tensor([1., 2., 1., 0.]), 3,
                      width=12, gene_width=8, heads=3, layers=1, registers=2, rank=4, dropout=0., **kwargs)


def _inputs():
    x = torch.tensor([[0., float("nan"), 3., 2.], [float("nan")] * 4])
    descriptor = torch.tensor([[0., 1., 0.], [1., .5, 0.]])
    local = torch.tensor([[0, 2], [1, -1]])
    return x, x.isfinite(), descriptor, local


def test_gaussian_ranks_average_ties_and_ignore_masked_values():
    x = torch.tensor([[0., 0., 3., -999.], [0., 0., 0., 0.]])
    visible = torch.tensor([[True, True, True, False], [False, False, False, False]])
    actual = _rank_gaussian(x, visible)
    expected = torch.distributions.Normal(0., 1.).icdf(torch.tensor([1 / 3, 1 / 3, 5 / 6]))
    torch.testing.assert_close(actual[0, :3], expected)
    assert torch.equal(actual[~visible], torch.zeros(5))


@pytest.mark.parametrize("format", ["dense", "coo", "csr", "no_programs"])
def test_pool_accepts_sparse_and_empty_programs_with_finite_backward(format):
    incidence = torch.tensor([[1., 3., 0., 0.], [0., 1., 2., 0.], [0., 0., 0., 0.]])
    matrix = {"dense": lambda: incidence, "coo": incidence.to_sparse_coo,
              "csr": incidence.to_sparse_csr, "no_programs": lambda: incidence[:0]}[format]()
    model = _model(matrix)
    x, visible, descriptor, local = _inputs()
    x.requires_grad_()
    result = model(x, visible, descriptor, local)
    expected = torch.tensor([[.25, 2 / 3, 0.], [0., 0., 0.]]) if len(incidence) == matrix.shape[0] else x[:, :0]
    torch.testing.assert_close(result["program_coverage"], expected)
    assert result["absolute"].shape == (2, 2)
    assert torch.isfinite(result["absolute"]).all()
    result["absolute"].square().sum().backward()
    assert torch.isfinite(x.grad).all()
    assert (x.grad[~visible] == 0).all()
    assert all(parameter.grad is None or torch.isfinite(parameter.grad).all() for parameter in model.parameters())


def test_program_pool_is_gene_specific_even_with_same_scalar_statistics():
    model = _model(torch.ones(1, 4))
    x = torch.tensor([[1., 3., 0., 2.], [3., 1., 0., 2.]])
    state = model.encode(x, torch.ones_like(x, dtype=torch.bool))
    assert not torch.allclose(state.hub[0, 0], state.hub[1, 0])


def test_frozen_ridge_is_exact_at_initialization_and_residual_can_learn():
    model = _model()
    x, visible, descriptor, local = _inputs()
    anchor = torch.tensor([[-1.25, 0.], [.025, 10.]], requires_grad=True)
    cached = model.encode(x, visible)
    result = model.decode(cached, descriptor, local, ridge=anchor)
    assert torch.equal(result["prediction"], anchor)
    assert torch.equal(result["residual"], torch.zeros_like(anchor))
    result["prediction"].square().sum().backward()
    assert anchor.grad is None
    assert model.residual_heads["metabolite"].weight.grad.abs().sum() > 0
    with torch.no_grad():
        model.residual_heads["metabolite"].weight.fill_(2.)
        assert not torch.equal(model.decode(cached, descriptor, local, ridge=anchor)["prediction"], anchor)
        assert torch.equal(model.decode(cached, descriptor, local, ridge=anchor, eta=0.)["prediction"], anchor)


def test_p0_hidden_values_are_absent_from_ranks_programs_local_and_skip():
    model = _model()
    x = torch.tensor([[0., 2., 3., 2.], [3., float("nan"), 1., 4.]])
    observed = x.isfinite()
    hidden = torch.tensor([[False, True, True, False], [True, False, False, True]])
    modified = torch.where(hidden, 99_999., x)
    idx = torch.tensor([0, 1, 2, 3])
    neighbors = torch.stack((idx, idx.roll(1)), 1)
    original = model.reconstruct(x, observed, idx, hidden=hidden, local_idx=neighbors)
    perturbed = model.reconstruct(modified, observed, idx, hidden=hidden, local_idx=neighbors)
    assert torch.equal(original, perturbed)
    assert torch.equal(original, model.reconstruct(x, observed & ~hidden, idx, local_idx=neighbors))
    assert not torch.equal(original, model.reconstruct(x, observed, idx, local_idx=neighbors))


def test_target_offsets_opt_in_and_trunk_groups_are_independent():
    class Trunk(nn.Module):
        def __init__(self):
            super().__init__()
            self.groups = []

        def forward(self, h, group=None):
            self.groups.append(group)
            return h

    trunk = Trunk()
    model = _model(trunk=trunk, panels=2, targets=1)
    x, visible, descriptor, local = _inputs()
    with torch.no_grad():
        model.target_offsets.weight[0].fill_(3.)
    no_id = model(x, visible, descriptor, local, family="ptm", panel_id=0)["absolute"]
    unknown = model(x, visible, descriptor, local, family="ptm", panel_id=0,
                    target_id=torch.tensor([-1, 0]))["absolute"]
    torch.testing.assert_close(no_id[:, 0], unknown[:, 0])
    assert not torch.equal(no_id[:, 1], unknown[:, 1])
    model.reconstruct(x, visible, torch.tensor([1]), hidden=torch.zeros_like(visible))
    assert trunk.groups == ["protein", "protein", None]


def test_invalid_expression_and_membership_fail_explicitly():
    with pytest.raises(ValueError, match="nonnegative"):
        _model(torch.tensor([[-1., 0., 0., 0.]]))
    model = _model()
    with pytest.raises(ValueError, match="infinity"):
        model.encode(torch.full((1, 4), float("inf")), torch.zeros(1, 4, dtype=torch.bool))
