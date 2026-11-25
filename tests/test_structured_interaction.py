"""Synthetic local-routing and gradient regression tests."""
import numpy as np
import torch

from models.structured_interaction import InteractionEncoder, MembershipPool, PathSpecificHead, StructuredProteinTeacher


def test_masked_protein_values_cannot_influence_teacher():
    torch.manual_seed(9)
    mask = torch.tensor([[1., 0, 1], [0, 1, 1]])
    teacher = StructuredProteinTeacher(mask, torch.eye(2), mask, 16, 1).eval()
    p = torch.tensor([[2., 500., 3.], [0., 1., 3.]])
    visible = torch.tensor([[True, False, True], [False, False, False]])
    with torch.no_grad():
        first = teacher.encode(p, visible)
        second = teacher.encode(p.masked_fill(~visible, float("nan")), visible)
    assert all(torch.equal(a, b) for a, b in zip(first, second, strict=True))
    assert not first[1][1].any()
    assert not first[2][1].any()


def test_local_weights_depend_on_visible_values_and_have_gradients():
    pool = MembershipPool(torch.ones(1, 3), 2)
    p = torch.tensor([[[1., 0], [0, 1.], [2., 3.]]], requires_grad=True)
    value, mask = pool(p, torch.tensor([[True, True, False]]))
    value.square().mean().backward()
    assert mask.item()
    assert pool.logit.weight.grad.norm() > 0
    assert torch.equal(p.grad[:, 2], torch.zeros_like(p.grad[:, 2]))


def test_masking_both_modalities_and_path_gradient():
    torch.manual_seed(9)
    net = InteractionEncoder(8, 6, 16, 2, torch.zeros(3, 4)).eval()
    x, i, p = torch.randn(4, 3, 8), torch.randn(4, 4, 32), torch.randn(4, 3, 6)
    mask = torch.tensor([[True, False, False]]).expand(4, -1)
    first, attention = net(i, x, p, mask, True)
    second, _ = net(i, x + mask[..., None] * 1000, p - mask[..., None] * 1000, mask, True)
    torch.testing.assert_close(first, second)
    assert attention.shape == (4, 4, 3, 4)
    head = PathSpecificHead(16, 8, 3, "conditional")
    base = torch.randn(4)
    total, paths = head(base, first, i)
    assert torch.equal(total, base)
    assert not paths.any()
    total.square().mean().backward()
    assert head.readout.grad.norm() > 0


def test_synthetic_ordered_bilinear_interaction():
    torch.manual_seed(203)
    torch.set_num_threads(2)
    x = torch.randn(240, 2, 1)
    i = torch.zeros(240, 1, 32)
    i[:, 0, 0] = torch.randn(240)
    base = torch.zeros(240)
    target = ((x[:, 0, 0] - x[:, 1, 0]) * i[:, 0, 0] > 0).float()
    trained = []
    for kind in ("additive", "bilinear"):
        model = PathSpecificHead(1, 12, 2, kind)
        optim = torch.optim.Adam(model.parameters(), lr=.03)
        for _ in range(100):
            optim.zero_grad()
            score, _ = model(base[:180], x[:180], i[:180])
            torch.nn.functional.binary_cross_entropy_with_logits(score, target[:180]).backward()
            optim.step()
        with torch.no_grad():
            score = model(base[180:], x[180:], i[180:])[0]
            trained.append(float(((score >= 0) == target[180:]).float().mean()))
    assert trained[1] > .85 and trained[1] - trained[0] > .22, np.round(trained, 3)


def test_structured_teacher_and_interaction_mps_step():
    import pytest

    if not torch.backends.mps.is_available():
        pytest.skip("Requires native MPS")
    membership = torch.tensor([[1., 1., 0], [0, 1., 1.]])
    teacher = StructuredProteinTeacher(membership, torch.eye(2), membership, 16, 1).to("mps")
    model = InteractionEncoder(8, 16, 16, 1, torch.zeros(2, 3)).to("mps")
    p = torch.randn(4, 3, device="mps")
    m = torch.ones_like(p, dtype=torch.bool)
    before = model.path_id.detach().clone()
    opt = torch.optim.AdamW([*teacher.parameters(), *model.parameters()], lr=.01)
    tokens = teacher.encode(p, m)[0]
    latent, weights = model(torch.randn(4, 3, 32, device="mps"), torch.randn(4, 2, 8, device="mps"),
                            tokens, torch.zeros(4, 2, dtype=torch.bool, device="mps"), diagnostics=True)
    (latent[..., 0].square().mean() + weights[..., 0].mean()).backward()
    assert teacher.modules_from_protein.logit.weight.grad.isfinite().all()
    assert model.layers[0].metabolic_reads.in_proj_weight.grad.isfinite().all()
    opt.step()
    assert not torch.equal(model.path_id, before)


def test_vectorized_bootstrap_matches_rank_statistics_at_ties():
    from data_pipeline.compass_cohorts import binary_metrics
    from metacompass.structured_clinical import bootstrap_counts, bootstrap_scores

    target = np.array([0, 1, 1, 0, 1, 0])
    probabilities = np.array([.3, .4, .2, .4, .5, .4])
    weights = bootstrap_counts(target, 22, 30)
    result = bootstrap_scores(target, probabilities, weights)
    expected = []
    for counts in weights:
        ix = np.repeat(np.arange(len(target)), counts)
        metrics = binary_metrics(target[ix], probabilities[ix])
        expected.append((metrics["auroc"], metrics["auprc_average_precision"]))
    np.testing.assert_allclose(result, expected)
