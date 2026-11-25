"""Synthetic CPU/MPS operator, gradient and update parity checks."""

import copy

import pytest
import torch

from metacompass.foundation import masked_reconstruction
from models.clinical_research import ClinicalResidual
from models.proteomic_transfer import ContrastiveVAEBaseline, ProteinStudent, ProteinTeacher, masked_huber, paired_contrastive
from models.research import HierarchicalMetabolicTower
from models.compass_adapter import resolve_device


@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_stages_forward_backward_and_update(device):
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("Metal unavailable in this process")
    assert resolve_device(device) == device
    torch.manual_seed(21)
    torch.use_deterministic_algorithms(True)
    registry = {"genes": ["A","B","C","D"], "pathways": [{"genes":["A","B","C"]},{"genes":["B","D"]}],
                "enzymes": {"1": ["A","B"], "2": ["B","D"]}}
    tower = HierarchicalMetabolicTower(registry, width=8, gene_width=4, layers=2, heads=2, dropout=0)
    teacher = ProteinTeacher(4, 8)
    student = ProteinStudent(8, tower.gene_path, 2, 8, 1)
    vae = ContrastiveVAEBaseline(4, 8)
    head = ClinicalResidual(8, 8, 2, True, torch.ones(3,2))
    with torch.no_grad():
        head.alpha_metabolic.fill_(.2)
        head.alpha_interaction.fill_(.2)
    bundle = (tower, teacher, student, vae, head)
    x, y, base, immune = torch.randn(5, 4), torch.randn(5, 4), torch.randn(5), torch.randn(5, 3, 32)
    y[0, 0] = torch.nan
    mask = torch.ones_like(x, dtype=torch.bool)
    holdout = mask.clone()
    holdout[:, ::2] = False

    def run(modules, location):
        a, b, c, d, e = (m.to(location).train() for m in modules)
        xx, yy, obs, hold, bb, ii = (v.to(location) for v in (x, y, mask, holdout, base, immune))
        pred, tokens = a(xx, obs, hold)
        objective_a = masked_reconstruction(pred, xx, hold)
        prof = b(yy, yy.isfinite())
        abundance, residual, program, embed = c(tokens, 1)
        dec, kl = d.decode(d.project_rna(xx))
        objective_b = sum((masked_huber(prof, yy), masked_huber(abundance, yy),
                           masked_huber(residual, yy), masked_huber(dec, yy), kl,
                           program.square().mean(), paired_contrastive(embed, b.embed(yy, yy.isfinite()), .2)))
        logits, _, _ = e(bb, ii, tokens)
        objective_c = logits.square().mean()
        loss = objective_a + objective_b + objective_c
        params = [p for m in modules for p in m.parameters()]
        opt = torch.optim.AdamW(params, lr=.001)
        loss.backward()
        old = a.gene.detach().clone()
        gradients = [a.gene.grad.detach().cpu(), c.gene_loadings.grad.detach().cpu(),
                     e.alpha_interaction.grad.detach().cpu()]
        opt.step()
        assert torch.isfinite(a.gene).all() and not torch.equal(a.gene, old)
        assert a.gene.device.type == location
        # Stage D keeps FP64 subtraction on CPU while rerunning its neural path on the selected device.
        x2 = xx.clone()
        x2[:, 0] *= 2
        with torch.no_grad():
            _, m, it = e(bb, ii, a.encode(x2, obs))
            sensitivity_score = (bb.cpu().double() + m.cpu().double() + it.cpu().double()).sigmoid()
        return [objective_a.detach().cpu(), objective_b.detach().cpu(), objective_c.detach().cpu(),
                *gradients, a.gene.detach().cpu(), sensitivity_score]

    expected = run(copy.deepcopy(bundle), "cpu")
    actual = run(copy.deepcopy(bundle), device)
    for a, b in zip(expected, actual, strict=True):
        torch.testing.assert_close(a, b, rtol=3e-3, atol=3e-5)


def test_collapsed_enzyme_edges_equal_nested_averages():
    registry = {"genes":["A","B","C"], "pathways":[{"genes":["A","B"]},{"genes":["B","C"]}],
                "enzymes":{"1": ["A","B"], "2":["B","C"]}}
    model = HierarchicalMetabolicTower(registry, 8, 4, 1, 2)
    genes = torch.randn(3, 3, 4)
    reference = torch.stack(((genes[:, :2].mean(1) + model.enzyme[0] + genes[:,1] + model.enzyme[1]) / 2,
                             (genes[:,1] + model.enzyme[0] + genes[:,1:].mean(1) + model.enzyme[1]) / 2), dim=1)
    collapsed = model.enzyme_path_gene @ genes + model.path_enzyme_weight @ model.enzyme
    torch.testing.assert_close(collapsed, reference)


def test_frozen_proteomic_tokens_metal_parameter_gradients():
    if not torch.backends.mps.is_available():
        pytest.skip("Metal unavailable in this process")
    torch.manual_seed(127)
    registry = {"genes": ["A", "B"], "pathways": [{"genes": ["A", "B"]}] * 44,
                "enzymes": {"1": ["A", "B"]}}
    tower = HierarchicalMetabolicTower(registry, 384, 4, 1, 8, 0)
    student = ProteinStudent(384, tower.gene_path, 2, 32, 2)
    tokens = torch.randn(24, 44, 384)
    for unfreeze in (False, True):
        gradients = []
        for device in ("cpu", "mps"):
            a = copy.deepcopy(tower).to(device)
            b = copy.deepcopy(student).to(device)
            source = tokens.to(device)
            if unfreeze:
                source = a.final_layer(source)
            b.adapt(source).square().mean().backward()
            weights = [b.adapter[0].weight, b.adapter[0].bias]
            if unfreeze:
                weights.extend([a.context.layers[-1].norm1.weight, a.context.layers[-1].norm1.bias])
            gradients.append([weight.grad.cpu() for weight in weights])
        for expected, actual in zip(*gradients, strict=True):
            assert expected.norm() > 0 and actual.isfinite().all()
            torch.testing.assert_close(expected, actual, rtol=3e-3, atol=3e-5)
