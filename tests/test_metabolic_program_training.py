from types import SimpleNamespace

import numpy as np
import torch

from metacompass.metabolic_program_data import Tape, donor_partition
from metacompass.metabolic_program_train import (
    Settings, apply_skip_dropout, calibration_batch, calibration_panels, masked_objective,
)


def fixture(task, start):
    raw = np.full((20, 8), 1., np.float32)
    raw[-1] = np.nan
    return SimpleNamespace(label=task, task=task, y=raw, rows=np.arange(start, start+20),
                           fit=np.arange(20), calibration=np.arange(20), eligible=np.arange(8), probes=np.arange(8))


def test_global_disjoint_support_calibration_and_monitor():
    donors = np.repeat([f"donor-{d}" for d in range(100)], 3)
    fit = np.repeat(np.arange(100) > 10, 3)
    support, monitor, calibration = donor_partition(donors, fit, "0")
    reverse_support, second_monitor, reverse_calibration = donor_partition(donors, fit, "1")
    for mask in (support, monitor, calibration):
        assert mask.any()
        assert mask.reshape(-1, 3).all(1).sum() * 3 == mask.sum()
    np.testing.assert_array_equal(fit, support | monitor | calibration)
    np.testing.assert_array_equal(monitor, second_monitor)
    np.testing.assert_array_equal(support, reverse_calibration)
    np.testing.assert_array_equal(calibration, reverse_support)


def test_auxiliary_steps_preserve_exact_metabolic_tape_and_skip_empty_rows():
    families = ("abundance", "lipid", "protein", "phosphosite", "drug", "dependency", "rppa")
    by_task = {task: [fixture(task, i*20)] for i, task in enumerate(families)}
    data = SimpleNamespace(by_task=by_task, donor=np.array([f"donor-{i}" for i in range(140)]))
    solo, combined = (Tape(data, 4, 5, regime, 3019) for regime in ("met", "multi"))
    visits = [combined.get(i) for i in range(60)]
    for k, (a, rows, targets) in enumerate(item for item in visits if item[0].task in ("abundance", "lipid")):
        b, expected_rows, expected_targets = solo.get(k)
        assert a.label == b.label
        assert (rows < 19).all()
        np.testing.assert_array_equal(rows, expected_rows)
        np.testing.assert_array_equal(targets, expected_targets)
    # Restarts regenerate identical draw independent of prior sampler state.
    cold = Tape(data, 4, 5, "multi", 3019)
    np.testing.assert_array_equal(cold.get(51)[1], visits[51][1])


def test_calibration_drops_empty_panels_before_deterministic_sampling():
    a, b = fixture("abundance", 0), fixture("lipid", 20)
    references = {a.label: (np.full_like(a.y, np.nan), None), b.label: (np.zeros_like(b.y), None)}
    donor = np.array([f"donor-{i//2}" for i in range(40)])
    data = SimpleNamespace(assays={a.label: a, b.label: b}, donor=donor,
                           contract={"metabolism_development_panels": [a.label, b.label]})
    for step in range(8):
        panel, rows, cols, anchor = calibration_batch(calibration_panels(data, references), 3019, step,
                                                      Settings(batch=4, targets=5))
        assert panel is b
        assert len(set(donor[panel.rows[rows]])) == len(rows)
        assert len(cols) == 5 and np.isfinite(anchor).all()


def test_masked_ranking_and_point_loss_ignore_missing_targets():
    prediction = torch.tensor([[3., 10.], [1., 11.], [2., 12.], [4., 13.]], requires_grad=True)
    y = torch.tensor([[3., float("nan")], [1., float("nan")], [2., float("nan")], [4., float("nan")]])
    loss, point, ranked = masked_objective(prediction, y, torch.ones(4), .15)
    assert ranked.item() == 1 and point.item() == 0.
    loss.backward()
    torch.testing.assert_close(prediction.grad[:, 1], torch.zeros(4))
    empty, no_point, no_rank = masked_objective(prediction, torch.full_like(y, float("nan")), torch.ones(4), .15)
    assert empty.item() == no_point.item() == no_rank.item() == 0.


def test_residual_ranking_uses_measured_label_order():
    y = torch.tensor([[0.], [1.], [2.], [3.]])
    base = 2 * y
    residual = y - base
    weights = torch.ones(4)
    loss, point, ranked = masked_objective(residual, residual, weights, 1., base+residual, y)
    wrong, _, _ = masked_objective(residual, residual, weights, 1., base+residual)
    assert point.item() == 0. and ranked.item() == 1 and loss.item() < wrong.item()


def test_skip_dropout_preserves_evaluation_and_drops_entire_samples():
    model = torch.nn.Module()
    model.global_skip = torch.nn.Identity()
    data = torch.ones(64, 16, requires_grad=True)
    torch.manual_seed(7)
    apply_skip_dropout(model, .5)
    train = model.global_skip(data)
    assert set(train[:, 0].tolist()) == {0., 2.}
    torch.testing.assert_close(train, train[:, :1].expand_as(train))
    train.sum().backward()
    torch.testing.assert_close(data.grad, train)
    model.eval()
    torch.testing.assert_close(model.global_skip(data), data)
