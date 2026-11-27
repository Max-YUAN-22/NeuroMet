import numpy as np
from scipy.stats import pearsonr
import torch

from metacompass.nextgen_losses import coral_loss, within_cohort_pearson_loss, within_cohort_rank_loss


def test_pearson_matches_scipy_and_ignores_between_study_shifts():
    rng = np.random.default_rng(47)
    y = rng.normal(size=(24, 3))
    p = y + rng.normal(size=y.shape)
    y[[1, 14], 0] = np.nan
    y[:12, 2] = 1
    studies = torch.tensor([0] * 12 + [1] * 12)
    expected = []
    for start in (0, 12):
        pairs = []
        for col in range(3):
            a, b = p[start:start + 12, col], y[start:start + 12, col]
            ok = np.isfinite(b)
            if np.ptp(b[ok]):
                pairs.append(1 - pearsonr(a[ok], b[ok]).statistic)
        expected.append(np.mean(pairs))
    result = within_cohort_pearson_loss(torch.tensor(p), torch.tensor(y), studies)
    np.testing.assert_allclose(result, np.mean(expected), atol=1e-12)
    p[12:] += 30
    y[:12] -= 17
    torch.testing.assert_close(within_cohort_pearson_loss(torch.tensor(p), torch.tensor(y), studies), result)


def test_constant_prediction_gradients_and_pairwise_order():
    y = torch.arange(16, dtype=torch.float64).reshape(16, 1)
    y[3] = torch.nan
    p = torch.ones_like(y, requires_grad=True)
    study = torch.zeros(16, dtype=torch.long)
    within_cohort_pearson_loss(p, y, study).backward()
    assert torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
    predicted = torch.nan_to_num(y)
    assert within_cohort_rank_loss(predicted, y, study) == 0
    assert within_cohort_rank_loss(-predicted, y, study) > 0


def test_coral_same_distribution_and_nonzero_shift():
    a = torch.randn((16, 3), generator=torch.Generator().manual_seed(1))
    study = torch.tensor([0] * 16 + [1] * 16)
    values = torch.cat((a, a.flip(0))).requires_grad_()
    loss = coral_loss(values, study)
    assert loss.item() < 1e-12
    loss.backward()
    assert torch.isfinite(values.grad).all()
    assert coral_loss(torch.cat((a, a * 2 + 1)), study) > .5
