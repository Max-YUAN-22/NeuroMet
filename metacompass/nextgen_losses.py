"""Masked cohort-balanced objectives for cross-donor rank prediction."""
from itertools import combinations

import torch
from torch.nn import functional as F


def _center(x, valid, n):
    visible = torch.where(valid, x, 0.)
    return torch.where(valid, visible - visible.sum(0) / n.clamp_min(1), 0.)


def within_cohort_pearson_loss(pred, y, study, minimum=8, eps=1e-6):
    losses = []
    for c in torch.unique(study):
        rows = study == c
        a, b = pred[rows], y[rows]
        ok = torch.isfinite(b)
        n = ok.sum(0)
        a, b = _center(a, ok, n), _center(b, ok, n)
        avar, bvar = a.square().sum(0), b.square().sum(0)
        keep = (n >= minimum) & (bvar > eps * eps)
        if keep.any():
            denom = avar[keep].clamp_min(eps * eps).sqrt() * bvar[keep].sqrt()
            corr = (a[:, keep] * b[:, keep]).sum(0) / denom
            losses.append((1 - corr).mean())
    return torch.stack(losses).mean() if losses else pred.sum() * 0.


def masked_huber(pred, y, study):
    losses = []
    for c in torch.unique(study):
        rows = study == c
        valid = torch.isfinite(y[rows])
        if valid.any():
            losses.append(F.huber_loss(pred[rows][valid], y[rows][valid]))
    return torch.stack(losses).mean() if losses else pred.sum() * 0.


def within_cohort_rank_loss(pred, y, study, minimum=8, margin=.1):
    """Full within-study pairwise ranking on observed, non-tied target pairs."""
    losses = []
    for c in torch.unique(study):
        rows = study == c
        a, b = pred[rows], y[rows]
        keep = torch.isfinite(b).sum(0) >= minimum
        a, b = a[:, keep], b[:, keep]
        if not b.numel():
            continue
        i, j = torch.triu_indices(len(b), len(b), offset=1, device=b.device)
        # Bound each pairwise intermediate even on wide assays.
        total = a.new_zeros(a.shape[1])
        count = torch.zeros(a.shape[1], dtype=torch.long, device=a.device)
        for ii, jj in zip(i.split(2048), j.split(2048), strict=True):
            delta = b[ii] - b[jj]
            valid = torch.isfinite(delta) & (delta != 0)
            direction = torch.where(valid, delta.sign(), 0.)
            loss = F.relu(margin - direction * (a[ii] - a[jj]))
            total = total + torch.where(valid, loss, 0.).sum(0)
            count = count + valid.sum(0)
        if (count > 0).any():
            losses.append((total[count > 0] / count[count > 0]).mean())
    return torch.stack(losses).mean() if losses else pred.sum() * 0.


def coral_loss(latent, study):
    moments = []
    for c in torch.unique(study):
        a = latent[study == c]
        if len(a) >= 2:
            mean = a.mean(0)
            centered = a - mean
            moments.append((mean, centered.T @ centered / (len(a) - 1)))
    losses = [(ma - mb).square().mean() + .25 * (ca - cb).square().mean()
              for (ma, ca), (mb, cb) in combinations(moments, 2)]
    return torch.stack(losses).mean() if losses else latent.sum() * 0.
