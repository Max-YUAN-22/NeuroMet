"""Pathway-local and shared trans-tissue components for protein prediction."""
import torch
from torch import nn

from models.pathway_routing import PathwayProteinHead


class MultiscaleProteinHead(PathwayProteinHead):
    def __init__(self, width, membership, studies, rank=48):
        super().__init__(width, membership, studies, local_programs=True)
        self.trans = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, rank), nn.GELU())
        self.trans_loadings = nn.Parameter(torch.zeros(2, len(membership), rank))

    def predict_projected(self, pathways, study):
        direct, residual, programs, global_token = super().predict_projected(pathways, study)
        shared = self.trans(pathways.mean(dim=1))
        effects = torch.einsum("bf,ogf->obg", shared, self.trans_loadings)
        return direct + effects[0], residual + effects[1], programs, global_token


def masked_rank_loss(prediction, target, min_count=8):
    """A differentiable within-study, within-protein correlation surrogate."""
    observed = target.isfinite()
    support = observed.sum(0)
    target = torch.where(observed, target, 0)
    prediction = torch.where(observed, prediction, 0)
    p = (prediction - prediction.sum(0) / support.clamp_min(1)) * observed
    y = (target - target.sum(0) / support.clamp_min(1)) * observed
    yp = y.square().sum(0)
    eligible = (support >= min_count) & (yp > 1e-6)
    rho = (p * y).sum(0) / (p.square().sum(0) * yp).clamp_min(1e-6).sqrt()
    return -(rho * eligible).sum() / eligible.sum().clamp_min(1)


def initialize_residual(model, archived_state):
    missing, extra = model.load_state_dict(archived_state, strict=False)
    if extra or set(missing) != {
        "core.head.trans.0.weight", "core.head.trans.0.bias", "core.head.trans.1.weight",
        "core.head.trans.1.bias", "core.head.trans_loadings",
    }:
        raise ValueError(f"Unexpected warm-start difference: {missing}, {extra}")
