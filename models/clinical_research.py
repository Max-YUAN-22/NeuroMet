"""Bidirectional immunometabolic scoring with an exact zero-initialized residual."""

import torch
from torch import nn


class ClinicalResidual(nn.Module):
    def __init__(self, metabolic_width, width=32, heads=4, interaction=True, prior=None, conditional=False):
        super().__init__()
        if conditional and not interaction:
            raise ValueError("Conditional scoring requires cross-attention")
        self.interaction = interaction
        self.conditional = conditional
        self.register_buffer("prior", prior, persistent=False)
        self.metabolic = nn.Linear(metabolic_width, width)
        self.met_effect = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1))
        if interaction:
            self.immune = nn.Linear(32, width)
            self.immune_reads_metabolic = nn.MultiheadAttention(width, heads, batch_first=True)
            self.metabolic_reads_immune = nn.MultiheadAttention(width, heads, batch_first=True)
            self.interaction_effect = nn.Sequential(nn.LayerNorm(2 * width), nn.Linear(2 * width, 1))
            self.alpha_interaction = nn.Parameter(torch.zeros(()))
            if conditional:
                self.interaction_gate = nn.Linear(width, 1)
                nn.init.zeros_(self.interaction_gate.weight)
                nn.init.zeros_(self.interaction_gate.bias)
        self.alpha_metabolic = nn.Parameter(torch.zeros(()))

    def forward(self, base, immune, metabolic):
        metabolic = self.metabolic(metabolic)
        met = self.alpha_metabolic * self.met_effect(metabolic.mean(1)).squeeze(-1)
        interaction = torch.zeros_like(base)
        if self.interaction:
            immune = self.immune(immune)
            i, _ = self.immune_reads_metabolic(immune, metabolic, metabolic, attn_mask=self.prior, need_weights=False)
            reverse = self.prior.T.contiguous() if self.prior is not None else None
            m, _ = self.metabolic_reads_immune(metabolic, immune, immune, attn_mask=reverse, need_weights=False)
            features = torch.cat((i.mean(1), m.mean(1)), dim=-1)
            interaction = self.alpha_interaction * self.interaction_effect(features).squeeze(-1)
            if self.conditional:
                interaction = interaction * (2 * self.interaction_gate(immune.mean(1)).squeeze(-1).sigmoid())
        return base + met + interaction, met, interaction
