"""Compact denoising encoder and independently scaled assay-local readout."""
import torch
from torch import nn


class RNAEncoder(nn.Module):
    def __init__(self, genes, width):
        super().__init__()
        self.input = nn.Linear(genes, width)
        self.observed = nn.Linear(genes, width, bias=False)
        self.mix = nn.Sequential(nn.LayerNorm(width), nn.GELU(), nn.Linear(width, width))
        self.decode = nn.Linear(width, genes)

    def encode(self, x, observed):
        hidden = self.input(x) + self.observed(observed.to(x.dtype))
        return hidden + self.mix(hidden)

    def forward(self, x, observed):
        return self.decode(self.encode(x, observed))


class AssayReadout(nn.Module):
    def __init__(self, width, assays):
        super().__init__()
        self.global_effect = nn.Sequential(nn.Dropout(.2), nn.Linear(width, assays))
        self.port_effect = nn.Sequential(nn.Linear(4, 8, bias=False), nn.Tanh())
        self.assay_port = nn.Parameter(torch.zeros(assays, 8))

    def forward(self, embedding, local):
        return self.global_effect(embedding) + (self.port_effect(local) * self.assay_port).sum(-1)
