"""Matched RNA encoders with biological membership as a hard support constraint."""
import torch
from torch import nn
from torch.nn import functional as F

from models.proteomic_transfer import ProteinStudent
from models.structured_interaction import normalized_membership, transformer


class LocalMembership(nn.Module):
    """Weighted dense kernel with hard sparse connectivity and missingness normalization."""

    def __init__(self, membership, learnable):
        super().__init__()
        self.register_buffer("support", membership, persistent=False)
        self.log_weights = nn.Parameter(torch.zeros_like(membership)) if learnable else None

    def forward(self, x, visible, gate=None):
        weights = self.support
        if self.log_weights is not None:
            weights = weights * self.log_weights.clamp(-5, 5).exp()
        mass = visible.to(x.dtype)
        if gate is not None:
            mass = mass * gate
        total = mass @ weights.T
        token = weights @ (x * mass[..., None])
        return token / total.clamp_min(1e-6)[..., None], total > 0


class ReferenceEncoder(nn.Module):
    """Identical contextual stack across fixed, sparse and dynamic variants."""

    def __init__(self, masks, path_width, width, layers, kind):
        super().__init__()
        if kind not in {"fixed", "sparse", "dynamic"}:
            raise ValueError(f"Unknown encoder {kind}")
        modules, pathway_modules, pathway_genes = masks
        self.kind = kind
        self.register_buffer("gene_path", normalized_membership(pathway_genes.T), persistent=False)
        self.direct = LocalMembership(pathway_genes, kind == "sparse")
        self.to_module = LocalMembership(modules, False)
        self.to_path = LocalMembership(pathway_modules, False)
        self.identity = nn.Parameter(torch.randn(pathway_genes.shape[1], 16) * .02)
        self.expression = nn.Linear(1, 16)
        self.gate = nn.Sequential(nn.Linear(16, 32), nn.GELU(), nn.Linear(32, 1))
        self.module_gate = nn.Linear(16, 1)
        self.path = nn.Parameter(torch.randn(len(pathway_genes), width) * .02)
        self.mix = nn.Linear(32 + path_width, width)
        self.context = transformer(width, layers)
        self.rna_decoder = nn.Linear(width, 16)
        self.rna_scale = nn.Parameter(torch.randn(pathway_genes.shape[1], 16) * .02)

    def forward(self, x, seen, historical):
        genes = self.identity * (1 + x[..., None]) + self.expression(x[..., None])
        dynamic = self.kind == "dynamic"
        direct, _ = self.direct(genes, seen)
        gene_gate = self.gate(genes).squeeze(-1).sigmoid() if dynamic else None
        modules, valid = self.to_module(genes, seen, gene_gate)
        module_gate = self.module_gate(modules).squeeze(-1).sigmoid() if dynamic else None
        reaction, _ = self.to_path(modules, valid, module_gate)
        return self.context(self.mix(torch.cat((historical, direct, reaction), dim=-1)) + self.path)

    def reconstruct(self, tokens):
        return (self.gene_path @ self.rna_decoder(tokens) * self.rna_scale).sum(-1)


class ReferenceStudent(nn.Module):
    def __init__(self, masks, path_width, width, layers, studies, kind):
        super().__init__()
        self.encoder = ReferenceEncoder(masks, path_width, width, layers, kind)
        self.head = ProteinStudent(width, self.encoder.gene_path, studies, width, 7)
        self.align = nn.Linear(width, width)

    def tokens(self, x, seen, historical):
        return self.encoder(x, seen, historical)

    def predict(self, tokens, study):
        return self.head(tokens, study)

    def protein_tokens(self, tokens):
        return self.align(self.head.project(self.head.adapt(tokens)))
