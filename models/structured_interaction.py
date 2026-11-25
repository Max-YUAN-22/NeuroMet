"""Sparse biological membership, structured protein targets and conditional token interactions."""
import torch
from torch import nn
from torch.nn import functional as F

from models.proteomic_transfer import ProteinStudent


def count_parameters(net):
    return sum(p.numel() for p in net.parameters())


def normalized_membership(mask):
    return mask / mask.sum(-1, keepdim=True).clamp_min(1)


class MembershipPool(nn.Module):
    """Sample-dependent local attention via positive, bounded feature gates."""

    def __init__(self, incidence, width):
        super().__init__()
        self.register_buffer("incidence", incidence.float(), persistent=False)
        self.logit = nn.Linear(width, 1)
        self.identity = nn.Parameter(torch.randn(len(incidence), width) * .02)

    def forward(self, tokens, visible):
        weight = self.logit(tokens).squeeze(-1).sigmoid() * visible
        mass = weight @ self.incidence.T
        output = (self.incidence @ (tokens * weight[..., None])) / mass.clamp_min(1e-6)[..., None]
        present = mass > 0
        return (output + self.identity) * present[..., None], present


def transformer(width, layers):
    block = nn.TransformerEncoderLayer(width, 4, 4 * width, batch_first=True, norm_first=True, activation="gelu")
    return nn.TransformerEncoder(block, layers, norm=nn.LayerNorm(width), enable_nested_tensor=False)


class StructuredProteinTeacher(nn.Module):
    def __init__(self, module_gene, pathway_module, pathway_gene, width, layers):
        super().__init__()
        genes = pathway_gene.shape[1]
        self.register_buffer("gene_path", normalized_membership(pathway_gene.T), persistent=False)
        self.gene = nn.Parameter(torch.randn(genes, width) * .02)
        self.value = nn.Linear(1, width, bias=False)
        self.modules_from_protein = MembershipPool(module_gene, width)
        self.path_from_module = MembershipPool(pathway_module, width)
        self.path_from_protein = MembershipPool(pathway_gene, width)
        self.context = transformer(width, layers)
        self.loadings = nn.Parameter(torch.randn(genes, width) * .02)
        self.bias = nn.Parameter(torch.zeros(genes))

    def encode(self, protein, visible):
        values = torch.where(visible, protein, 0).unsqueeze(-1)
        genes = self.gene * (1 + values) + self.value(values)
        modules, module_mask = self.modules_from_protein(genes, visible)
        grouped, _ = self.path_from_module(modules, module_mask)
        direct, valid = self.path_from_protein(genes, visible)
        tokens = self.context(direct + grouped)
        embedding = (tokens * valid[..., None]).sum(1) / valid.sum(1, keepdim=True).clamp_min(1)
        return tokens, valid, embedding

    def forward(self, protein, visible):
        tokens, valid, global_token = self.encode(protein, visible)
        present = self.gene_path @ valid.to(tokens.dtype).unsqueeze(-1)
        decoded = (self.gene_path @ (tokens * valid[..., None])) / present.clamp_min(1e-6)
        decoded = torch.where(present > 0, decoded, global_token[:, None])
        return (decoded * self.loadings).sum(-1) + self.bias


class StructuredStudent(ProteinStudent):
    def __init__(self, path_width, gene_path, n_studies, width, contrast_count):
        super().__init__(path_width, gene_path, n_studies, width, contrast_count)
        self.local_distill = nn.Linear(width, width)

    def protein_tokens(self, pathways):
        return self.local_distill(self.project(self.adapt(pathways)))


class InteractionLayer(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.immune_reads = nn.MultiheadAttention(width, 4, batch_first=True)
        self.metabolic_reads = nn.MultiheadAttention(width, 4, batch_first=True)
        self.immune_norm = nn.LayerNorm(width)
        self.metabolic_norm = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, immune, metabolic, prior, diagnostics=False):
        q = self.immune_norm(immune)
        k = self.metabolic_norm(metabolic)
        a, _ = self.immune_reads(q, k, k, attn_mask=prior.T.contiguous(), need_weights=False)
        b, weights = self.metabolic_reads(k, q, q, attn_mask=prior, need_weights=diagnostics,
                                          average_attn_weights=False)
        immune, metabolic = immune + a, metabolic + b
        return immune, metabolic + self.ff(metabolic), weights


class InteractionEncoder(nn.Module):
    def __init__(self, rna_width, protein_width, width, layers, prior):
        super().__init__()
        self.register_buffer("prior", prior.contiguous(), persistent=False)
        self.immune = nn.Linear(32, width)
        self.rna = nn.Linear(rna_width, width)
        self.protein = nn.Linear(protein_width, width, bias=False)
        self.mask = nn.Parameter(torch.zeros(width))
        self.path_id = nn.Parameter(torch.randn(len(prior), width) * .02)
        self.layers = nn.ModuleList(InteractionLayer(width) for _ in range(layers))
        self.norm = nn.LayerNorm(width)
        self.rna_head = nn.Linear(width, 1)
        self.protein_head = nn.Linear(width, 1)
        self.alignment = nn.Linear(width, protein_width)

    def forward(self, immune, rna, protein, masked, diagnostics=False):
        i = self.immune(immune)
        m = self.rna(rna) + self.protein(protein)
        m = torch.where(masked[..., None], self.mask, m) + self.path_id
        weights = None
        for layer in self.layers:
            i, m, weights = layer(i, m, self.prior, diagnostics)
        return self.norm(m), weights


class PathSpecificHead(nn.Module):
    """Zero initial residual with pathway-specific readout and optional immune gating."""

    def __init__(self, features, width, paths, kind):
        super().__init__()
        self.kind = kind
        self.feature = nn.Linear(features, width)
        self.path = nn.Parameter(torch.randn(paths, width) * .02)
        self.readout = nn.Parameter(torch.zeros(paths, width))
        self.immune = nn.Linear(32, width) if kind in {"bilinear", "conditional"} else None
        self.layer = nn.Sequential(nn.GELU(), nn.LayerNorm(width))

    def forward(self, base, tokens, immune):
        h = self.layer(self.feature(tokens) + self.path)
        if self.kind == "bilinear":
            h = h * self.immune(immune.mean(1)).unsqueeze(1)
        if self.kind == "conditional":
            context = self.immune(immune.mean(1)).unsqueeze(1)
            h = h * (2 * (context * self.path).sum(-1, keepdim=True).sigmoid())
        contribution = (h * self.readout).sum(-1) / h.shape[1] ** .5
        return base + contribution.sum(-1), contribution
