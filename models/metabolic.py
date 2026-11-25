"""Protein-supervised metabolic concepts from gene-symbol RNA inputs."""

import torch
from torch import nn
from torch.nn import functional as F


class PathwayAttention(nn.Module):
    def __init__(self, membership, width):
        super().__init__()
        pathways, genes = membership.shape
        self.register_buffer("membership", membership.bool())
        self.gene_keys = nn.Parameter(torch.empty(genes, width))
        self.queries = nn.Parameter(torch.empty(pathways, width))
        self.rna_key = nn.Linear(1, width, bias=False)
        self.rna_value = nn.Linear(1, width, bias=False)
        nn.init.normal_(self.gene_keys, std=0.1)
        nn.init.normal_(self.queries, std=0.1)

    def forward(self, expression, measured):
        expression = torch.where(measured, expression, 0).unsqueeze(-1)
        keys = self.gene_keys + self.rna_key(expression)
        values = self.gene_keys + self.rna_value(expression)
        mask = self.membership & measured.unsqueeze(1)
        scores = torch.einsum("bgh,kh->bkg", keys, self.queries) / keys.shape[-1] ** 0.5
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        attention = scores.softmax(dim=-1).masked_fill(~mask, 0)
        return attention @ values, mask.any(dim=-1)


class MetabolicEncoder(nn.Module):
    def __init__(self, membership, width=32, heads=4, layers=2, dropout=0.1):
        super().__init__()
        self.pool = PathwayAttention(membership, width)
        self.pathway_embedding = nn.Parameter(torch.empty(membership.shape[0], width))
        nn.init.normal_(self.pathway_embedding, std=0.1)
        layer = nn.TransformerEncoderLayer(width, heads, width * 2, dropout=dropout, batch_first=True)
        self.concepts = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.protein_head = nn.Linear(width, 2)

    def forward(self, expression, measured):
        pooled, present = self.pool(expression, measured)
        # A neutral token keeps fully masked samples finite. Stage B QC excludes those samples.
        padding = ~present
        padding = padding & (~padding.all(dim=1, keepdim=True) | (torch.arange(padding.shape[1], device=padding.device) > 0))
        tokens = pooled + self.pathway_embedding
        latent = self.concepts(tokens, src_key_padding_mask=padding)
        mean, raw_logvar = self.protein_head(latent).unbind(-1)
        return mean, 4 * torch.tanh(raw_logvar / 4), latent


def masked_protein_loss(mean, logvar, target, loss):
    measured = torch.isfinite(target)
    # Replace the missing targets before any arithmetic, including in the backward pass.
    target = torch.where(measured, target, mean.detach())
    if loss == "nll":
        terms = 0.5 * ((target - mean).square() * (-logvar).exp() + logvar)
    elif loss == "huber":
        terms = F.huber_loss(mean, target, reduction="none")
    else:
        raise ValueError(f"Unknown protein loss: {loss}")
    return terms.masked_fill(~measured, 0).sum() / measured.sum().clamp_min(1)
