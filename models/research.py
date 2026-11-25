"""Hierarchical metabolic encoder."""

import torch
from torch import nn

from models.device_layers import FrozenInputLayerNorm


def incidence(groups, genes):
    index = {gene: i for i, gene in enumerate(genes)}
    mask = torch.zeros(len(groups), len(genes))
    for j, members in enumerate(groups):
        mask[j, [index[gene] for gene in members]] = 1
    return mask


def row_average(matrix):
    return matrix / matrix.sum(dim=-1, keepdim=True).clamp_min(1)


class HierarchicalMetabolicTower(nn.Module):
    """Embed genes locally and apply global attention only to pathway tokens."""

    def __init__(self, registry, width=384, gene_width=24, layers=6, heads=8, dropout=0.1):
        super().__init__()
        genes = registry["genes"]
        path_gene = incidence([path["genes"] for path in registry["pathways"]], genes)
        enzyme_gene = incidence(list(registry["enzymes"].values()), genes)
        path_enzyme = ((path_gene @ enzyme_gene.T) > 0).float()
        # Every pathway–enzyme contribution is built from genes in that pathway.
        edge_path, edge_enzyme = path_enzyme.nonzero(as_tuple=True)
        edges = enzyme_gene[edge_enzyme] * path_gene[edge_path]
        path_edge = row_average(torch.nn.functional.one_hot(edge_path, num_classes=len(path_gene)).T.float())
        edge_gene = row_average(edges)
        # This is the product of two fixed linear averages over the same annotated edges.
        self.register_buffer("enzyme_path_gene", path_edge @ edge_gene, persistent=False)
        edge_classes = torch.nn.functional.one_hot(edge_enzyme, num_classes=len(enzyme_gene)).float()
        self.register_buffer("path_enzyme_weight", path_edge @ edge_classes, persistent=False)
        self.register_buffer("path_gene", row_average(path_gene), persistent=False)
        self.register_buffer("gene_path", row_average(path_gene.T), persistent=False)
        self.register_buffer("enzyme_gene", row_average(enzyme_gene), persistent=False)
        self.gene = nn.Parameter(torch.randn(len(genes), gene_width) * 0.02)
        self.enzyme = nn.Parameter(torch.randn(len(enzyme_gene), gene_width) * 0.02)
        self.pathway = nn.Parameter(torch.randn(len(path_gene), width) * 0.02)
        self.value = nn.Linear(1, gene_width, bias=False)
        self.mask = nn.Parameter(torch.zeros(gene_width))
        self.to_pathway = nn.Linear(2 * gene_width + 1, width)
        block = nn.TransformerEncoderLayer(width, heads, 4 * width, dropout=dropout,
                                           batch_first=True, norm_first=True, activation="gelu")
        block.norm1 = FrozenInputLayerNorm(width, eps=block.norm1.eps)
        self.context = nn.TransformerEncoder(block, layers, norm=nn.LayerNorm(width),
                                             enable_nested_tensor=False)
        self.to_gene = nn.Linear(width, gene_width)
        self.reconstruct = nn.Linear(gene_width, 1)

    def local_tokens(self, expression, observed, masked=None):
        if masked is None:
            masked = torch.zeros_like(observed)
        visible = observed & ~masked
        values = torch.where(visible, expression, 0)
        genes = self.gene * (1 + values.unsqueeze(-1)) + self.value(values.unsqueeze(-1))
        genes = genes * visible.unsqueeze(-1) + self.mask * masked.unsqueeze(-1)
        local_path = self.path_gene @ genes
        enzyme_path = self.enzyme_path_gene @ genes + self.path_enzyme_weight @ self.enzyme
        coverage = visible.to(genes.dtype) @ self.path_gene.T
        token = self.to_pathway(torch.cat((local_path, enzyme_path, coverage.unsqueeze(-1)), dim=-1))
        return token + self.pathway

    def encode(self, expression, observed, masked=None):
        return self.context(self.local_tokens(expression, observed, masked))

    def before_final_layer(self, expression, observed):
        token = self.local_tokens(expression, observed)
        for layer in self.context.layers[:-1]:
            token = layer(token)
        return token

    def final_layer(self, prefix):
        return self.context.norm(self.context.layers[-1](prefix))

    def gene_tokens(self, pathways):
        return self.gene_path @ self.to_gene(pathways) + self.gene

    def forward(self, expression, observed, masked=None):
        pathways = self.encode(expression, observed, masked)
        return self.reconstruct(self.gene_tokens(pathways)).squeeze(-1), pathways
