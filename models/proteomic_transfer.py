"""Masked teacher and RNA student for protein abundance and program contrasts."""

import torch
from torch import nn
from torch.nn import functional as F

from models.device_layers import FrozenInputLayerNorm


def masked_huber(prediction, target):
    valid = torch.isfinite(target)
    values = torch.where(valid, target, prediction.detach())
    return F.smooth_l1_loss(prediction.contiguous(), values.contiguous(), reduction="sum") / valid.sum().clamp_min(1)


def paired_contrastive(student, teacher, temperature):
    similarities = F.normalize(student, dim=-1) @ F.normalize(teacher, dim=-1).T / temperature
    labels = torch.arange(len(similarities), device=similarities.device)
    return (F.cross_entropy(similarities, labels) + F.cross_entropy(similarities.T, labels)) / 2


class ProteinTeacher(nn.Module):
    def __init__(self, genes, width):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(2 * genes, width), nn.GELU(), nn.Linear(width, width),
                                     nn.LayerNorm(width))
        self.output = nn.Linear(width, genes)

    def embed(self, protein, visible):
        clean = torch.where(visible, protein, 0)
        return self.encoder(torch.cat((clean, visible.to(protein.dtype)), dim=-1))

    def forward(self, protein, visible):
        return self.output(self.embed(protein, visible))


class ProteinStudent(nn.Module):
    def __init__(self, path_width, gene_path, n_studies, width, contrast_count, use_adapter=True):
        super().__init__()
        self.register_buffer("gene_path", gene_path, persistent=False)
        self.use_adapter = use_adapter
        self.adapter = nn.Sequential(FrozenInputLayerNorm(path_width), nn.Linear(path_width, width),
                                     nn.GELU(), nn.Linear(width, path_width))
        self.project = nn.Linear(path_width, width)
        self.study = nn.Embedding(n_studies, width)
        self.gene_loadings = nn.Parameter(torch.randn(2, len(gene_path), width) * .02)
        self.bias = nn.Parameter(torch.zeros(2, len(gene_path)))
        self.contrast = nn.Linear(width, contrast_count)
        self.distill = nn.Linear(width, width)

    def adapt(self, pathways):
        return pathways + self.adapter(pathways) if self.use_adapter else pathways

    def forward(self, pathways, study):
        return self.predict_projected(self.project(self.adapt(pathways)), study)

    def predict_projected(self, pathways, study):
        # The downstream decoder is affine in the study offset.
        offset = self.study.weight.mean(0) if study is None else self.study.weight[study]
        context = (self.gene_path @ pathways) + offset
        predictions = torch.einsum("bgd,kgd->kbg", context, self.gene_loadings) + self.bias[:, None]
        pooled = pathways.mean(1)
        return predictions[0], predictions[1], self.contrast(pooled), self.distill(pooled)


class ContrastiveVAEBaseline(nn.Module):
    """Fold-local compact contrastive RNA–protein encoders with a protein VAE decoder."""

    def __init__(self, genes, width):
        super().__init__()
        self.rna_encoder = nn.Sequential(nn.Linear(2 * genes, width), nn.GELU(), nn.Linear(width, width))
        self.protein = ProteinTeacher(genes, width)
        self.mean = nn.Linear(width, width)
        self.log_variance = nn.Linear(width, width)
        self.decoder = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, genes))

    def project_rna(self, rna):
        mask = torch.isfinite(rna)
        return self.rna_encoder(torch.cat((torch.where(mask, rna, 0), mask.to(rna.dtype)), dim=1))

    def decode(self, latent, sample=False):
        mean = self.mean(latent)
        logvar = 4 * self.log_variance(latent).tanh()
        vector = mean + torch.randn_like(mean) * (logvar * .5).exp() if sample else mean
        return self.decoder(vector), .5 * (logvar.exp() + mean.square() - 1 - logvar).mean()
