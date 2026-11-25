"""Inference for a head-free MetaCOMPASS v7.1 representation checkpoint."""
from pathlib import Path

import torch
from torch import nn

from metacompass.v7_bulk import BULK_REVISION, BULK_WEIGHTS
from metacompass.v71_network import load_graph
from models.metabolic_v71 import Backbone, Configuration


class FrozenV71(nn.Module):
    def __init__(self, path: Path, gem: Path, *, backend="sparse", rewired_seed=None):
        super().__init__()
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint["version"] != 1:
            raise ValueError("Unsupported v7.1 representation format")
        graph = load_graph(gem, rewired_seed)
        if (graph.graph_sha256 != checkpoint["graph_sha256"]
                or graph.physical.physical_sha256 != checkpoint["physical_sha256"]
                or list(graph.physical.genes) != checkpoint["genes"]):
            raise ValueError("Checkpoint and Human-GEM topology or gene axis differ")
        self.genes = graph.physical.genes
        self.bulk_axis = tuple(checkpoint["bulk_axis"])
        self.reactions = graph.physical.reactions
        self.species = graph.physical.species
        self.modules = graph.physical.modules
        self.concepts = graph.physical.concepts
        self.requires_context = checkpoint["upstream"] == "BulkRNABert"
        if self.requires_context and (checkpoint["bulk_revision"], checkpoint["bulk_weight_sha256"]) != (
            BULK_REVISION, BULK_WEIGHTS,
        ):
            raise ValueError("Checkpoint expects a different BulkRNABert release")
        self.backbone = Backbone(graph, Configuration(**checkpoint["configuration"]), backend)
        self.backbone.gene.protein = None
        self.backbone.load_state_dict(checkpoint["model"], strict=True)
        for key, value in checkpoint["normalization"].items():
            self.register_buffer(key, value, persistent=False)
        self.eval()
        self.requires_grad_(False)

    @torch.inference_mode()
    def forward(self, log_tpm, context=None, *, knockout=None):
        """Accept gene-aligned log2(TPM+1) and uncentred frozen contextual states."""
        seen = torch.isfinite(log_tpm)
        if self.requires_context and context is None:
            raise ValueError("Expected BulkRNABert GEM-aligned frozen contextual features")
        if context is not None:
            if not self.requires_context or context.shape != (*log_tpm.shape, 256) or not torch.isfinite(context).all():
                raise ValueError("Unexpected frozen contextual features")
            mask = context.ne(0).any(-1)
            context = torch.where(mask[..., None], context - self.hidden_location, 0.)
        if (torch.isinf(log_tpm) | (seen & (log_tpm < 0))).any():
            raise ValueError("Expected nonnegative log2(TPM+1) or NaN")
        z = (log_tpm-self.raw_location)/self.raw_scale
        expression = torch.where(seen, z, 0.).clamp(-6., 6.)
        return self.backbone(expression, seen, context, knockout=knockout)
