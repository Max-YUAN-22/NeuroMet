"""Reload a frozen metabolic backbone without its training or assay heads."""
import torch
from torch import nn

from metacompass.v7_bulk import BULK_REVISION, BULK_WEIGHTS
from metacompass.v7_network import representation_graph_sha256
from models.metabolic_v7 import Capacity, MetabolicBackbone


class FrozenRepresentation(nn.Module):
    def __init__(self, net, path, *, backend="sparse"):
        super().__init__()
        payload = torch.load(path, map_location="cpu", weights_only=True)
        axis = (net.genes, net.reactions, net.species, net.modules, net.concepts)
        axis_keys = ("rna_genes", "reactions", "species", "modules", "concepts")
        if (payload["version"] != 2 or payload["graph_sha256"] != representation_graph_sha256(net)
                or payload["physical_sha256"] != net.physical_sha256
                or axis != tuple(payload[key] for key in axis_keys)
                or payload["upstream_revision"] != BULK_REVISION or payload["upstream_sha256"] != BULK_WEIGHTS):
            raise ValueError("Checkpoint does not match this metabolic graph and upstream input contract")
        self.genes = net.genes
        self.backbone = MetabolicBackbone(net, spec=Capacity(**payload["capacity"]), backend=backend)
        self.backbone.load_state_dict(payload["backbone"], strict=True)
        self.backbone.requires_grad_(False)
        self.register_buffer("location", payload["rna_location"])
        self.register_buffer("scale", payload["rna_scale"])
        self.register_buffer("context_mean", payload["context_fit_mean"])
        self.eval()

    def forward(self, raw_log2_tpm, contextual=None, contextual_seen=None):
        """Encode ordered log2(TPM+1) and uncentered frozen tokens without fitting query statistics."""
        if raw_log2_tpm.ndim != 2 or raw_log2_tpm.shape[1] != len(self.genes):
            raise ValueError("Invalid checkpoint RNA axis")
        seen = torch.isfinite(raw_log2_tpm)
        x = ((raw_log2_tpm - self.location) / self.scale).clamp(-8, 8).masked_fill(~seen, 0.)
        if contextual is not None:
            if (contextual_seen is None or contextual_seen.dtype != torch.bool
                    or contextual_seen.shape != seen.shape or contextual.shape[:2] != seen.shape):
                raise ValueError("Contextual input requires a separate observed-gene mask")
            contextual = (contextual.float() - self.context_mean).masked_fill(~contextual_seen[..., None], 0.)
        return self.backbone(x, seen, contextual)
