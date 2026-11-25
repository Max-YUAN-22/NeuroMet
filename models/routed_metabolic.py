"""Opt-in trainable protein projection and last-block Foundation adaptation."""
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from models.pathway_routing import HierarchicalStudent
from models.reference_metabolic import ReferenceStudent
from models.sprint_decoder import MultiscaleProteinHead
from models.structured_interaction import StructuredStudent, normalized_membership


def stage_a_tokens(tower, prefix, extras):
    base = tower.final_layer(prefix)
    return torch.cat((F.pad(base, (0, 0, 0, extras.shape[1] - base.shape[1])), extras), dim=-1)


class FinalFoundation(nn.Module):
    def __init__(self, pretrained):
        super().__init__()
        self.block = deepcopy(pretrained.context.layers[-1])
        self.norm = deepcopy(pretrained.context.norm)

    def final_layer(self, prefix):
        return self.norm(self.block(prefix))


class RoutedStudent(nn.Module):
    def __init__(self, graph, foundation, studies, family, settings, genes, program_mask):
        super().__init__()
        self.family = family
        self.freeze_policy = settings["foundation"]
        self.foundation = FinalFoundation(foundation) if self.freeze_policy != "frozen" else None
        if self.foundation is not None:
            self.foundation.requires_grad_(False)
        width = settings["width"]
        if family == "historical":
            self.core = StructuredStudent(386, normalized_membership(graph[-1].T), studies, width, 7)
        elif "routing" in settings:
            self.core = HierarchicalStudent(graph, width, settings["layers"], studies, settings["routing"] == "adaptive")
        else:
            self.core = ReferenceStudent(graph, 386, width, settings["layers"], studies, family)
        if settings.get("decoder") == "trans":
            self.core.head = MultiscaleProteinHead(width, normalized_membership(graph[-1].T), studies)
        self.local_target = nn.Linear(width, 128) if width != 128 else nn.Identity()
        self.global_target = nn.Linear(width, 128) if width != 128 else nn.Identity()
        self.rna_control = nn.Linear(width, 386 if family == "historical" else 16)
        if family != "historical":
            self.control_loadings = nn.Parameter(torch.randn(genes, 16) * 0.02)
        self.register_buffer("membership", program_mask, persistent=False)
        # Set dropout before training, keeping the historical checkpoint path unchanged.
        for layer in self.core.modules():
            if isinstance(layer, nn.Dropout):
                layer.p = settings["dropout"]
            if isinstance(layer, nn.MultiheadAttention):
                layer.dropout = settings["dropout"]

    @property
    def decoder(self):
        return self.core if self.family == "historical" else self.core.head

    def configure_epoch(self, epoch, staged_epoch):
        if self.foundation is None:
            return
        # Cached blocks 1–5 always stay frozen. Active block uses deterministic dropout-free adaptation.
        self.foundation.eval()
        active = self.freeze_policy == "partial" or epoch >= staged_epoch
        self.foundation.requires_grad_(active)

    def foundation_parameters(self):
        return [] if self.foundation is None else list(self.foundation.parameters())

    def encode(self, batch, device, masked=False):
        key = "masked" if masked else "rna"
        historical = batch[key].to(device)
        if self.foundation is not None:
            historical = stage_a_tokens(self.foundation, batch[key + "_prefix"].to(device), historical[..., -2:])
        if self.family == "historical":
            return historical
        observed = batch["seen"].to(device)
        expression = batch["x"].to(device)
        if masked:
            masking = batch["mask"].to(device)
            observed = observed & ~masking
            expression = expression.masked_fill(masking, 0)
        return self.core.tokens(expression, observed, historical)

    def features(self, raw):
        decoder = self.decoder
        projected = decoder.project(decoder.adapt(raw))
        aligner = self.core.local_distill if self.family == "historical" else self.core.align
        return projected, aligner(projected)

    def predicted(self, raw, study):
        return self.decoder(raw, study)

    def reconstruct_control(self, projected):
        hidden = self.rna_control(projected)
        if self.family == "historical":
            return hidden
        return (self.core.encoder.gene_path @ hidden * self.control_loadings).sum(-1)
