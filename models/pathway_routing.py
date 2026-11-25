"""Multi-head pooling over curated gene and enzyme membership."""
import torch
from torch import nn

from models.proteomic_transfer import ProteinStudent
from models.reference_metabolic import ReferenceEncoder
from models.structured_interaction import normalized_membership


class PathwayPool(nn.Module):
    """Factor a pathway/gene gate without materializing patient × pathway × gene."""
    def __init__(self, membership, heads=4):
        super().__init__()
        self.register_buffer("support", membership, persistent=False)
        self.edge_weight = nn.Parameter(torch.zeros_like(membership))
        self.keys = nn.Linear(16, heads)
        self.mix = nn.Parameter(torch.zeros(len(membership), heads))

    def forward(self, values, evidence, visible):
        weights = self.support * self.edge_weight.clamp(-5, 5).exp()
        mass = self.keys(evidence).sigmoid() * visible.unsqueeze(-1)
        denominator = weights @ mass
        batch, genes, features = values.shape
        numerator = weights @ (mass[..., None] * values.unsqueeze(-2)).flatten(2)
        means = numerator.reshape(batch, len(weights), -1, features) / denominator.clamp_min(1e-6)[..., None]
        return (means * self.mix.softmax(-1)[..., None]).sum(-2)


class RoutedPathwayEncoder(ReferenceEncoder):
    def __init__(self, graph, width, layers, adaptive):
        super().__init__(graph, 386, width, layers, "sparse")
        self.direct = PathwayPool(graph[-1])
        self.adaptive = adaptive

    def forward(self, x, seen, historical):
        v = self.identity * (1 + x[..., None]) + self.expression(x[..., None])
        evidence = v if self.adaptive else self.identity.unsqueeze(0)
        direct = self.direct(v, evidence, seen)
        modules, valid = self.to_module(v, seen, self.gate(evidence).squeeze(-1).sigmoid())
        if self.adaptive:
            module_context = modules
        else:
            # The static gate sees learned gene identities and the same observed panel.
            module_context, _ = self.to_module(self.identity.expand_as(v), seen)
        reaction, _ = self.to_path(modules, valid, self.module_gate(module_context).squeeze(-1).sigmoid())
        return self.context(self.mix(torch.cat((historical, direct, reaction), dim=-1)) + self.path)


class PathwayProteinHead(ProteinStudent):
    def __init__(self, width, membership, studies, local_programs):
        super().__init__(width, membership, studies, width, 7)
        self.local_programs = local_programs

    def predict_projected(self, pathways, study):
        a, r, p, global_token = super().predict_projected(pathways, study)
        if self.local_programs:
            # Last seven slots are the curated programs, in the fixed registry order.
            p = (pathways[:, -self.contrast.out_features:] * self.contrast.weight).sum(-1) + self.contrast.bias
        return a, r, p, global_token


class HierarchicalStudent(nn.Module):
    def __init__(self, graph, width, layers, studies, adaptive):
        super().__init__()
        self.encoder = RoutedPathwayEncoder(graph, width, layers, adaptive)
        self.head = PathwayProteinHead(width, normalized_membership(graph[-1].T), studies, adaptive)
        self.align = nn.Linear(width, width)

    def tokens(self, x, seen, historical):
        return self.encoder(x, seen, historical)
