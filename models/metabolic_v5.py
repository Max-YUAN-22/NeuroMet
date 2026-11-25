"""Multi-source metabolite readout over a trainable Human-GEM state encoder."""

import torch
from torch import nn

from models.foundation_v3 import Exchange, LogicLevel, Ports, Routes, StableLayerNorm
from models.metabolic_v4 import RNAEncoder


class MetaboliteQueryHead(nn.Module):
    def __init__(self, width, rank, targets):
        super().__init__()
        self.global_effect = nn.Linear(width, targets)
        self.local_effect = nn.Sequential(nn.Linear(rank, 8, bias=False), nn.Tanh())
        self.target_local = nn.Parameter(torch.empty(targets, 8))
        nn.init.zeros_(self.global_effect.weight)
        nn.init.zeros_(self.global_effect.bias)
        nn.init.normal_(self.target_local, std=0.01)

    def forward(self, embedding, local):
        return self.global_effect(embedding) + (self.local_effect(local) * self.target_local).sum(-1)


class BiochemicalEncoder(nn.Module):
    """Train gene, enzyme, reaction and metabolite states over curated ports."""

    def __init__(self, graph, rank, blocks):
        super().__init__()
        self.kind = graph["kind"]
        genes = len(graph["axis"]["genes"])
        reactions = len(graph["reactions"])
        species = len(graph["species"])
        self.gene_state = nn.Parameter(torch.empty(genes, rank))
        self.enzyme_projection = nn.Linear(rank, rank, bias=False)
        self.gene_to_reaction = Routes(
            [[reaction, gene] for gene, reaction in graph["gene_links"]], reactions
        )
        self.reaction_state = nn.Parameter(torch.empty(reactions, rank))
        self.metabolite_state = nn.Parameter(torch.empty(species, rank))
        self.compartment = nn.Embedding(graph["compartment_count"], rank)
        self.activity = nn.Sequential(nn.Linear(5, rank), nn.GELU(), nn.Linear(rank, rank))
        self.logic = nn.ModuleList(
            LogicLevel(level, genes) for level in graph["gpr_levels"]
        )
        self.register_buffer("gpr_terminal", torch.tensor(graph["gpr_terminal"]))
        self.register_buffer(
            "species_compartment", torch.tensor(graph["species_compartment"])
        )
        self.register_buffer("generic_input", torch.tensor(graph["generic_input"]))
        flags = torch.tensor(graph["reaction_class"], dtype=torch.float32)
        self.register_buffer(
            "flags", flags if self.kind != "generic" else torch.zeros_like(flags)
        )
        directions = flags[:, [2, 1]] if self.kind != "generic" else torch.ones_like(flags[:, 1:])
        self.register_buffer("directions", directions)
        self.ports = nn.ModuleList(
            Ports(graph["edges"], role, reactions, species) for role in range(2)
        )
        self.blocks = nn.ModuleList(
            Exchange(rank, StableLayerNorm) for _ in range(blocks)
        )
        nn.init.normal_(self.gene_state, std=0.05)
        nn.init.normal_(self.reaction_state, std=0.05)
        nn.init.normal_(self.metabolite_state, std=0.05)

    def _gpr(self, graph_input, observed):
        if self.kind == "generic":
            score = graph_input.index_select(1, self.generic_input).sigmoid()
            coverage = observed.index_select(1, self.generic_input).to(graph_input.dtype)
            return score, coverage
        values = torch.cat((graph_input.sigmoid(), graph_input.new_zeros((len(graph_input), 1))), dim=1)
        coverage = torch.cat((observed.to(graph_input.dtype), graph_input.new_zeros((len(graph_input), 1))), dim=1)
        for operation in self.logic:
            value, support = operation(values, coverage)
            values = torch.cat((values, value), dim=1)
            coverage = torch.cat((coverage, support), dim=1)
        return values.index_select(1, self.gpr_terminal), coverage.index_select(1, self.gpr_terminal)

    def forward(self, graph_input, observed):
        score, coverage = self._gpr(graph_input, observed)
        expression = graph_input.sigmoid()
        gene_activity = (expression - 0.5) * observed.to(expression.dtype)
        gene_state = gene_activity.unsqueeze(-1) * self.gene_state[None]
        enzyme_state = self.gene_to_reaction(gene_state) * (score * coverage).unsqueeze(-1)
        reaction_features = torch.cat(
            (score.unsqueeze(-1), coverage.unsqueeze(-1), self.flags.expand(len(score), -1, -1)),
            dim=-1,
        )
        reaction = (
            self.reaction_state[None]
            + self.activity(reaction_features)
            + self.enzyme_projection(enzyme_state)
        )
        metabolite = (
            self.metabolite_state + self.compartment(self.species_compartment)
        )[None].expand(len(graph_input), -1, -1)
        for block in self.blocks:
            reaction, metabolite = block(
                reaction, metabolite, self.ports, self.directions, self.kind
            )
        return metabolite


class MetabolicV5(nn.Module):
    def __init__(self, graph, targets, target_species, width=48, rank=8, blocks=2):
        super().__init__()
        self.rna = RNAEncoder(len(graph["axis"]["genes"]), width)
        self.graph = BiochemicalEncoder(graph, rank=rank, blocks=blocks)
        self.rna.observed.weight.requires_grad_(False)
        self.dropout = nn.Dropout(0.15)
        self.decoder = MetaboliteQueryHead(width, rank, targets)
        self.register_buffer("target_index", torch.tensor([row[0] for row in target_species], dtype=torch.long))
        self.register_buffer("species_index", torch.tensor([row[1] for row in target_species], dtype=torch.long))
        if target_species:
            degree = torch.bincount(self.target_index, minlength=targets).float().clamp_min(1)
            self.register_buffer("target_weight", degree[self.target_index].reciprocal())
        else:
            self.register_buffer("target_weight", torch.empty(0))
        self.targets = targets
        self.rank = rank

    def encode_graph(self, graph_input, observed):
        state = self.graph(graph_input, observed)
        local = state.new_zeros((len(state), self.targets, self.rank))
        if len(self.target_index):
            selected = state.index_select(1, self.species_index) * self.target_weight[None, :, None]
            local = local.index_add(1, self.target_index, selected)
        return local

    def forward(self, expression, observed, graph_input, graph_enabled=True):
        embedding = self.dropout(self.rna.encode(expression, observed))
        if graph_enabled:
            local = self.encode_graph(graph_input, observed)
        else:
            local = embedding.new_zeros((len(embedding), self.targets, self.rank))
        return self.decoder(embedding, local)


class RNAOnlyV5(nn.Module):
    def __init__(self, genes, targets, width=48, rank=8):
        super().__init__()
        self.rna = RNAEncoder(genes, width)
        self.rna.observed.weight.requires_grad_(False)
        self.dropout = nn.Dropout(0.15)
        self.decoder = MetaboliteQueryHead(width, rank, targets)
        self.rank = rank
        self.targets = targets

    def forward(self, expression, observed):
        embedding = self.dropout(self.rna.encode(expression, observed))
        local = embedding.new_zeros((len(embedding), self.targets, self.rank))
        return self.decoder(embedding, local)
