"""One full-resolution family for matched RNA, Lite, Core and stronger Core runs."""
from dataclasses import dataclass, replace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from models.metabolic_v7 import DynamicFFN, GPR, GeneReadout, SparseRoute


@dataclass(frozen=True)
class Configuration:
    width: int
    message: int
    blocks: int
    ffn: int
    factors: int
    use_bus: bool
    use_hierarchy: bool

    def __post_init__(self):
        if min(self.width, self.message, self.ffn, self.factors) < 1 or self.width % 4 or self.blocks < 0:
            raise ValueError("Invalid metabolic graph configuration")


LITE = Configuration(96, 32, 2, 128, 2, False, False)
CORE = Configuration(128, 48, 3, 192, 2, True, True)
STRONG = Configuration(192, 64, 4, 256, 3, True, True)
NON_GRAPH = replace(CORE, blocks=0, use_bus=False, use_hierarchy=False)
CONFIGURATIONS = {"lite": LITE, "core": CORE, "strong": STRONG, "non_graph": NON_GRAPH, "rewired": CORE}


def zero_norm(width):
    return nn.RMSNorm(width, eps=1e-5, elementwise_affine=False)


class GeneTower(nn.Module):
    """Physically separate the relative protein-calibrated scalar from gene context."""
    def __init__(self, genes, width, context_width):
        super().__init__()
        self.context = nn.Linear(context_width, width, bias=False)
        self.raw = nn.Linear(1, width, bias=False)
        self.norm = zero_norm(width)
        self.contextual_availability = nn.Linear(width, 1, bias=False)
        self.raw_availability = nn.Parameter(torch.zeros(genes))
        self.protein = GeneReadout(width, genes)

    def forward(self, x, observed, hidden, knockout=None):
        seen = observed if knockout is None else observed & ~knockout
        values = torch.where(seen, x, 0.)
        vectors = self.raw(values[..., None])
        if hidden is not None:
            vectors = vectors + self.context(torch.where(seen[..., None], hidden, 0.))
        gene = self.norm(vectors)
        relative_protein = self.contextual_availability(gene).squeeze(-1)
        relative_protein = relative_protein + F.softplus(self.raw_availability) * values
        availability = relative_protein.float().sigmoid()
        interval = torch.stack((availability * seen, torch.where(seen, availability, 1.)), -1)
        if knockout is not None:
            interval = torch.where(knockout[..., None], 0., interval)
        return gene, interval, relative_protein

    def protein_prediction(self, gene, scalar, index):
        return self.protein(gene.index_select(1, index), index) + scalar.index_select(1, index)


class FactorizedRoles(nn.Module):
    """Exact rank-k edge gate with fixed stoichiometry and sample-conditioned endpoints.

    An edge with fixed weight a routes v times
    a * (.25 + .75 * sum(source_factor * destination_factor) / k).
    Compute this through sparse products on node features, no wide edge tensors.
    """
    def __init__(self, width, message, factors):
        super().__init__()
        self.width, self.message, self.factors = width, message, factors
        self.value = nn.Linear(width, message, bias=False)
        self.keys = nn.Linear(width, 4 * factors, bias=False)
        self.query = nn.Linear(width, 4 * factors, bias=False)
        self.role_value = nn.Parameter(torch.ones(4, message))
        self.source_role_bias = nn.Parameter(torch.zeros(4, factors))
        self.dest_role_bias = nn.Parameter(torch.zeros(4, factors))
        self.enzyme_bias = nn.Parameter(torch.ones(4, factors) * .25)
        self.mix = nn.Linear(2 * message, width, bias=False)

    def factors_on(self, source, destination, source_identity, dest_identity, r_availability, to_reaction):
        k = self.factors
        s = self.keys(source).reshape(*source.shape[:2], 4, k)
        d = self.query(destination).reshape(*destination.shape[:2], 4, k)
        s = s + source_identity[None, :, None] + self.source_role_bias
        d = d + dest_identity[None, :, None] + self.dest_role_bias
        if to_reaction:
            d = d + r_availability[..., None] * self.enzyme_bias
        else:
            s = s + r_availability[..., None] * self.enzyme_bias
        return s.sigmoid(), d.sigmoid()

    def forward(self, source, destination, source_identity, dest_identity, r_availability, routes, to_reaction):
        s, d = self.factors_on(source, destination, source_identity, dest_identity, r_availability, to_reaction)
        value = self.value(source)
        accum, signed = 0., 0.
        for role, route in enumerate(routes):
            active = value * self.role_value[role]
            pieces = active[..., None, :] * s[:, :, role, :, None]
            columns = torch.cat((active, pieces.flatten(-2)), -1)
            pooled = route(columns)
            plain, conditional = pooled.split([self.message, self.message*self.factors], dim=-1)
            refined = conditional.reshape(*plain.shape[:2], self.factors, self.message)
            message = .25 * plain + .75 * (refined * d[:, :, role, :, None]).mean(-2)
            accum = accum + message
            signed = signed + message * (1 if role % 2 else -1)
        return self.mix(torch.cat((accum, signed), dim=-1))


class Interaction(nn.Module):
    def __init__(self, spec):
        super().__init__()
        w = spec.width
        self.react_norm = zero_norm(w)
        self.species_norm = zero_norm(w)
        self.to_reaction = FactorizedRoles(w, spec.message, spec.factors)
        self.to_species = FactorizedRoles(w, spec.message, spec.factors)
        self.react_ffn = DynamicFFN(w, spec.ffn)
        self.species_ffn = DynamicFFN(w, spec.ffn)

    def forward(self, reaction, species, reaction_keys, species_keys, availability, into_reaction, into_species,
                attenuation=1.):
        r, m = self.react_norm(reaction), self.species_norm(species)
        centered = availability-.5
        to_m = self.to_species(r*availability, m, reaction_keys, species_keys, centered, into_species, False)
        next_species = self.species_ffn(species+.25*F.silu(to_m))
        to_r = self.to_reaction(self.species_norm(next_species)*attenuation, r, species_keys, reaction_keys,
                                centered, into_reaction, True)
        return self.react_ffn(reaction+.25*F.silu(to_r)), next_species


class EnergyRedoxBus(nn.Module):
    def __init__(self, graph, spec, backend):
        super().__init__()
        width = spec.width
        self.register_buffer("axis", torch.from_numpy(graph.bus_species), persistent=False)
        self.register_buffer("mask", torch.from_numpy(~graph.bus_attention), persistent=False)
        self.write = nn.ModuleList(SparseRoute(role, backend) for role in graph.bus_roles)
        self.read = nn.ModuleList(SparseRoute(role.T, backend) for role in graph.bus_roles)
        self.write_proj = nn.ModuleList(nn.Linear(width, spec.message, bias=False) for _ in range(4))
        self.fuse = nn.Linear(spec.message*4, width, bias=False)
        self.interact = nn.MultiheadAttention(width, 4, bias=False, batch_first=True)
        self.feedback = nn.ModuleList(nn.Linear(width, width, bias=False) for _ in range(4))
        self.reaction_gate = nn.Linear(width, 1, bias=False)
        self.scale = nn.Parameter(torch.tensor(.30))

    def forward(self, reaction, species, evidence):
        if not len(self.axis):
            return reaction, species, species[:, :0], species.new_zeros(len(species), 0, 4, self.write_proj[0].out_features)
        dynamic = reaction * evidence
        lanes = torch.stack([route(project(dynamic)) for route, project in zip(self.write, self.write_proj, strict=True)], 2)
        bus = self.fuse(lanes.flatten(-2))
        bus = bus + .25 * self.interact(bus, bus, bus, attn_mask=self.mask, need_weights=False)[0]
        update = sum(route(project(bus)) for route, project in zip(self.read, self.feedback, strict=True))
        residual = .25 * self.scale.tanh() * self.reaction_gate(reaction).sigmoid() * update.tanh()
        species = species.index_add(1, self.axis, bus.to(species.dtype))
        return reaction + residual, species, bus, lanes


class Scales(nn.Module):
    def __init__(self, graph, spec, backend):
        super().__init__()
        p = graph.physical
        self.rmod = SparseRoute(p.module_reaction, backend)
        self.mmod = SparseRoute(graph.module_species, backend)
        self.modr = SparseRoute(p.module_reaction.T, backend)
        self.modm = SparseRoute(graph.module_species.T, backend)
        self.modc = SparseRoute(p.concept_module, backend)
        self.cmod = SparseRoute(p.concept_module.T, backend)
        d = spec.width
        self.rpool = nn.Linear(d, 1, bias=False)
        self.mpool = nn.Linear(d, 1, bias=False)
        self.project = nn.Linear(d*2, d, bias=False)
        self.exchange = nn.MultiheadAttention(d, 4, bias=False, batch_first=True)
        self.program_ffn = DynamicFFN(d, spec.ffn)
        self.return_mod = nn.Linear(d, d, bias=False)
        self.return_r = nn.Linear(d, d, bias=False)
        self.return_m = nn.Linear(d, d, bias=False)
        self.scale = nn.Parameter(torch.tensor(.30))

    def forward(self, reaction, species):
        kr, km = 1 + self.rpool(reaction).tanh()*.5, 1 + self.mpool(species).tanh()*.5
        pooled_r = self.rmod(reaction*kr) / self.rmod(kr).clamp_min(1e-5)
        pooled_m = self.mmod(species*km) / self.mmod(km).clamp_min(1e-5)
        module = self.project(torch.cat((pooled_r, pooled_m), -1))
        concept = self.modc(module)
        concept = self.program_ffn(concept + self.exchange(concept, concept, concept, need_weights=False)[0])
        module = module + .25 * self.return_mod(self.cmod(concept))
        s = .25*self.scale.tanh()
        r_feedback = 1 + s * self.return_r(self.modr(module)).tanh()
        m_feedback = 1 + s * self.return_m(self.modm(module)).tanh()
        return reaction * r_feedback, species * m_feedback, module, concept


@dataclass
class State:
    gene: torch.Tensor
    relative_protein: torch.Tensor
    availability: torch.Tensor
    reaction: torch.Tensor
    species: torch.Tensor
    module: torch.Tensor
    concept: torch.Tensor
    cofactor: torch.Tensor
    cofactor_lanes: torch.Tensor


class Backbone(nn.Module):
    def __init__(self, graph, spec=CORE, backend="sparse", context_width=256):
        super().__init__()
        p = graph.physical
        self.spec, self.graph_sha256 = spec, graph.graph_sha256
        self.genes = p.genes
        self.gene = GeneTower(len(p.genes), spec.width, context_width)
        self.gpr = GPR(p, spec.width)
        self.r_init = nn.Linear(spec.width, spec.width, bias=False)
        self.r_identity = nn.Parameter(torch.zeros(len(p.reactions), spec.factors))
        self.chem_identity = nn.Embedding(int(graph.parent.max())+1, spec.factors)
        self.comp_identity = nn.Embedding(len(p.compartments), spec.factors)
        nn.init.normal_(self.chem_identity.weight, std=.05)
        nn.init.normal_(self.comp_identity.weight, std=.05)
        self.register_buffer("parent", torch.from_numpy(graph.parent), persistent=False)
        self.register_buffer("comp", torch.from_numpy(p.species_compartment), persistent=False)
        cofactor_eligible = np.isin(np.arange(len(p.species)), graph.bus_species)
        self.lite_attenuation = nn.Parameter(torch.tensor(-2.)) if spec.blocks and not spec.use_bus else None
        self.register_buffer("cofactor_eligible", torch.from_numpy(cofactor_eligible), persistent=False)
        graph_links = graph.core_roles if spec.use_bus else graph.roles
        self.into_r = nn.ModuleList(SparseRoute(role.T, backend) for role in graph_links)
        self.into_m = nn.ModuleList(SparseRoute(role, backend) for role in graph_links)
        self.blocks = nn.ModuleList(Interaction(spec) for _ in range(spec.blocks))
        self.bus = EnergyRedoxBus(graph, spec, backend) if spec.use_bus else None
        self.scales = Scales(graph, spec, backend) if spec.use_hierarchy else None
        self.reaction_gene = SparseRoute(p.gene_reaction, backend)
        self.sizes = len(p.species), len(p.modules), len(p.concepts)

    def forward(self, x, observed, bulk=None, *, knockout=None, enable_bus=True, enable_hierarchy=True):
        if x.shape != observed.shape or x.ndim != 2 or x.shape[1] != len(self.genes) or observed.dtype != torch.bool:
            raise ValueError("Expected ordered two-dimensional GEM expression and Boolean mask")
        if knockout is not None and (knockout.shape != x.shape or knockout.dtype != torch.bool):
            raise ValueError("Expected aligned Boolean knockouts")
        gene, interval, protein = self.gene(x, observed, bulk, knockout)
        availability, initial = self.gpr(interval, gene)
        evidence = availability.mean(-1, keepdim=True)
        r = self.r_init(initial) * evidence
        m = r.new_zeros(len(x), self.sizes[0], r.shape[-1])
        module = r.new_zeros(len(x), self.sizes[1], r.shape[-1])
        concept = r.new_zeros(len(x), self.sizes[2], r.shape[-1])
        cofactor = r.new_zeros(len(x), 0, self.spec.width)
        lanes = r.new_zeros(len(x), 0, 4, self.spec.message)
        structure = self.chem_identity(self.parent) + self.comp_identity(self.comp)
        if self.lite_attenuation is not None:
            attenuation = torch.where(self.cofactor_eligible, self.lite_attenuation.sigmoid(), 1.)[None, :, None]
        else:
            attenuation = 1.
        for i, block in enumerate(self.blocks):
            r, m = block(r, m, self.r_identity, structure, evidence, self.into_r, self.into_m, attenuation)
            if self.bus is not None and enable_bus:
                r, m, cofactor, lanes = self.bus(r, m, evidence)
            if self.scales is not None and enable_hierarchy and i in {(len(self.blocks)-1)//2, len(self.blocks)-1}:
                r, m, module, concept = self.scales(r, m)
        return State(gene, protein, availability, r, m, module, concept, cofactor, lanes)


class Observations(nn.Module):
    """A common direct anchor and explicitly measurable graph residuals."""
    def __init__(self, graph, n_assay, mapping, n_domains, width, backend):
        super().__init__()
        p = graph.physical
        self.register_buffer("mapped", torch.from_numpy(mapping.getnnz(axis=1) > 0), persistent=False)
        self.register_buffer("species_compartment", torch.from_numpy(p.species_compartment), persistent=False)
        self.local_species = SparseRoute(mapping, backend)
        self.compartment_gain = nn.Embedding(len(p.compartments), width)
        self.abundance_direct = nn.Linear(width, n_assay)
        self.abundance_local = GeneReadout(width, n_assay)
        self.dep_direct = GeneReadout(width, len(p.genes))
        self.dep_context = GeneReadout(width, len(p.genes))
        self.dep_local = GeneReadout(width, len(p.genes))
        self.dep_intervention = GeneReadout(width, len(p.genes))
        self.gene_context = nn.Sequential(nn.Linear(width, width, bias=False), nn.GELU(), zero_norm(width))
        self.source = nn.Embedding(n_domains, width)
        self.exchange = GeneReadout(width, len(p.reactions))
        nn.init.zeros_(self.source.weight)
        nn.init.zeros_(self.compartment_gain.weight)

    def domain_pool(self, state, domain):
        pool = self.gene_context(state.gene.mean(1))
        if domain is not None:
            pool = pool * (1 + .2*self.source(domain.clamp_min(0)).tanh() * domain.ge(0).unsqueeze(1))
        return pool

    def abundance(self, state, domain, assume_graph):
        pool = self.domain_pool(state, domain)
        direct = self.abundance_direct(pool)
        if not assume_graph:
            return direct, torch.zeros_like(direct)
        calibrated = state.species * (1 + .2*self.compartment_gain(self.species_compartment).tanh())
        local = self.local_species(calibrated)
        if domain is not None:
            gain = self.source(domain.clamp_min(0)).tanh() * domain.ge(0).unsqueeze(1)
            local = local * (1 + .2*gain[:, None])
        index = torch.arange(len(self.mapped), device=state.gene.device)
        return direct, self.abundance_local(local, index) * self.mapped

    def dependency(self, state, targets, routed=None, difference=None):
        local_gene = state.gene.index_select(1, targets)
        pooled = self.domain_pool(state, None)[:, None].expand_as(local_gene)
        direct = self.dep_direct(local_gene, targets) + self.dep_context(pooled, targets)
        graph = torch.zeros_like(direct) if routed is None else self.dep_local(routed, targets)
        if difference is not None:
            graph = graph + self.dep_intervention(difference, targets)
        return direct, graph

    def exchange_prediction(self, state, targets):
        return self.exchange(state.reaction.index_select(1, targets), targets)


class MetabolicV71(nn.Module):
    def __init__(self, graph, mapping, n_domains, spec=CORE, backend="sparse", context_width=256):
        super().__init__()
        initial = torch.random.get_rng_state()
        self.backbone = Backbone(graph, spec, backend, context_width)
        with torch.random.fork_rng(devices=[]):
            # Match observation initialization across equally wide controls.
            torch.random.set_rng_state(initial)
            self.heads = Observations(graph, mapping.shape[0], mapping, n_domains, spec.width, backend)
        self.spec = spec

    def virtual_ko_difference(self, x, seen, hidden, targets, wild=None):
        """Exact full graph reruns under fixed upstream transcriptomic context."""
        wild = self.backbone(x, seen, hidden) if wild is None else wild
        target_values = []
        for gene in targets:
            intervention = torch.zeros_like(seen)
            intervention[:, gene] = True
            perturbed = self.backbone(x, seen, hidden, knockout=intervention)
            difference = self.backbone.reaction_gene(wild.reaction-perturbed.reaction)
            target_values.append(difference[:, gene])
        return torch.stack(target_values, dim=1)

    def predict(self, state, task, domain=None, targets=None, difference=None):
        if task == "abundance":
            return self.heads.abundance(state, domain, bool(self.spec.blocks))
        if task == "dependency":
            routed = self.backbone.reaction_gene(state.reaction).index_select(1, targets) if self.spec.blocks else None
            return self.heads.dependency(state, targets, routed, difference)
        if task == "protein":
            return self.backbone.gene.protein_prediction(state.gene, state.relative_protein, targets)
        raise ValueError(f"Unknown endpoint {task}")
