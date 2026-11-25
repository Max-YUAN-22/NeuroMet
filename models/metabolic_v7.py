"""Sample-specific metabolic representation on the complete Human-GEM graph."""
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Capacity:
    width: int
    message: int
    blocks: int
    ffn: int
    heads: int = 4

    def __post_init__(self):
        if min(self.width, self.message, self.blocks, self.heads) < 1 or self.ffn < 0 or self.width % self.heads:
            raise ValueError("Invalid graph capacity dimensions")


REFERENCE = Capacity(96, 32, 4, 0)
EXPRESSIVE = Capacity(128, 64, 6, 256)


class SparseRoute(nn.Module):
    """Route [batch, sources, channels] across fixed weighted edges."""
    def __init__(self, matrix, backend):
        super().__init__()
        if backend not in {"sparse", "index", "dense"}:
            raise ValueError(f"Unknown sparse route backend: {backend}")
        matrix = matrix.tocsr(copy=True).astype(np.float32)
        mass = np.asarray(matrix.sum(axis=1)).ravel()
        # Preserve lower total mass on attenuated roles. Normalize only for row mass > 1.
        matrix.data /= np.repeat(np.maximum(mass, 1), np.diff(matrix.indptr))
        edges = matrix.tocoo()
        self.shape = matrix.shape
        self.backend = backend
        self.register_buffer("row", torch.from_numpy(edges.row.astype(np.int64)), persistent=False)
        self.register_buffer("column", torch.from_numpy(edges.col.astype(np.int64)), persistent=False)
        self.register_buffer("weight", torch.from_numpy(edges.data.copy()), persistent=False)

    def forward(self, source):
        if self.backend == "index":
            messages = source.index_select(1, self.column) * self.weight.to(source.dtype)[None, :, None]
            initial = source.new_zeros((len(source), self.shape[0], source.shape[-1]))
            return initial.index_add(1, self.row, messages)
        # Keep sparse reductions in FP32 under CUDA autocast as well.
        with torch.autocast(source.device.type, enabled=False):
            indices = torch.stack((self.row, self.column))
            matrix = torch.sparse_coo_tensor(indices, self.weight.float(), self.shape, is_coalesced=True)
            if self.backend == "dense":
                matrix = matrix.to_dense()
            flat = source.float().transpose(0, 1).reshape(self.shape[1], -1)
            result = torch.sparse.mm(matrix, flat) if matrix.is_sparse else matrix @ flat
        return result.reshape(self.shape[0], len(source), source.shape[-1]).transpose(0, 1).to(source.dtype)


class BooleanLevel(nn.Module):
    def __init__(self, level):
        super().__init__()
        children = torch.from_numpy(level.children)
        self.register_buffer("real", children.ge(0), persistent=False)
        self.register_buffer("children_index", children.clamp_min(0), persistent=False)
        self.register_buffer("required", torch.from_numpy(level.required), persistent=False)

    def forward(self, intervals, states=None):
        values = intervals[:, self.children_index]
        valid = self.real[None, :, :, None]
        minimum = values.masked_fill(~valid, 1).amin(2)
        maximum = values.masked_fill(~valid, 0).amax(2)
        result = torch.where(self.required[None, :, None], minimum, maximum)
        if states is None:
            return result, None
        pooled = (states[:, self.children_index] * valid).sum(2) / self.real.sum(1)[None, :, None]
        return result, pooled * result.mean(-1, keepdim=True)


class GPR(nn.Module):
    """Compute min/max availability intervals and retain a distinct dynamic vector."""
    def __init__(self, net, width):
        super().__init__()
        self.levels = nn.ModuleList(BooleanLevel(level) for level in net.levels)
        self.register_buffer("roots", torch.from_numpy(net.roots), persistent=False)
        self.and_projection = nn.Linear(width, width, bias=False)
        self.or_projection = nn.Linear(width, width, bias=False)

    def forward(self, intervals, dynamic=None):
        unknown = intervals.new_tensor([0, 1]).expand(len(intervals), 1, 2)
        intervals = torch.cat((intervals, unknown), dim=1)
        states = None if dynamic is None else torch.cat(
            (dynamic, dynamic.new_zeros(len(dynamic), 1, dynamic.shape[-1])), dim=1,
        )
        for level in self.levels:
            bounds, vectors = level(intervals, states)
            intervals = torch.cat((intervals, bounds), dim=1)
            if states is not None:
                updated = torch.where(level.required[None, :, None], self.and_projection(vectors),
                                      self.or_projection(vectors))
                states = torch.cat((states, updated), dim=1)
        return intervals.index_select(1, self.roots), (
            None if states is None else states.index_select(1, self.roots)
        )


class DynamicFFN(nn.Module):
    def __init__(self, width, hidden):
        super().__init__()
        self.norm = nn.LayerNorm(width, elementwise_affine=False)
        self.up = nn.Linear(width, hidden, bias=False)
        self.down = nn.Linear(hidden, width, bias=False)

    def forward(self, x):
        return x + .25 * self.down(F.gelu(self.up(self.norm(x))))


class NodeUpdate(nn.Module):
    def __init__(self, spec):
        super().__init__()
        w, k = spec.width, spec.message
        self.norm = nn.LayerNorm(w, elementwise_affine=False)
        self.down = nn.Linear(w, k, bias=False)
        self.up = nn.Linear(k, w, bias=False)
        self.role_transform = nn.ModuleList(nn.Linear(k, k, bias=False) for _ in range(4))
        self.role_context = nn.Linear(k, 4, bias=False) if spec.ffn else None
        self.ffn = DynamicFFN(w, spec.ffn) if spec.ffn else nn.Identity()

    def finish(self, state, reduced, incoming):
        gate = None if self.role_context is None else 1 + .25 * self.role_context(reduced).tanh()
        message = reduced
        for i, (transform, aggregate) in enumerate(zip(self.role_transform, incoming, strict=True)):
            update = transform(aggregate)
            message = message + (-1 if i % 2 == 0 else 1) * (
                update if gate is None else update * gate[..., i:i+1]
            )
        return self.ffn(state + .25 * self.up(F.gelu(message)))


class BiochemicalBlock(nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.r = NodeUpdate(spec)
        self.m = NodeUpdate(spec)

    def forward(self, reaction, species, to_reaction, to_species, r_gain, m_gain):
        r = self.r.down(self.r.norm(reaction)) * r_gain
        m = self.m.down(self.m.norm(species)) * m_gain
        reaction = self.r.finish(reaction, r, (route(m) for route in to_reaction))
        species = self.m.finish(species, m, (route(r) for route in to_species))
        return reaction, species


class Hierarchy(nn.Module):
    """Trainable component-wise pooling and bounded, bias-free context feedback."""
    def __init__(self, net, spec, backend):
        super().__init__()
        w = spec.width
        self.reaction_to_module = SparseRoute(net.module_reaction, backend)
        self.module_to_reaction = SparseRoute(net.module_reaction.T, backend)
        self.module_to_concept = SparseRoute(net.concept_module, backend)
        self.concept_to_module = SparseRoute(net.concept_module.T, backend)
        self.module_value = nn.Linear(w, w, bias=False)
        self.module_score = nn.Linear(w, 1, bias=False)
        self.concept_value = nn.Linear(w, w, bias=False)
        self.concept_attention = nn.MultiheadAttention(w, spec.heads, bias=False, batch_first=True)
        hidden = spec.ffn or w
        self.concept_ffn = DynamicFFN(w, hidden)
        self.module_ffn = DynamicFFN(w, hidden)
        self.to_module = nn.Linear(w, w, bias=False)
        self.to_reaction = nn.Linear(w, w, bias=False)
        self.to_species = nn.Linear(w, w, bias=False)

    def forward(self, reaction, species, to_species):
        score = .5 + self.module_score(reaction).sigmoid()
        weight = self.reaction_to_module(score).clamp_min(1e-6)
        module = self.reaction_to_module(self.module_value(reaction) * score) / weight
        concept = self.concept_value(self.module_to_concept(module))
        concept = self.concept_ffn(concept + self.concept_attention(
            concept, concept, concept, need_weights=False,
        )[0])
        module = self.module_ffn(module + .25 * self.to_module(self.concept_to_module(concept)))
        feedback = self.to_reaction(self.module_to_reaction(module))
        # Higher-level states modulate local dynamics. They cannot create an autonomous local readout.
        reaction = reaction * (1 + .25 * feedback.tanh())
        local = sum(route(feedback) for route in to_species) * .25
        species = species * (1 + .25 * self.to_species(local).tanh())
        return reaction, species, module, concept


@dataclass
class MetabolicState:
    gene: torch.Tensor
    availability: torch.Tensor
    reaction: torch.Tensor
    species: torch.Tensor
    module: torch.Tensor
    concept: torch.Tensor


class MetabolicBackbone(nn.Module):
    def __init__(self, net, bulk_width=256, spec=EXPRESSIVE, backend="sparse"):
        super().__init__()
        self.spec = spec
        self.gene_count = len(net.genes)
        self.physical_sha256 = net.physical_sha256
        self.context_projection = nn.Linear(bulk_width, spec.width, bias=False)
        self.expression_projection = nn.Linear(1, spec.width, bias=False)
        self.gpr = GPR(net, spec.width)
        self.reaction_input = nn.Linear(spec.width, spec.width, bias=False)
        # Compartment and node identities gate the signal, and never inject sample dynamics.
        self.reaction_identity = nn.Parameter(torch.empty(len(net.reactions), spec.message))
        self.species_identity = nn.Parameter(torch.empty(len(net.species), spec.message))
        self.compartment_identity = nn.Embedding(len(net.compartments), spec.message)
        self.register_buffer("species_compartment", torch.from_numpy(net.species_compartment), persistent=False)
        nn.init.normal_(self.reaction_identity, std=.02)
        nn.init.normal_(self.species_identity, std=.02)
        nn.init.normal_(self.compartment_identity.weight, std=.02)
        self.to_species = nn.ModuleList(SparseRoute(role, backend) for role in net.neural_roles)
        self.to_reaction = nn.ModuleList(SparseRoute(role.T, backend) for role in net.neural_roles)
        self.blocks = nn.ModuleList(BiochemicalBlock(spec) for _ in range(spec.blocks))
        self.hierarchy = Hierarchy(net, spec, backend)
        self.reaction_to_gene = SparseRoute(net.gene_reaction, backend)

    def forward(self, expression, seen, bulk=None, *, knockout=None, hierarchy=True):
        if expression.ndim != 2 or expression.shape[1] != self.gene_count or seen.shape != expression.shape:
            raise ValueError("Unexpected Human-GEM expression or mask axis")
        if seen.dtype != torch.bool or (knockout is not None and (
                knockout.dtype != torch.bool or knockout.shape != expression.shape)):
            raise ValueError("Observed and knockout masks must be Boolean and aligned")
        active = seen if knockout is None else seen & ~knockout
        values = torch.where(active, expression, 0.)
        proxy = values.sigmoid()
        intervals = torch.stack((proxy * active, torch.where(active, proxy, 1.)), dim=-1)
        if knockout is not None:
            intervals = intervals.masked_fill(knockout[..., None], 0.)
        gene = self.expression_projection(values[..., None])
        if bulk is not None:
            if bulk.shape[:2] != expression.shape or bulk.shape[-1] != self.context_projection.in_features:
                raise ValueError("Unexpected bulk contextual token axis")
            gene = gene + self.context_projection(torch.where(active[..., None], bulk, 0.))
        availability, route = self.gpr(intervals, gene)
        reaction = self.reaction_input(route) * availability.mean(-1, keepdim=True)
        species = reaction.new_zeros(len(gene), len(self.species_identity), self.spec.width)
        r_gain = 1 + .25 * self.reaction_identity.tanh()
        m_gain = 1 + .25 * (self.species_identity + self.compartment_identity(self.species_compartment)).tanh()
        for i, block in enumerate(self.blocks):
            reaction, species = block(reaction, species, self.to_reaction, self.to_species, r_gain, m_gain)
            if i == (len(self.blocks) - 1) // 2:
                if hierarchy:
                    reaction, species, modules, concepts = self.hierarchy(reaction, species, self.to_species)
                else:
                    modules = reaction.new_zeros(len(gene), self.hierarchy.reaction_to_module.shape[0], self.spec.width)
                    concepts = reaction.new_zeros(len(gene), self.hierarchy.module_to_concept.shape[0], self.spec.width)
        return MetabolicState(gene, availability, reaction, species, modules, concepts)


class GeneReadout(nn.Module):
    def __init__(self, width, n_genes):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_genes, width))
        self.offset = nn.Parameter(torch.zeros(n_genes))
        nn.init.normal_(self.weight, std=.02)

    def forward(self, state, targets):
        return torch.einsum("btd,td->bt", state, self.weight[targets]) + self.offset[targets]


class MetabolicPrototype(nn.Module):
    def __init__(self, net, assay_map, *, n_domains=0, bulk_width=256, spec=EXPRESSIVE, backend="sparse"):
        super().__init__()
        self.backbone = MetabolicBackbone(net, bulk_width, spec, backend)
        self.assay_route = SparseRoute(assay_map, backend)
        is_mapped = torch.from_numpy(assay_map.getnnz(axis=1) > 0)
        self.register_buffer("mapped", is_mapped, persistent=False)
        self.register_buffer("unmapped_index", (~is_mapped).nonzero().flatten(), persistent=False)
        self.assay = GeneReadout(spec.width, len(is_mapped))
        self.dependency = GeneReadout(spec.width, len(net.genes))
        self.protein = GeneReadout(spec.width, len(net.genes))
        self.unmapped = nn.Linear(spec.width, len(self.unmapped_index)) if len(self.unmapped_index) else None
        self.source_gain = nn.Embedding(n_domains, spec.width) if n_domains else None
        if self.source_gain is not None:
            nn.init.zeros_(self.source_gain.weight)

    def encode(self, expression, seen, bulk=None, **options):
        return self.backbone(expression, seen, bulk, **options)

    def _calibrate(self, features, source):
        if source is None or self.source_gain is None:
            return features
        known = source.ge(0)
        gain = self.source_gain(source.clamp_min(0))
        return features * (1 + .25 * gain.tanh()[:, None, :] * known[:, None, None])

    def abundance(self, state, source=None):
        local = self._calibrate(self.assay_route(state.species), source)
        targets = torch.arange(len(self.mapped), device=state.gene.device)
        mapped_prediction = self.assay(local, targets)
        if self.unmapped is None:
            return mapped_prediction
        # This separate head cannot supply an additive path to mapped targets.
        fallback = self.unmapped(state.gene.mean(1))
        return mapped_prediction.index_copy(1, self.unmapped_index, fallback)

    def gene_task(self, state, targets, task):
        local = self.backbone.reaction_to_gene(state.reaction).index_select(1, targets)
        if task == "protein":
            # Local cis contextual expression can aid protein independently of the routed reaction state.
            local = local + state.gene.index_select(1, targets)
            return self.protein(local, targets)
        if task == "dependency":
            return self.dependency(local, targets)
        raise ValueError(f"Unknown gene supervision task: {task}")
