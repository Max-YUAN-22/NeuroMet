"""Shared RNA tokenizer and target decoder for the ProgramHub and OmniPLE arms."""

from dataclasses import dataclass
import math

import torch
from torch import nn


FAMILY_GROUPS = {
    "metabolite": "met",
    "lipid": "met",
    "protein": "protein",
    "ptm": "protein",
    "rppa": "rppa",
    "drug": "drug_dependency",
    "dependency": "drug_dependency",
    "perturb": "perturb",
}

ENTITY_KINDS = {
    "metabolite": "compound",
    "lipid": "lipid",
    "protein": "gene",
    "ptm": "gene",
    "rppa": "gene",
    "drug": "compound",
    "dependency": "gene",
    "perturb": "intervention",
}


def _rank_gaussian(x, observed):
    """Observed-only fractional ranks with the average rank for tied values."""
    ordered, permutation = x.masked_fill(~observed, torch.inf).sort(dim=1)
    position = torch.arange(x.shape[1], device=x.device).expand_as(permutation)
    changes = ordered[:, 1:] != ordered[:, :-1]
    boundary = torch.ones_like(observed[:, :1])
    first = torch.where(torch.cat((boundary, changes), 1), position, 0).cummax(1).values
    last = torch.where(torch.cat((changes, boundary), 1), position, x.shape[1] - 1)
    last = last.flip((1,)).cummin(1).values.flip((1,))
    count = observed.sum(1, keepdim=True).clamp_min(1)
    probability = ((first + last + 1).float() / (2 * count)).clamp(1e-6, 1 - 1e-6)
    ranked = (math.sqrt(2) * torch.erfinv(2 * probability - 1)).to(x.dtype)
    return torch.zeros_like(x).scatter(1, permutation, ranked).masked_fill(~observed, 0)


def _weighted_softmax(scores, visible):
    """Masked softmax over the local neighbor dimension, including empty sets."""
    if not scores.shape[-1]:
        return scores
    masked = scores.float().masked_fill(~visible, -torch.inf)
    maximum = masked.amax(-1, keepdim=True)
    maximum = torch.where(torch.isfinite(maximum), maximum, 0)
    weights = (masked - maximum).exp()
    return (weights / weights.sum(-1, keepdim=True).clamp_min(1e-12)).to(scores.dtype)


class GeneTokens(nn.Module):
    """Gene-specific affine directions for the eight RNA channels."""

    def __init__(self, genes, width, descriptors):
        super().__init__()
        self.identity_offset = nn.Embedding(genes, width)
        nn.init.normal_(self.identity_offset.weight, std=.02)
        self.register_buffer("descriptors", descriptors)
        self.descriptor_projection = None if descriptors is None else nn.Linear(descriptors.shape[1], width)
        self.directions = nn.Parameter(torch.randn(8, width, width) * (.1 / math.sqrt(width)))
        self.direction_bias = nn.Parameter(torch.randn(8, width) * .02)
        self.norm = nn.LayerNorm(width)

    def identity(self):
        offsets = self.identity_offset.weight
        if self.descriptor_projection is None:
            return offsets
        return self.descriptor_projection(self.descriptors) + .1 * offsets

    def forward(self, channels):
        identity = self.identity()
        directions = torch.einsum("gd,cdf->gcf", identity, self.directions) + self.direction_bias
        return self.norm(identity + torch.einsum("bgc,gcd->bgd", channels, directions))


class SparseProgramPool(nn.Module):
    """Pool positive-weight edges without a dense sample-by-program-by-gene array."""

    def __init__(self, membership, gene_width, width, heads):
        super().__init__()
        membership = torch.as_tensor(membership, dtype=torch.float32).detach()
        if membership.ndim != 2:
            raise ValueError("Program membership must be a [program, gene] matrix")
        edges = membership.to_sparse_coo().coalesce()
        weights = edges.values()
        if not torch.isfinite(weights).all() or (weights < 0).any():
            raise ValueError("Program membership must contain finite nonnegative weights")
        keep = weights > 0
        program, gene = edges.indices()[:, keep]
        weights = weights[keep]
        self.programs = membership.shape[0]
        totals = weights.new_zeros(self.programs, dtype=torch.float64).index_add(0, program, weights.double())
        self.register_buffer("program", program)
        self.register_buffer("gene", gene)
        self.register_buffer("edge_weights", (weights / totals[program]).float())
        self.register_buffer("log_weights", weights.log())
        self.heads = heads
        self.head_width = width // heads
        self.query = nn.Parameter(torch.randn(self.programs, heads, self.head_width) * .02)
        self.identity = nn.Parameter(torch.randn(self.programs, width) * .02)
        self.register_buffer("missing", torch.zeros(width))
        self.key = nn.Linear(gene_width, width, bias=False)
        self.value = nn.Linear(gene_width, width, bias=False)
        self.output = nn.Linear(width + 3, width)

    def forward(self, tokens, z, observed):
        batch = tokens.shape[0]
        ends = self.program
        visible = observed[:, self.gene]
        keys = self.key(tokens).unflatten(-1, (self.heads, self.head_width))[:, self.gene]
        values = self.value(tokens)[:, self.gene]
        scores = (keys * self.query[ends]).sum(-1).float() / math.sqrt(self.head_width)
        scores = (scores + self.log_weights[None, :, None]).masked_fill(~visible[..., None], -torch.inf)
        index = ends[None, :, None].expand(batch, -1, self.heads)
        maxima = scores.new_full((batch, self.programs, self.heads), -torch.inf)
        maxima.scatter_reduce_(1, index, scores.detach(), reduce="amax", include_self=True)
        maximum = maxima[:, ends]
        maximum = maximum.masked_fill(~torch.isfinite(maximum), 0)
        attention = (scores - maximum).exp()
        mass = scores.new_zeros((batch, self.programs, self.heads)).index_add(1, ends, attention)
        attention = attention / mass[:, ends].clamp_min(1e-12)
        weights = self.edge_weights * visible
        coverage = weights.new_zeros((batch, self.programs)).index_add(1, ends, weights)
        member_z = z[:, self.gene].float()
        mean = torch.zeros_like(coverage).index_add(1, ends, weights * member_z)
        mean = mean / coverage.clamp_min(1e-12)
        square = weights * (member_z - mean[:, ends]).square()
        variance = torch.zeros_like(coverage).index_add(1, ends, square) / coverage.clamp_min(1e-12)
        std = (variance + 1e-8).sqrt().masked_fill(variance == 0, 0)
        weighted = attention.unsqueeze(-1) * values.unflatten(-1, (self.heads, self.head_width))
        pooled = weighted.new_zeros((batch, self.programs, weighted.shape[-2], weighted.shape[-1]))
        pooled = pooled.index_add(1, ends, weighted).flatten(2)
        summary = torch.cat((pooled, mean.unsqueeze(-1), std.unsqueeze(-1), coverage.unsqueeze(-1)), -1)
        program_tokens = self.output(summary.to(tokens.dtype)) + self.identity
        return torch.where(coverage.unsqueeze(-1) > 0, program_tokens, self.missing), coverage


class SharedProgramTrunk(nn.Module):
    def __init__(self, width, heads, layers, dropout):
        super().__init__()
        self.layers = nn.ModuleList(
            nn.TransformerEncoderLayer(width, heads, 2 * width, dropout, "gelu", batch_first=True, norm_first=True)
            for _ in range(layers)
        )
        self.norm = nn.LayerNorm(width)

    def forward(self, h, group=None):
        for layer in self.layers:
            h = layer(h)
        return self.norm(h)


@dataclass
class ProgramState:
    hub: torch.Tensor
    genes: torch.Tensor
    z: torch.Tensor
    observed: torch.Tensor
    program_coverage: torch.Tensor
    global_rank: torch.Tensor
    hub_visible: torch.Tensor


class FamilyInteraction(nn.Module):
    def __init__(self, width, rank):
        super().__init__()
        self.context = nn.Sequential(nn.Linear(width + rank + 2, width), nn.GELU(), nn.Linear(width, rank))
        self.query = nn.Linear(width, rank, bias=False)
        self.absolute = nn.Linear(rank, 1, bias=False)
        self.bias = nn.Linear(width, 1)

    def forward(self, query, context):
        interaction = self.context(context) * self.query(query)
        absolute = (self.absolute(interaction) + self.bias(query)).squeeze(-1)
        return absolute, interaction


class ProgramHub(nn.Module):
    """RNA-only shared tokenizer, injectable trunk and family-specific target readout.

    ``ridge`` is an externally fitted reference on the same target and assay scale.
    ``target_id`` uses caller-declared IDs for supported panel-private unknowns;
    ``-1`` leaves that offset disabled. Family, descriptors and panel identity are
    used after the trunk, preserving an RNA-only default sample representation.
    """

    def __init__(self, membership, fit_mean, fit_std, descriptor_dim, *, gene_descriptors=None,
                 width=96, gene_width=32, heads=4, layers=3, registers=4, rank=16,
                 families=tuple(FAMILY_GROUPS), panels=0, targets=0, trunk=None, dropout=.1,
                 target_identity=True, ablation="none"):
        super().__init__()
        if (min(width, gene_width, heads, registers, rank) < 1 or width % heads or
                min(layers, panels, targets, descriptor_dim) < 0 or not 0 <= dropout < 1):
            raise ValueError("Invalid ProgramHub dimensions")
        families = tuple(families)
        if "rna" in families or len(set(families)) != len(families):
            raise ValueError("Prediction families must be unique and reserve 'rna' for reconstruction")
        fit_mean = torch.as_tensor(fit_mean, dtype=torch.float32).detach().clone()
        fit_std = torch.as_tensor(fit_std, dtype=torch.float32).detach().clone()
        if (fit_mean.ndim != 1 or not fit_mean.numel() or fit_mean.shape != fit_std.shape or
                not torch.isfinite(fit_mean).all() or not torch.isfinite(fit_std).all() or (fit_std < 0).any()):
            raise ValueError("Fit RNA means and standard deviations must be finite aligned vectors")
        self.register_buffer("fit_mean", fit_mean)
        self.register_buffer("fit_std", torch.where(fit_std > 0, fit_std, 1))
        genes = len(fit_mean)
        if gene_descriptors is not None:
            gene_descriptors = torch.as_tensor(gene_descriptors, dtype=torch.float32).detach().clone()
            if (gene_descriptors.ndim != 2 or len(gene_descriptors) != genes or
                    not torch.isfinite(gene_descriptors).all()):
                raise ValueError("Gene descriptors must be finite and aligned to the RNA gene axis")
        self.gene_tokens = GeneTokens(genes, gene_width, gene_descriptors)
        self.program_pool = SparseProgramPool(membership, gene_width, width, heads)
        if torch.as_tensor(membership).shape[-1] != genes:
            raise ValueError("Program membership must share the fit RNA gene axis")
        self.registers = nn.Parameter(torch.randn(registers, width) * .02)
        self.trunk = SharedProgramTrunk(width, heads, layers, dropout) if trunk is None else trunk
        self.global_skip = nn.Linear(genes, rank, bias=False)
        self.panel_offsets = nn.Embedding(panels, width) if panels else None
        self.target_offsets = nn.Embedding(targets, width) if targets else None
        self.target_identity = target_identity
        if ablation not in ("none", "no-skip", "no-programs", "no-descriptors"):
            raise ValueError("Unknown ProgramHub ablation")
        self.ablation = ablation
        if self.target_offsets is not None:
            nn.init.zeros_(self.target_offsets.weight)
        if self.panel_offsets is not None:
            nn.init.zeros_(self.panel_offsets.weight)
        self.descriptor_dim = descriptor_dim
        self.entity_kind = {family: ENTITY_KINDS.get(family, family) for family in families}
        self.entity_projection = nn.ModuleDict({
            kind: nn.Linear(descriptor_dim, width) for kind in sorted(set(self.entity_kind.values()))
        })
        self.descriptor_encoder = nn.ModuleDict({
            family: nn.Sequential(nn.GELU(), nn.Linear(width, width))
            for family in families
        })
        self.gene_query = nn.Linear(gene_width, width)
        self.program_read = nn.MultiheadAttention(width, heads, batch_first=True)
        self.local_query = nn.Linear(width, gene_width, bias=False)
        self.local_key = nn.Linear(gene_width, gene_width, bias=False)
        self.local_value = nn.Linear(gene_width, width, bias=False)
        self.interactions = nn.ModuleDict({name: FamilyInteraction(width, rank) for name in (*families, "rna")})
        self.residual_heads = nn.ModuleDict({name: nn.Linear(rank, 1, bias=False) for name in families})
        for residual in self.residual_heads.values():
            nn.init.zeros_(residual.weight)

    def encode(self, x, observed, *, group=None):
        """Tokenize currently visible RNA and encode it without any target metadata."""
        if x.ndim != 2 or x.shape != observed.shape or x.shape[1] != self.fit_mean.numel():
            raise ValueError("RNA values and observation mask must share the [batch, gene] shape")
        if observed.dtype != torch.bool:
            raise ValueError("RNA observation mask must be Boolean")
        if torch.isinf(x).any() or (observed & x.isnan()).any():
            raise ValueError("Observed RNA must be finite, and infinity cannot represent missing RNA")
        safe = torch.where(observed, x, self.fit_mean)
        z = ((safe - self.fit_mean) / self.fit_std).masked_fill(~observed, 0)
        angle = z * (math.pi / 2)
        ranks = _rank_gaussian(safe, observed)
        channels = torch.stack((z, ranks, safe / 10, angle.sin(), angle.cos(),
                                (2 * angle).sin(), (2 * angle).cos(), observed.to(z.dtype)), -1)
        tokens = self.gene_tokens(channels.masked_fill(~observed[..., None], 0))
        programs, coverage = self.program_pool(tokens, z, observed)
        registers = self.registers.expand(x.shape[0], -1, -1)
        if self.ablation == "no-programs":
            programs, coverage = torch.zeros_like(programs), torch.zeros_like(coverage)
        h = self.trunk(torch.cat((programs, registers), 1), group=group)
        visible = torch.cat((coverage > 0, torch.ones_like(registers[..., 0], dtype=torch.bool)), 1)
        global_rank = self.global_skip(z)
        if self.ablation == "no-skip":
            global_rank = torch.zeros_like(global_rank)
        return ProgramState(h, tokens, z, observed, coverage, global_rank, visible)

    def _read(self, state, query, local_idx, cis_idx, family):
        if local_idx.ndim != 2 or local_idx.shape[0] != query.shape[0]:
            raise ValueError("Target-local indices must be [target, max_neighbors]")
        native_query = query.expand(state.hub.shape[0], -1, -1)
        program, _ = self.program_read(native_query, state.hub, state.hub,
                                       key_padding_mask=~state.hub_visible, need_weights=False)
        indices = local_idx.clamp_min(0)
        available = local_idx.ge(0) & state.observed[:, indices]
        neighborhood = state.genes[:, indices]
        keys = self.local_key(neighborhood)
        scores = (keys * self.local_query(query)[None, :, None]).sum(-1) / math.sqrt(keys.shape[-1])
        attention = _weighted_softmax(scores, available)
        local = self.local_value((attention.unsqueeze(-1) * neighborhood).sum(-2))
        cis_idx = local_idx.new_full((len(query),), -1) if cis_idx is None else cis_idx
        if cis_idx.shape != (len(query),):
            raise ValueError("Cis gene indices must be [target]")
        safe = cis_idx.clamp_min(0)
        cis_visible = cis_idx.ge(0) & state.observed[:, safe]
        cis = state.z[:, safe].masked_fill(~cis_visible, 0)
        global_rank = state.global_rank[:, None, :].expand(-1, len(query), -1)
        context = torch.cat((program + local, global_rank, cis.unsqueeze(-1), cis_visible.unsqueeze(-1)), -1)
        return self.interactions[family](query, context)

    @staticmethod
    def _offset(embeddings, ids, device):
        if embeddings is None:
            raise ValueError("No declared embeddings exist for supplied panel or target IDs")
        ids = torch.as_tensor(ids, dtype=torch.long, device=device)
        return embeddings(ids.clamp_min(0)).masked_fill(ids.unsqueeze(-1) < 0, 0)

    def decode(self, state, descriptor, local_idx, *, family="metabolite", panel_id=None,
               cis_idx=None, ridge=None, eta=1., target_id=None, return_features=False):
        """Read one homogeneous panel from an encoded batch of RNA samples."""
        if descriptor.ndim != 2 or descriptor.shape[1] != self.descriptor_dim:
            raise ValueError("Target descriptors must be [target, descriptor_dim]")
        if self.ablation == "no-descriptors":
            descriptor = torch.zeros_like(descriptor)
        embedded = self.entity_projection[self.entity_kind[family]](descriptor)
        query = self.descriptor_encoder[family](embedded)
        if panel_id is not None:
            panel_id = torch.as_tensor(panel_id, device=query.device)
            if panel_id.ndim and panel_id.shape != (len(query),):
                raise ValueError("Panel IDs must be scalar or [target]")
            if self.panel_offsets is not None or (panel_id >= 0).any():
                query = query + .25 * self._offset(self.panel_offsets, panel_id, query.device)
        if self.target_identity and target_id is not None:
            target_id = torch.as_tensor(target_id, device=query.device)
            if target_id.shape != (len(query),):
                raise ValueError("Panel-private target IDs must be [target]")
            if self.target_offsets is not None or (target_id >= 0).any():
                query = query + .1 * self._offset(self.target_offsets, target_id, query.device)
        absolute, interaction = self._read(state, query, local_idx, cis_idx, family)
        residual = self.residual_heads[family](interaction).squeeze(-1) / math.sqrt(interaction.shape[-1])
        residual = residual * eta
        if ridge is not None and ridge.shape != absolute.shape:
            raise ValueError("Reference Ridge predictions must be [batch, target]")
        prediction = absolute if ridge is None else ridge.detach() + residual
        result = {"absolute": absolute, "residual": residual, "prediction": prediction,
                  "program_coverage": state.program_coverage}
        if return_features:
            result["interaction"] = interaction
        return result

    def reconstruct(self, x, observed, reconstruct_idx, *, hidden=None, local_idx=None):
        """Predict masked RNA genes after removing the same cells from all RNA paths."""
        if reconstruct_idx.ndim != 1:
            raise ValueError("Reconstruction gene indices must be [target]")
        if hidden is not None:
            if hidden.shape != observed.shape or hidden.dtype != torch.bool:
                raise ValueError("The reconstruction hide mask must be Boolean and align with RNA")
            observed = observed & ~hidden
        state = self.encode(x, observed)
        query = self.gene_query(self.gene_tokens.identity()[reconstruct_idx])
        if local_idx is None:
            local_idx = reconstruct_idx.new_empty((len(reconstruct_idx), 0))
        result, _ = self._read(state, query, local_idx, None, "rna")
        return result

    def forward(self, x, observed, descriptor, local_idx, *, family="metabolite", panel_id=None,
                cis_idx=None, ridge=None, eta=1., group=None, target_id=None):
        group = FAMILY_GROUPS.get(family) if group is None else group
        return self.decode(self.encode(x, observed, group=group), descriptor, local_idx,
                           family=family, panel_id=panel_id, cis_idx=cis_idx, ridge=ridge, eta=eta,
                           target_id=target_id)
