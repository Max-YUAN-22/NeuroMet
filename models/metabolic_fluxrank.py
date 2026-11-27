"""Shared metabolic readout and signed Human-GEM prior."""
from collections import defaultdict
from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class FluxGraph:
    trees: tuple
    edges: tuple


def compile_gpr(tree, index):
    if "gene" in tree:
        return index.get(tree["gene"])
    operator, children = next(iter(tree.items()))
    if operator not in ("and", "or"):
        raise ValueError(f"Unknown GPR operator {operator}")
    mapped = [compile_gpr(child, index) for child in children]
    if operator == "and" and any(c is None for c in mapped):
        return None
    visible = tuple(c for c in mapped if c is not None)
    if not visible:
        return None
    return visible[0] if len(visible) == 1 else (operator, visible)


def compile_graph(registry, parents, gene_aliases):
    """Sum stoichiometry for each unlocalized parent, cancelling pure transport."""
    metabolites = {k: v.get("metsNoComp") or k for k, v in registry["metabolites"].items()}
    targets = defaultdict(list)
    for i, parent in enumerate(parents):
        if parent:
            targets[parent].append(i)
    trees, edges = [], []
    for reaction in registry["reactions"].values():
        if not reaction["gpr"]:
            continue
        net = defaultdict(float)
        for sign, side in ((1, "products"), (-1, "substrates")):
            for species, coefficient in reaction[side]:
                parent = metabolites[species]
                if parent in targets:
                    net[parent] += sign * coefficient
        if not any(net.values()):
            continue
        tree = compile_gpr(reaction["gpr"], gene_aliases)
        if tree is None:
            continue
        for parent, s in net.items():
            if s:
                edges.extend((target, len(trees), s) for target in targets[parent])
        trees.append(tree)
    return FluxGraph(tuple(trees), tuple(edges))


class _GPRLevel(nn.Module):
    def __init__(self, gates, temperature):
        super().__init__()
        width = max(len(children) for _, children in gates)
        self.register_buffer("index", torch.tensor([children + (0,) * (width - len(children))
                                                   for _, children in gates], dtype=torch.long))
        self.register_buffer("sign", torch.tensor([(-1 if op == "and" else 1) for op, _ in gates]))
        sizes = torch.tensor([len(children) for _, children in gates])
        self.register_buffer("mask", torch.arange(width)[None] < sizes[:, None])
        self.register_buffer("log_size", sizes.log())
        self.temperature = temperature

    def forward(self, values):
        # log-mean-exp keeps one-option and equal-input gates on the same scale.
        z = values[:, self.index] * (self.sign[:, None] / self.temperature)
        z = z.masked_fill(~self.mask, -torch.inf)
        return self.sign * self.temperature * (torch.logsumexp(z, dim=-1) - self.log_size)


class SignedFlux(nn.Module):
    def __init__(self, genes, targets, graph, temperature=.5, unsigned=False):
        super().__init__()
        if temperature <= 0:
            raise ValueError("The GPR temperature must be positive")
        levels, memo = defaultdict(list), {}

        def visit(tree):
            if isinstance(tree, int):
                if not 0 <= tree < genes:
                    raise ValueError("GPR gene index is out of bounds")
                return 0, tree
            if tree not in memo:
                op, sub = tree
                if op not in ("and", "or") or not sub:
                    raise ValueError("Invalid compiled GPR gate")
                children = tuple(map(visit, sub))
                depth = 1 + max(d for d, _ in children)
                memo[tree] = depth, len(levels[depth])
                levels[depth].append((op, children))
            return memo[tree]

        roots = tuple(map(visit, graph.trees))
        offsets, end = {0: 0}, genes
        self.levels = nn.ModuleList()
        for depth, gates in sorted(levels.items()):
            offsets[depth] = end
            self.levels.append(_GPRLevel([(op, tuple(offsets[d] + i for d, i in nodes))
                                          for op, nodes in gates], temperature))
            end += len(gates)
        edge = torch.as_tensor(graph.edges, dtype=torch.float32).reshape(-1, 3)
        if (not torch.isfinite(edge).all() or (edge[:, 2] == 0).any()
                or (edge[:, 0] < 0).any() or (edge[:, 0] >= targets).any()
                or (edge[:, 1] < 0).any() or (edge[:, 1] >= len(roots)).any()):
            raise ValueError("Invalid signed stoichiometric edge axis")
        self.register_buffer("roots", torch.tensor([offsets[d] + i for d, i in roots], dtype=torch.long))
        self.register_buffer("indices", edge[:, :2].long().T.contiguous())
        row_norm = torch.zeros(targets).index_add_(0, edge[:, 0].long(), edge[:, 2].square()).sqrt()
        coefficient = edge[:, 2] / row_norm[edge[:, 0].long()]
        self.register_buffer("coefficient", coefficient.abs() if unsigned else coefficient)
        self.edge_weight = nn.Parameter(torch.full((len(edge),), math.log(math.expm1(.1))))
        self.targets = targets

    def reaction_activity(self, x):
        values = x
        for layer in self.levels:
            values = torch.cat((values, layer(values)), dim=1)
        return values[:, self.roots]

    def readout(self, enzyme):
        if not self.edge_weight.numel():
            return enzyme.new_zeros((len(enzyme), self.targets))
        stoichiometry = torch.sparse_coo_tensor(
            self.indices, self.coefficient * F.softplus(self.edge_weight),
            size=(self.targets, len(self.roots)), check_invariants=False,
        ).coalesce()
        return torch.sparse.mm(stoichiometry, enzyme.T).T

    def forward(self, x):
        return self.readout(self.reaction_activity(x))


class FluxRankNet(nn.Module):
    def __init__(self, genes, targets, *, graph=None, unsigned=False, latent=32, hidden=128,
                 gene_dropout=.3, dropout=.35, noise=.05):
        super().__init__()
        self.gene_dropout, self.noise = nn.Dropout(gene_dropout), noise
        self.flux = None if graph is None or not graph.edges else SignedFlux(genes, targets, graph, unsigned=unsigned)
        self.flux_gate = nn.Parameter(torch.full((targets,), .05)) if self.flux is not None else None
        self.context = nn.Sequential(nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, latent))
        self.residual = nn.Sequential(nn.LayerNorm(latent), nn.Linear(latent, latent), nn.GELU(), nn.Dropout(dropout))
        self.readout = nn.Linear(latent, targets)
        self.input = nn.Linear(genes, hidden)

    def forward(self, x, reaction_activity=None):
        raw = x
        if self.training and self.noise:
            x = x + self.noise * torch.randn_like(x)
        z = self.context(self.input(self.gene_dropout(x)))
        z = z + self.residual(z)
        y = self.readout(z)
        if self.flux is not None:
            flux = self.flux(raw) if reaction_activity is None else self.flux.readout(reaction_activity)
            y = y + self.flux_gate.abs() * flux
        return y, z
