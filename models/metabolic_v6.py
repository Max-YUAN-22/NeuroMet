"""Direct multi-assay prediction with context-dependent enzyme neighborhoods."""
from collections import defaultdict

import numpy as np
import torch
from torch import nn


def _genes(rule):
    if not rule:
        return set()
    if "gene" in rule:
        return {rule["gene"]}
    return set().union(*(_genes(child) for child in next(iter(rule.values()))))


def reaction_ports(data, keys):
    """Compile two enzyme-to-analyte routes for possible production and consumption."""
    destinations = defaultdict(list)
    for index, key in enumerate(keys):
        destinations[key].append(index)
    by_species = defaultdict(list)
    for key, species in data.graph_mapping().items():
        for identifier in species:
            by_species[identifier].extend(destinations.get(key, []))
    gene_index = {data.axis["ensembl"][g]: i for i, g in enumerate(data.axis["genes"])}
    records = defaultdict(float)
    for reaction in data.network["reactions"].values():
        genes = [gene_index[g] for g in sorted(_genes(reaction["gpr"])) if g in gene_index]
        if not genes:
            continue
        for role, field in enumerate(("substrates", "products")):
            roles = []
            if reaction["upper_bound"] > 0:
                roles.append(role)
            if reaction["lower_bound"] < 0:
                roles.append(1 - role)
            for species, coefficient in reaction[field]:
                for target in by_species.get(species, []):
                    for effective in roles:
                        for gene in genes:
                            records[target * 2 + effective, gene] += np.log1p(abs(coefficient)) / len(genes)
    rows = sorted(records)
    target, gene = np.array(rows, dtype=np.int64).reshape(-1, 2).T
    weights = np.sqrt([records[k] for k in rows])
    weight_sum = np.bincount(target, weights=weights**2, minlength=len(keys)*2)
    weight = (weights / np.sqrt(weight_sum[target])).astype(np.float32)
    return target, gene, weight


class MetabolicPredictor(nn.Module):
    def __init__(self, n_genes, n_targets, ports, width=256, pretrained=None, local=True, joint=False, sources=0):
        super().__init__()
        self.n_targets = n_targets
        self.pretrained = pretrained
        self.project = nn.Linear(n_genes, width, bias=False)
        self.block = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width * 2),
                                   nn.GELU(), nn.Dropout(0.18), nn.Linear(width * 2, width))
        self.pre_project = nn.Linear(pretrained.width, width, bias=False) if pretrained else None
        self.drop = nn.Dropout(0.15)
        self.head = nn.Linear(width, n_targets)
        self.adapters = nn.ModuleList(nn.Sequential(nn.Linear(width, 32, bias=False),
                                                   nn.Linear(32, n_targets, bias=False)) for _ in range(sources))
        self.joint = joint
        if joint:
            self.assay_encoder = nn.Sequential(nn.Linear(n_targets, width, bias=False),
                                              nn.LayerNorm(width), nn.GELU(), nn.Linear(width, width))
        self.local = local
        if local:
            target, gene, weight = ports
            self.register_buffer("port", torch.as_tensor(target))
            self.register_buffer("gene", torch.as_tensor(gene))
            self.register_buffer("norm", torch.as_tensor(weight))
            self.port_weight = nn.Parameter(torch.empty(len(weight)).normal_(std=.03))
            self.context = nn.Linear(width, 2)
            self.role_weight = nn.Parameter(torch.ones(n_targets, 2))

    def encode(self, x, pre_x=None, mask=None):
        state = self.project(x)
        if self.pretrained is not None:
            state = state + self.pre_project(self.pretrained.encode(pre_x, mask))
        return state + .3 * self.block(state)

    def cross_modal_loss(self, state, y):
        valid = torch.isfinite(y)
        hidden = torch.rand_like(y) < .45
        context = valid & ~hidden
        values = torch.nan_to_num(y - .5)
        assay = self.assay_encoder(values * context * (self.n_targets / context.sum(1, keepdim=True).clamp_min(1)).sqrt())
        withheld = valid & hidden
        reconstruction = ((self.head(assay) - values).square() * withheld).sum() / withheld.sum().clamp_min(1)
        # Matched patients compete only with patients from the same source minibatch.
        state = nn.functional.normalize(state - state.mean(0), dim=1)
        assay = nn.functional.normalize(assay - assay.mean(0), dim=1)
        logits = state @ assay.T / .12
        pairs = torch.arange(len(y), device=y.device)
        alignment = (nn.functional.cross_entropy(logits, pairs) + nn.functional.cross_entropy(logits.T, pairs)) / 2
        return .15 * reconstruction + .012 * alignment

    def forward(self, x, pre_x=None, mask=None, return_state=False, expert=0):
        state = self.encode(self.drop(x), pre_x, mask)
        pred = self.head(self.drop(state))
        if self.adapters:
            pred = pred + self.adapters[expert](state)
        if self.local:
            evidence = x.index_select(1, self.gene) * (self.norm * self.port_weight)
            local = x.new_zeros((len(x), 2 * self.n_targets)).index_add(1, self.port, evidence)
            gate = (1 + .5 * self.context(state).tanh()).unsqueeze(1)
            pred = pred + (local.reshape(len(x), self.n_targets, 2) * gate * self.role_weight).sum(-1)
        return (pred, state) if return_state else pred
