"""Study-separated shrinkage and assay-local Human-GEM feature kernels."""
from collections import defaultdict

import numpy as np
import torch
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist

from data_pipeline.v3_network import compile_graph
from metacompass.metabolite_benchmark import ridge, standardize, verify_split
from metacompass.v3_refinement import center_groups
from models.foundation_v3 import LogicLevel


MODES = ("real", "randomized", "generic")


def within_sample(x):
    from scipy.stats import rankdata

    n = np.isfinite(x).sum(1, keepdims=True).clip(1)
    return ((rankdata(x, axis=1, nan_policy="omit") - .5) / n).astype(np.float32)


def feature_axis(x):
    eligible = np.flatnonzero(np.isfinite(x).mean(0) >= .75)
    variance = np.nanvar(x[:, eligible], axis=0)
    varied = variance > 1e-5
    return eligible[varied][np.argsort(-variance[varied], kind="stable")[:1024]]


class Fold:
    def __init__(self, data, train, query):
        self.fit = data.indices(train)
        self.query = data.indices(query)
        verify_split(data, self.fit, self.query)
        self.train_studies = tuple(train)
        self.group = data.samples.iloc[self.fit].study.to_numpy()
        self.y, self.support, self.counts = data.training(train)
        self.base = np.full((len(self.query), self.y.shape[1]), .5, dtype=np.float32)
        x, q = (np.log2(1 + data.x[rows]) for rows in (self.fit, self.query))
        selected = feature_axis(x)
        self.rna = standardize(x[:, selected], q[:, selected])
        self.views = {}
        for name, a, b in (("log", x, q), ("rank", within_sample(x), within_sample(q))):
            selected = feature_axis(a)
            train_rna, query_rna = standardize(a[:, selected], b[:, selected])
            self.views[name] = (
                center_groups(train_rna.clip(-6, 6), self.group, self.train_studies),
                query_rna.clip(-6, 6),
            )

    def anchor(self, alpha):
        out = self.base.copy()
        out[:, self.support] = ridge(*self.rna, self.y[:, self.support], alpha)
        return out


@torch.inference_mode()
def reaction_evidence(x, graph):
    g = x.shape[1]
    values = torch.from_numpy(np.nan_to_num(x, nan=.5))
    known = torch.from_numpy(np.isfinite(x)).float()
    if graph["kind"] == "generic":
        source = torch.as_tensor(graph["generic_input"])
        return values[:, source].numpy(), known[:, source].numpy()
    values = torch.cat((values, values.new_zeros(len(x), 1)), dim=1)
    known = torch.cat((known, known.new_zeros(len(x), 1)), dim=1)
    for meta in graph["gpr_levels"]:
        v, k = LogicLevel(meta, g)(values, known)
        values = torch.cat((values, v), dim=1)
        known = torch.cat((known, k), dim=1)
    return values[:, graph["gpr_terminal"]].numpy(), known[:, graph["gpr_terminal"]].numpy()


def assay_ports(graph):
    by_species = defaultdict(list)
    flags = np.asarray(graph["reaction_class"])
    for rxn, species, role, coefficient in graph["edges"]:
        _, reverse, forward = flags[rxn]
        roles = (role, 1 - role)
        for direction, allowed in enumerate((forward, reverse)):
            if allowed:
                by_species[species].append((rxn, roles[direction], abs(coefficient)))
    by_assay = defaultdict(dict)
    for assay, species in graph["assay_links"]:
        for rxn, role, coefficient in by_species[species]:
            key = (rxn, role)
            by_assay[assay][key] = max(coefficient, by_assay[assay].get(key, 0.))
    return {
        assay: [(rxn, role, coefficient) for (rxn, role), coefficient in sorted(ports.items())]
        for assay, ports in by_assay.items()
    }


class ReactionBank:
    def __init__(self, data, genome, compounds, gene_registry, seeds, cap=None):
        genes = sorted({g for g in gene_registry.gem_ensembl.dropna() if g in genome["genes"]})
        gene_map = gene_registry.dropna(subset=["gem_ensembl"])
        gene_map = gene_map[~gene_map.gem_ensembl.duplicated(keep=False)]
        columns = dict(zip(gene_map.gem_ensembl, gene_map.gene_index, strict=True))
        genes = [g for g in genes if g in columns]
        axis = {"genes": genes, "ensembl": dict(zip(genes, genes, strict=True))}
        ranks = within_sample(np.asarray(data.x[:, [columns[g] for g in genes]]))
        self.values = {}
        self.real = compile_graph(genome, compounds, axis, "real", seeds[0], cap)
        self.ports = assay_ports(self.real)
        self.axis = axis
        for mode in MODES:
            for seed in seeds if mode != "real" else seeds[:1]:
                graph = self.real if mode == "real" else compile_graph(
                    genome, compounds, axis, mode, seed, cap
                )
                if mode == "generic":
                    n = len(graph["reactions"])
                    graph["generic_input"] = np.random.default_rng(seed).integers(
                        0, len(genes), n
                    ).tolist()
                    ports = self.ports
                else:
                    ports = assay_ports(graph)
                values, known = reaction_evidence(ranks, graph)
                self.values[mode, seed] = (np.where(known > 0, values, np.nan), ports)
        self.first_seed = seeds[0]

    def get(self, mode, seed):
        return self.values[mode, self.first_seed if mode == "real" else seed]


def kernel(a, b, nonlinear=False):
    if nonlinear:
        return np.exp(-cdist(a, b, "sqeuclidean") / max(1, 2 * a.shape[1]))
    return (a @ b.T / a.shape[1]).astype(np.float64)


def regression(k, t, target, strength, weights):
    mass = weights / weights.sum()
    center = k @ mass
    total = mass @ center
    k = k - center[:, None] - center[None, :] + total
    t = t - (t @ mass)[:, None] - center + total
    root = np.sqrt(weights)
    ymean = mass @ target
    k *= root[:, None] * root
    k.flat[::len(k)+1] += strength / len(k)
    return ymean + t @ (root * cho_solve(cho_factor(k), root * (target - ymean)))


def local_view(fold, values, ports, assay):
    fields = ports.get(assay)
    if not fields:
        return None
    rxn, role, coefficients = map(np.asarray, zip(*fields, strict=True))
    # Normalize on references only. Suppress almost-constant or frequently absent coverage.
    a, b = values[np.ix_(fold.fit, rxn)], values[np.ix_(fold.query, rxn)]
    eligible = (np.isfinite(a).mean(0) >= .7) & (np.nan_to_num(a, nan=.5).std(0) > .01)
    if not eligible.any():
        return None
    a, b = standardize(a[:, eligible], b[:, eligible])
    a = center_groups(a.clip(-5, 5), fold.group, fold.train_studies)
    b = b.clip(-5, 5)
    role, coefficients = role[eligible], np.sqrt(np.log1p(coefficients[eligible]))
    result = []
    for side in (0, 1):
        member = role == side
        if member.any():
            scale = coefficients[member] / np.linalg.norm(coefficients[member])
            result.append((side, a[:, member] * scale, b[:, member] * scale))
    return result


def predict(fold, strength, view="log", nonlinear=False, balance=True, local=None, blend=0.):
    a, b = fold.views[view]
    k, t = kernel(a, a, nonlinear), kernel(b, a, nonlinear)
    out = fold.base.copy()
    for assay in np.flatnonzero(fold.support):
        observed = np.isfinite(fold.y[:, assay])
        target = fold.y[observed, assay]
        counts = np.unique(fold.group[observed], return_counts=True, return_inverse=True)
        weights = len(target) / (len(counts[0]) * counts[2][counts[1]]) if balance else np.ones(len(target))
        ka, ta = k[np.ix_(observed, observed)], t[:, observed]
        if blend and (fields := local_view(fold, *local, assay)):
            for _, u, v in fields:
                u = u[observed]
                f = blend / len(fields)
                ka += f * (u @ u.T)
                ta += f * (v @ u.T)
        out[:, assay] = regression(ka, ta, target, strength, weights)
    return out
