"""Full-resolution Human-GEM axes, exact GPR plans and separate neural routes."""
from collections import defaultdict
from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path
from xml.etree.ElementTree import iterparse

import numpy as np
from scipy import sparse


GROUP = "{http://www.sbml.org/sbml/level3/version1/groups/version1}"
CURRENCY = frozenset(("atp", "adp", "amp", "nadh", "nad+", "nadph", "nadp+", "h2o", "h+", "coa", "pi"))
CONCEPTS = (
    ("energy_redox", ("glycol", "citric", "oxidative phosphorylation", "pentose", "redox", "glutathione")),
    ("lipid", ("lipid", "fatty", "sterol", "sphingo", "cholester", "bile acid", "eicosanoid")),
    ("amino_acid", ("amino", "glutam", "tryptoph", "phenyl", "methion", "urea", "argin", "lysine", "glycine")),
    ("nucleotide", ("purine", "pyrimid", "nucleotide", "nucleoside")),
    ("carbohydrate", ("fructose", "glucose", "sugar", "glycan", "glycogen", "galactose", "starch")),
    ("cofactor", ("vitamin", "folate", "cofactor", "nicotin", "porphyrin", "thiamine", "ubiquinone")),
    ("transport_boundary", ("transport", "exchange", "demand")),
)


@dataclass(frozen=True)
class LogicLevel:
    children: np.ndarray
    required: np.ndarray


@dataclass(frozen=True)
class Network:
    genes: tuple[str, ...]
    reactions: tuple[str, ...]
    species: tuple[str, ...]
    compartments: tuple[str, ...]
    modules: tuple[str, ...]
    concepts: tuple[str, ...]
    species_compartment: np.ndarray
    bounds: np.ndarray
    stoichiometry: sparse.csr_matrix
    neural_roles: tuple[sparse.csr_matrix, ...]
    levels: tuple[LogicLevel, ...]
    roots: np.ndarray
    gene_reaction: sparse.csr_matrix
    module_reaction: sparse.csr_matrix
    concept_module: sparse.csr_matrix
    physical_sha256: str
    neural_permuted_ports: int = 0


def logic_plan(rules, genes):
    """Intern shared subexpressions and index each gate by depth without DNF expansion."""
    gene_index = {gene: i for i, gene in enumerate(genes)}
    gates = defaultdict(dict)
    unknown = (0, len(genes))

    def visit(tree):
        if not tree:
            return unknown, ()
        if "gene" in tree:
            gene = gene_index[tree["gene"]]
            return (0, gene), (gene,)
        operator, members = next(iter(tree.items()))
        if operator not in ("and", "or") or len(members) < 2:
            raise ValueError("Invalid GPR Boolean gate")
        parsed = [visit(child) for child in members]
        children = tuple(sorted({key for key, _ in parsed}))
        depth = 1 + max(level for level, _ in children)
        children_key = (operator == "and", children)
        level = gates[depth]
        node = level.setdefault(children_key, len(level))
        return (depth, node), tuple(sorted({gene for _, leaves in parsed for gene in leaves}))

    parsed = [visit(rule) for rule in rules]
    offsets = {0: 0}
    offset = len(genes) + 1
    levels = []
    for depth, gates_in_level in sorted(gates.items()):
        offsets[depth] = offset
        width = max(len(children) for _, children in gates_in_level)
        indices = np.full((len(gates_in_level), width), -1, dtype=np.int64)
        required = []
        for row, (is_and, children) in enumerate(gates_in_level):
            indices[row, :len(children)] = [offsets[d] + i for d, i in children]
            required.append(is_and)
        levels.append(LogicLevel(indices, np.asarray(required, dtype=bool)))
        offset += len(gates_in_level)
    roots = np.array([offsets[depth] + node for (depth, node), _ in parsed], dtype=np.int64)
    gene_rows, reaction_cols = [], []
    for reaction, (_, leaves) in enumerate(parsed):
        gene_rows.extend(leaves)
        reaction_cols.extend([reaction] * len(leaves))
    return tuple(levels), roots, incidence(gene_rows, reaction_cols, (len(genes), len(rules)))


def incidence(rows, columns, shape):
    matrix = sparse.csr_matrix((np.ones(len(rows), np.float32), (rows, columns)), shape=shape)
    matrix.data.fill(1)
    return matrix


def subsystem_members(path):
    groups = defaultdict(set)
    group_name = None
    for event, node in iterparse(path, events=("start", "end")):
        if event == "start" and node.tag == GROUP + "group":
            group_name = node.attrib[GROUP + "name"]
        if event == "end":
            if node.tag == GROUP + "member" and group_name is not None:
                groups[group_name].add(node.attrib[GROUP + "idRef"].removeprefix("R_"))
            if node.tag == GROUP + "group":
                group_name = None
            node.clear()
    if not groups:
        raise ValueError("Human-GEM SBML is missing subsystem membership")
    return dict(groups)


def hierarchy(groups, reactions):
    lookup = {reaction: i for i, reaction in enumerate(reactions)}
    assigned = {ident for members in groups.values() for ident in members}
    if not assigned <= set(reactions):
        raise ValueError("Subsystem references an unknown reaction")
    groups = dict(groups)
    if set(reactions) - assigned:
        groups["Unassigned reactions"] = set(reactions) - assigned
    names = tuple(sorted(groups))
    pairs = [(i, lookup[r]) for i, name in enumerate(names) for r in sorted(groups[name])]
    row, column = zip(*pairs, strict=True)
    module_reaction = incidence(row, column, (len(names), len(reactions)))
    concepts = tuple(name for name, _ in CONCEPTS) + ("other",)
    concept_index = [
        next((i for i, (_, patterns) in enumerate(CONCEPTS)
              if any(p in name.casefold() for p in patterns)), len(CONCEPTS))
        for name in names
    ]
    return names, concepts, module_reaction, incidence(
        concept_index, np.arange(len(names)), (len(concepts), len(names)),
    )


def compile_network(registry, axes, stoichiometry, groups):
    species, reactions = tuple(axes["species"]), tuple(axes["reactions"])
    genes = tuple(sorted(registry["genes"]))
    if (len(set(species)) != len(species) or len(set(reactions)) != len(reactions)
            or set(species) != set(registry["metabolites"]) or set(reactions) != set(registry["reactions"])):
        raise ValueError("Human-GEM axes and registry disagree")
    s = stoichiometry.tocsr(copy=True)
    s.sum_duplicates()
    s.sort_indices()
    if s.shape != (len(species), len(reactions)) or s.nnz != axes["matrix_nnz"]:
        raise ValueError("Unexpected physical stoichiometry dimensions or support")
    entries = s.tocoo()
    bounds = np.asarray([(registry["reactions"][r]["lower_bound"], registry["reactions"][r]["upper_bound"])
                         for r in reactions], dtype=np.float64)
    compartments = tuple(sorted(registry["compartments"]))
    comp = np.array([compartments.index(registry["metabolites"][m]["compartment"]) for m in species])
    currency = np.asarray([registry["metabolites"][m]["name"].strip().casefold() in CURRENCY for m in species])
    values = np.log1p(np.abs(entries.data)) * np.where(currency[entries.row], .4, 1.)
    roles = []
    for direction, sign in ((1, -1), (1, 1), (-1, -1), (-1, 1)):
        permitted = bounds[entries.col, 1] > 0 if direction == 1 else bounds[entries.col, 0] < 0
        keep = permitted & (np.sign(entries.data) == sign * direction)
        roles.append(sparse.csr_matrix((values[keep].astype(np.float32),
                                       (entries.row[keep], entries.col[keep])), shape=s.shape))
    rules = [registry["reactions"][r]["gpr"] for r in reactions]
    levels, roots, gene_reaction = logic_plan(rules, genes)
    modules, concepts, module_reaction, concept_module = hierarchy(groups, reactions)
    digest = hashlib.sha256(json.dumps([species, reactions], separators=(",", ":")).encode())
    for array in (s.indptr.astype("<i8"), s.indices.astype("<i8"), s.data.astype("<f8"), bounds.astype("<f8")):
        digest.update(array.tobytes())
    return Network(genes, reactions, species, compartments, modules, concepts, comp, bounds, s, tuple(roles),
                   levels, roots, gene_reaction, module_reaction, concept_module, digest.hexdigest())


def load_network(data):
    data = Path(data)
    p = data / "processed"
    registry = json.loads((p / "network_registry.json").read_text())
    axes = json.loads((p / "network_axes.json").read_text())
    xml = data / "source/human-gem/Human-GEM.xml"
    return compile_network(registry, axes, sparse.load_npz(p / "stoichiometry.npz"), subsystem_members(xml))


def structural_control(net, seed=3019):
    """Permute neural species endpoints within identical compartment/role-degree strata."""
    bins = defaultdict(list)
    degrees = np.stack([role.getnnz(axis=1) for role in net.neural_roles], axis=1)
    for i, (compartment, signature) in enumerate(zip(net.species_compartment, degrees, strict=True)):
        bins[(int(compartment), *signature)].append(i)
    permutation = np.arange(len(net.species))
    rng = np.random.default_rng(seed)
    for indices in bins.values():
        permutation[indices] = rng.permutation(indices)
    roles = tuple(role[permutation].tocsr() for role in net.neural_roles)
    changed = sum(a.nnz - a.sign().multiply(b.sign()).nnz
                  for a, b in zip(net.neural_roles, roles, strict=True))
    return replace(net, neural_roles=roles, neural_permuted_ports=changed)


def assay_routes(net, keys, mapping):
    """No cross-compartment guesses. Candidate species are supplied by the audited mapping."""
    lookup = {identity: i for i, identity in enumerate(net.species)}
    pairs = [(j, lookup[species]) for j, key in enumerate(keys)
             for species in sorted(set(mapping.get(key, ()))) if species in lookup]
    rows, columns = zip(*pairs, strict=True) if pairs else ((), ())
    return incidence(rows, columns, (len(keys), len(net.species)))


def representation_graph_sha256(net):
    """Pin the GPR DAG, neural roles and hierarchy as well as physical constraints."""
    digest = hashlib.sha256(net.physical_sha256.encode())
    digest.update(json.dumps([net.genes, net.compartments, net.modules, net.concepts],
                             separators=(",", ":")).encode())
    for index in (net.species_compartment, net.roots):
        digest.update(np.asarray(index, dtype="<i8").tobytes())
    for level in net.levels:
        digest.update(level.children.astype("<i8").tobytes())
        digest.update(level.required.tobytes())
    for relation in (*net.neural_roles, net.gene_reaction, net.module_reaction, net.concept_module):
        digest.update(relation.indptr.astype("<i8").tobytes())
        digest.update(relation.indices.astype("<i8").tobytes())
        digest.update(relation.data.astype("<f4").tobytes())
    return digest.hexdigest()
