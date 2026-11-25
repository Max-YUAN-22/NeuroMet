"""Neural role, cofactor and subsystem axes derived from the pinned physical GEM."""
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import sparse

from metacompass.v7_network import Network, load_network, representation_graph_sha256

COFACTOR_FAMILIES = (
    ("ATP", "ADP", "AMP"),
    ("NAD+", "NADH"),
    ("NADP+", "NADPH"),
    ("FAD", "FADH2"),
    ("FMN", "FMNH2"),
    ("ubiquinone", "ubiquinol"),
    ("CoA",), ("Pi",), ("H2O",), ("H+",),
)
ROLE_NAMES = ("forward_consumed", "forward_produced", "reverse_consumed", "reverse_produced")


@dataclass(frozen=True)
class NeuralGEM:
    physical: Network
    roles: tuple
    core_roles: tuple
    bus_roles: tuple
    bus_species: np.ndarray
    bus_attention: np.ndarray
    parent: np.ndarray
    module_species: sparse.csr_matrix
    inventory: dict

    @property
    def graph_sha256(self):
        digest = hashlib.sha256(representation_graph_sha256(replace(
            self.physical, neural_roles=self.roles,
        )).encode())
        for row in (self.bus_species, self.bus_attention, self.parent, self.module_species.indptr,
                    self.module_species.indices):
            digest.update(np.asarray(row, dtype="<i8").tobytes())
        return digest.hexdigest()


def derive(net, registry, permute=None):
    compounds = [registry["metabolites"][ident] for ident in net.species]
    families = {name.casefold(): i for i, family in enumerate(COFACTOR_FAMILIES) for name in family}
    names = [value["name"].strip().casefold() for value in compounds]
    parents = [value.get("metsNoComp") or ident for value, ident in zip(compounds, net.species, strict=True)]
    parent_lookup = {name: i for i, name in enumerate(sorted(set(parents)))}
    bus = np.array([i for i, name in enumerate(names) if name in families], dtype=np.int64)
    is_bus = np.isin(np.arange(len(names)), bus)
    entries = net.stoichiometry.tocoo()
    weights = np.log1p(np.abs(entries.data)).astype(np.float32)
    roles = []
    for forward, sign in ((True, -1), (True, 1), (False, 1), (False, -1)):
        permitted = net.bounds[entries.col, 1] > 0 if forward else net.bounds[entries.col, 0] < 0
        keep = permitted & (np.sign(entries.data) == sign)
        roles.append(sparse.csr_matrix((weights[keep], (entries.row[keep], entries.col[keep])),
                                       shape=entries.shape))

    original = tuple(roles)
    neural_changed = 0
    if permute is not None:
        degrees = np.stack([role.getnnz(axis=1) for role in roles], axis=1)
        strata = defaultdict(list)
        for i in np.flatnonzero(~is_bus):
            strata[(net.species_compartment[i], *degrees[i])].append(i)
        rng = np.random.default_rng(permute)
        order = np.arange(len(names))
        for members in strata.values():
            order[members] = rng.permutation(members)
        roles = [role[order].tocsr() for role in roles]
        neural_changed = sum(a.nnz-a.sign().multiply(b.sign()).nnz for a, b in zip(original, roles, strict=True))
    core = tuple(sparse.diags(~is_bus, dtype=np.float32).dot(role).tocsr() for role in roles)
    bus_roles = tuple(role[bus].tocsr() for role in roles)

    bus_attention = np.eye(len(bus), dtype=bool)
    chemical_groups = np.array([families[names[j]] for j in bus])
    locations = net.species_compartment[bus]
    bus_attention |= (chemical_groups[:, None] == chemical_groups[None, :]) & (
        locations[:, None] == locations[None, :]
    )
    # Connect copies only when an annotated signed reaction actually transports the same compound.
    v = net.stoichiometry[bus].toarray()
    r_with_direction = (net.bounds[:, 1] > 0) | (net.bounds[:, 0] < 0)
    for i in range(len(bus)):
        for j in range(i):
            if parents[bus[i]] == parents[bus[j]] and locations[i] != locations[j]:
                if np.any((v[i] * v[j] < 0) & r_with_direction):
                    bus_attention[i, j] = bus_attention[j, i] = True

    # Use the actual biochemical membership for both arms. Rewiring tests ordinary ports
    # with the same physical chemistry, GPR, cofactor routes, and hierarchy held fixed.
    ordinary_incidence = sparse.diags(~is_bus, dtype=np.float32) @ abs(net.stoichiometry.sign())
    species_module = (net.module_reaction @ ordinary_incidence.T).tocsr()
    species_module.data[:] = 1.
    ordinary = sum(role.getnnz(axis=0) for role in core)
    cofactor = sum(role.getnnz(axis=0) for role in bus_roles)
    per_compartment = Counter((names[i], net.compartments[net.species_compartment[i]]) for i in bus)
    inventory = {
        "physical_shape": list(net.stoichiometry.shape),
        "physical_nonzero": int(net.stoichiometry.nnz),
        "physical_sha256": net.physical_sha256,
        "cofactor_species": len(bus),
        "cofactor_physical_nonzero": int(net.stoichiometry[bus].nnz),
        "ordinary_physical_nonzero": int(net.stoichiometry[~is_bus].nnz),
        "role_names": ROLE_NAMES,
        "ordinary_role_edges": [int(r.nnz) for r in core],
        "cofactor_role_edges": [int(r.nnz) for r in bus_roles],
        "bus_only_reactions": int(((ordinary == 0) & (cofactor > 0)).sum()),
        "ordinary_ports_rewired": int(neural_changed),
        "cofactor_members": [{"id": net.species[i], "name": compounds[i]["name"],
                              "compartment": net.compartments[net.species_compartment[i]]} for i in bus],
        "partner_coverage": {
            "/".join(family): {
                "species_by_name": {name: names.count(name.casefold()) for name in family},
                "complete_compartments": [c for c in net.compartments
                                          if all(per_compartment[(n.casefold(), c)] for n in family)],
            } for family in COFACTOR_FAMILIES if len(family) > 1
        },
        "bus_attention_links": int(bus_attention.sum()),
        "modules": len(net.modules),
        "concepts": len(net.concepts),
    }
    return NeuralGEM(net, tuple(roles), core, bus_roles, bus, bus_attention,
                     np.array([parent_lookup[p] for p in parents]), species_module, inventory)


def load_graph(data_path, rewired_seed=None):
    data = Path(data_path)
    registry = json.loads((data / "processed/network_registry.json").read_text())
    return derive(load_network(data), registry, rewired_seed)
