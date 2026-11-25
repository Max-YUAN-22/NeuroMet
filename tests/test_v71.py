import numpy as np
import torch
from scipy import sparse

from metacompass.v7_network import assay_routes, compile_network
from metacompass.v71_network import derive
from metacompass.v71_train import correlation
from models.metabolic_v7 import SparseRoute
from models.metabolic_v71 import Configuration, FactorizedRoles, MetabolicV71


def fixture(rewire=None):
    genes = ("a", "b", "c", "d")
    enzymes = ({"and": [{"gene": "a"}, {"gene": "b"}]},
               {"or": [{"gene": "c"}, {"gene": "d"}]}, None)
    reactions = {f"r{i}": {"lower_bound": -10 if i == 1 else 0, "upper_bound": 10, "gpr": rule}
                 for i, rule in enumerate(enzymes)}
    species = {label: {"name": name, "compartment": "c", "metsNoComp": label}
               for label, name in (("atp", "ATP"), ("adp", "ADP"), ("nad", "NAD+"), ("nadh", "NADH"),
                                   ("x", "x"), ("y", "y"), ("z", "z"), ("w", "w"))}
    registry = {"genes": dict.fromkeys(genes), "metabolites": species, "reactions": reactions,
                "compartments": {"c": "cytosol"}}
    matrix = sparse.csr_matrix(np.array([[-2, 1, -1], [2, -1, 1], [0, -1, 0], [0, 1, 0],
                                         [-1, 0, 0], [-1, 0, 0], [1, 0, 0], [1, 0, 0]]))
    physical = compile_network(registry, {"species": list(species), "reactions": list(reactions),
                                          "matrix_nnz": matrix.nnz}, matrix,
                               {"Glycolysis": {"r0", "r2"}, "Purine metabolism": {"r1"}})
    graph = derive(physical, registry, rewire)
    mapping = assay_routes(physical, ["known", "unknown", "cofactor"], {"known": ["z"], "cofactor": ["atp"]})
    return graph, mapping


def model(rewire=None):
    graph, mapping = fixture(rewire)
    spec = Configuration(12, 5, 3, 16, 2, True, True)
    return MetabolicV71(graph, mapping, 2, spec, backend="index", context_width=5)


def test_factorized_edge_gate_exact_forward_and_backward():
    torch.manual_seed(4)
    module = FactorizedRoles(6, 4, 2)
    source = torch.randn(2, 3, 6, requires_grad=True)
    dest = torch.randn(2, 2, 6, requires_grad=True)
    keys = torch.randn(3, 2)
    query = torch.randn(2, 2)
    evidence = torch.rand(2, 2, 1)
    routes = [SparseRoute(sparse.csr_matrix([[1., 0, r+1], [0, 2, 1]]), "index") for r in range(4)]
    s, d = module.factors_on(source, dest, keys, query, evidence, True)
    cross = []
    for i, route in enumerate(routes):
        gate = .25+.75*(s[:, route.column, i]*d[:, route.row, i]).mean(-1)
        msg = module.value(source)[:, route.column] * module.role_value[i]
        cross.append(dest.new_zeros(2, 2, 4).index_add(
            1, route.row, msg*gate[..., None]*route.weight[None, :, None],
        ))
    expected = module.mix(torch.cat((sum(cross), -cross[0]+cross[1]-cross[2]+cross[3]), -1))
    actual = module(source, dest, keys, query, evidence, routes, True)
    torch.testing.assert_close(actual, expected)
    for a, b in zip(torch.autograd.grad(actual.square().sum(), (source, dest)),
                    torch.autograd.grad(expected.square().sum(), (source, dest)), strict=True):
        torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-5)


def test_zero_state_and_actual_knockout_intervals():
    m = model()
    x = torch.zeros(2, 4)
    seen = torch.tensor([[True, False, True, False], [True, True, True, True]])
    h = torch.zeros(2, 4, 5)
    with torch.no_grad():
        m.backbone.r_identity.normal_(5, 3)
        m.backbone.chem_identity.weight.normal_(5, 3)
        m.heads.source.weight.normal_(5, 3)
    state = m.backbone(x, seen, h)
    for tensor in (state.gene, state.reaction, state.species, state.module, state.concept,
                   state.cofactor, state.cofactor_lanes):
        assert tensor.count_nonzero() == 0
    direct, graph = m.predict(state, "abundance", domain=torch.tensor([0, 1]))
    torch.testing.assert_close(direct[0], direct[1], atol=0., rtol=0.)
    torch.testing.assert_close(graph[0], graph[1], atol=0., rtol=0.)
    k = torch.tensor([[False, False, True, False], [False, True, True, True]])
    state = m.backbone(x, seen, h, knockout=k)
    torch.testing.assert_close(state.availability[:, 0], torch.tensor([[0., .5], [0., 0.]]))
    torch.testing.assert_close(state.availability[:, 1], torch.tensor([[0., 1.], [0., 0.]]))


def test_bus_only_reaction_direction_and_bounded_local_feedback():
    graph, _ = fixture()
    assert graph.inventory["bus_only_reactions"] == 2
    # r1 reverses consumption/production while r0 is irreversible.
    f_in, f_out, r_in, r_out = graph.bus_roles
    np.testing.assert_allclose(f_in[:, 1].toarray(), r_out[:, 1].toarray())
    np.testing.assert_allclose(f_out[:, 1].toarray(), r_in[:, 1].toarray())
    assert r_in[:, 0].nnz == 0
    assert sum(role[:, 2].nnz for role in graph.core_roles) == 0
    m = model()
    x, h = torch.randn(3, 4), torch.randn(3, 4, 5)
    seen = torch.ones_like(x, dtype=torch.bool)
    state = m.backbone(x, seen, h)
    off = m.backbone(x, seen, h, enable_bus=False)
    assert state.reaction[:, 2].count_nonzero() > 0
    assert off.reaction[:, 2].count_nonzero() == 0
    assert state.species[:, graph.bus_species].count_nonzero() > 0
    assert not torch.equal(state.cofactor_lanes[:, :, 0], state.cofactor_lanes[:, :, 1])
    state.reaction.retain_grad()
    _, ab = m.predict(state, "abundance")
    _, dep = m.predict(state, "dependency", targets=torch.arange(4))
    (ab.square().sum()+dep.square().sum()).backward()
    for layer in (m.backbone.bus.feedback, m.backbone.scales.exchange, m.backbone.scales.return_r,
                  m.backbone.scales.return_m, m.backbone.blocks[0].to_reaction.keys):
        assert any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.count_nonzero()
                   for p in layer.parameters()), layer
    disabled = m.backbone(x, seen, h, enable_hierarchy=False)
    assert disabled.module.count_nonzero() == 0
    assert not torch.equal(disabled.species, state.species)


def test_exact_ko_and_direct_anchor_independence():
    torch.manual_seed(5)
    m = model()
    x = torch.randn(2, 4)
    seen, h = torch.ones_like(x, dtype=torch.bool), torch.randn(2, 4, 5)
    original = m.backbone(x, seen, h)
    without_bus = m.backbone(x, seen, h, enable_bus=False)
    direct, graph = m.predict(original, "dependency", targets=torch.arange(4))
    anchor, other_graph = m.predict(without_bus, "dependency", targets=torch.arange(4))
    torch.testing.assert_close(direct, anchor)
    assert not torch.equal(graph, other_graph)
    sample_ko = torch.zeros_like(seen)
    sample_ko[:, 1] = True
    new = m.backbone(x, seen, h, knockout=sample_ko)
    expected = m.backbone.reaction_gene(original.reaction-new.reaction)[:, 1]
    actual = m.virtual_ko_difference(x, seen, h, torch.tensor([1, 3]), original)
    torch.testing.assert_close(actual[:, 0], expected, rtol=0., atol=0.)
    assert expected.count_nonzero() > 0


def test_rewire_preserves_typed_degrees_and_independent_physics():
    a, _ = fixture()
    b, _ = fixture(9)
    assert a.physical.physical_sha256 == b.physical.physical_sha256
    assert np.array_equal(a.bus_attention, b.bus_attention)
    for ra, rb, ba, bb in zip(a.core_roles, b.core_roles, a.bus_roles, b.bus_roles, strict=True):
        for axis in (0, 1):
            np.testing.assert_array_equal(ra.getnnz(axis=axis), rb.getnnz(axis=axis))
        assert (ba != bb).nnz == 0
    assert sum(p.numel() for p in model().parameters()) == sum(p.numel() for p in model(9).parameters())


def test_rank_metric_keeps_constant_baseline_on_identical_target_panel():
    labels = np.array([[1., 2.], [2., 1.], [3., np.nan]])
    perfect = correlation(labels, labels, minimum=2)
    constant = correlation(labels, np.ones_like(labels), minimum=2)
    assert perfect == {"rho": 1., "targets": 2, "observations": 5}
    assert constant == {"rho": 0., "targets": 2, "observations": 5}


def test_headless_checkpoint_exports_and_reloads_identically(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from metacompass.v71_checkpoint import FrozenV71
    from metacompass.v71_train import export_backbone

    graph, mapping = fixture()
    spec = Configuration(12, 5, 3, 16, 2, True, True)
    m = MetabolicV71(graph, mapping, 2, spec, backend="index")
    data = SimpleNamespace(receipt={"physical_sha256": graph.physical.physical_sha256,
                                    "genes": graph.physical.genes, "bulk_axis": (),
                                    "bulk_revision": "", "bulk_weight_sha256": ""},
                           hidden=None, norm={"raw_location": np.zeros(4, np.float32),
                                              "raw_scale": np.ones(4, np.float32),
                                              "hidden_location": np.zeros((4, 256), np.float32)})
    export_backbone(m, data, tmp_path)
    monkeypatch.setattr("metacompass.v71_checkpoint.load_graph", lambda *_: graph)
    reloaded = FrozenV71(tmp_path / "representation.pt", tmp_path, backend="index")
    x = torch.ones(2, 4)
    observed = m.backbone(x, torch.ones_like(x, dtype=torch.bool))
    assert "gene.protein.weight" not in reloaded.backbone.state_dict()
    torch.testing.assert_close(reloaded(x).reaction, observed.reaction)
