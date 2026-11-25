import numpy as np
import pytest
import torch
from scipy import sparse

from metacompass.v7_bulk import bins, to_tpm
from metacompass.v7_network import assay_routes, compile_network, structural_control
from models.metabolic_v7 import Capacity, MetabolicPrototype


def fixture():
    genes = ("a", "b", "c", "d")
    r = {
        "r1": {"lower_bound": 0, "upper_bound": 10,
               "gpr": {"or": [{"and": [{"gene": "a"}, {"gene": "b"}]}, {"gene": "c"}]}},
        "r2": {"lower_bound": 0, "upper_bound": 10, "gpr": {"gene": "d"}},
        "r3": {"lower_bound": 0, "upper_bound": 10, "gpr": None},
    }
    species = {k: {"name": k, "compartment": "c"} for k in ("x", "y", "z", "w", "q", "p")}
    registry = {"genes": dict.fromkeys(genes), "metabolites": species, "reactions": r,
                "compartments": {"c": "cytosol"}}
    s = sparse.csr_matrix([[-1,0,0], [1,0,0], [0,-1,0], [0,1,0], [0,0,-1], [0,0,1]])
    net = compile_network(registry, {"species": list(species), "reactions": list(r), "matrix_nnz": s.nnz},
                          s, {"Glycolysis": {"r1", "r3"}, "Purine metabolism": {"r2"}})
    mapping = assay_routes(net, ["matched", "unknown"], {"matched": ["x", "y"]})
    return net, mapping


def model(net, mapping, backend="sparse"):
    return MetabolicPrototype(net, mapping, n_domains=2, bulk_width=5,
                              spec=Capacity(12, 8, 4, 16), backend=backend)


def test_truth_intervals_and_knockout():
    net, mapping = fixture()
    backbone = model(net, mapping).backbone
    x = torch.ones(2, 4)
    seen = torch.tensor([[True, False, True, True], [True, True, False, True]])
    ko = torch.tensor([[False, False, True, False], [False, True, True, False]])
    result = backbone(x, seen, knockout=ko)
    torch.testing.assert_close(result.availability[0, 0], torch.tensor([0., x[0, 0].sigmoid()]))
    torch.testing.assert_close(result.availability[1, 0], torch.zeros(2))
    torch.testing.assert_close(result.availability[:, 2], torch.tensor([[0., 1.], [0., 1.]]))
    with pytest.raises(ValueError, match="Boolean"):
        backbone(x, seen, knockout=ko.float())


def test_sparse_dense_and_index_are_equivalent():
    net, mapping = fixture()
    base = model(net, mapping, "dense")
    x = torch.rand(3, 4)
    b = torch.rand(3, 4, 5)
    seen = torch.ones_like(x, dtype=torch.bool)

    def pass_once(m):
        v = x.clone().requires_grad_()
        state = m.encode(v, seen, b)
        pred = m.abundance(state) + m.gene_task(state, torch.tensor([0, 3]), "dependency")
        grad, = torch.autograd.grad(pred.square().sum(), (v,))
        return pred, grad

    before = pass_once(base)
    for backend in ("sparse", "index"):
        alternate = model(net, mapping, backend)
        alternate.load_state_dict(base.state_dict(), strict=True)
        for got, expected in zip(pass_once(alternate), before, strict=True):
            torch.testing.assert_close(got, expected, atol=2e-6, rtol=2e-5)


def test_zero_sample_dynamics_and_no_unmapped_to_mapped_route():
    net, mapping = fixture()
    m = model(net, mapping)
    x = torch.zeros(2, 4)
    seen = torch.tensor([[True, False, True, True], [True, True, False, False]])
    with torch.no_grad():
        m.backbone.species_identity.fill_(7.)
        m.backbone.reaction_identity.fill_(-13.)
        m.source_gain.weight.normal_(4, 1.)
    state = m.encode(x, seen, torch.zeros(2, 4, 5))
    for value in (state.reaction, state.species, state.module, state.concept):
        assert torch.count_nonzero(value) == 0
    state = m.encode(torch.randn(2, 4), seen, torch.randn(2, 4, 5))
    mapped = m.abundance(state)[:, 0].clone()
    with torch.no_grad():
        m.unmapped.weight.normal_(5, 10)
    torch.testing.assert_close(m.abundance(state)[:, 0], mapped, rtol=0, atol=0)
    np.testing.assert_array_equal(m.mapped.numpy(), [True, False])


def test_trainable_hierarchy_reaches_local_supervision():
    torch.manual_seed(44)
    net, mapping = fixture()
    m = model(net, mapping)
    x = torch.rand(3, 4)
    mask = torch.ones_like(x, dtype=torch.bool)
    contextual = torch.rand(3, 4, 5)
    state = m.encode(x, mask, contextual)
    y = m.abundance(state)[:, 0]
    y.square().mean().backward()
    for sub in (m.backbone.hierarchy.module_score, m.backbone.hierarchy.concept_attention,
                m.backbone.hierarchy.to_reaction, m.backbone.hierarchy.to_species,
                m.backbone.gpr.and_projection, m.backbone.context_projection):
        assert any(p.grad is not None and torch.isfinite(p.grad).all() and torch.count_nonzero(p.grad)
                   for p in sub.parameters())
    without = m.abundance(m.encode(x, mask, contextual, hierarchy=False))
    assert not torch.equal(y, without[:, 0])
    assert m.unmapped.weight.grad is not None and torch.count_nonzero(m.unmapped.weight.grad) == 0


def test_structural_control_preserves_physical_matrix_and_typed_degrees():
    net, mapping = fixture()
    control = structural_control(net, seed=1)
    assert control.physical_sha256 == net.physical_sha256
    assert control.stoichiometry is net.stoichiometry
    np.testing.assert_array_equal(control.bounds, net.bounds)
    for original, permuted in zip(net.neural_roles, control.neural_roles, strict=True):
        np.testing.assert_array_equal(original.getnnz(axis=1), permuted.getnnz(axis=1))
        np.testing.assert_array_equal(original.getnnz(axis=0), permuted.getnnz(axis=0))
    assert control.neural_permuted_ports > 0
    assert sum(p.numel() for p in model(net, mapping).parameters()) == sum(
        p.numel() for p in model(control, mapping).parameters()
    )


def test_bulk_units_and_missing_are_explicit():
    values = np.array([[0, 1, np.nan]], dtype=np.float32)
    np.testing.assert_allclose(to_tpm(values, "log2_TPM_plus_1"), values, equal_nan=True)
    with pytest.raises(ValueError, match="Cannot use"):
        to_tpm(values, "author_processed_VST")
    token, seen = bins(values, {"n_expressions_bins": 64, "normalization_factor": 5.5,
                               "min_omic_value": 0., "max_omic_value": 1.})
    assert token[0, 0] == 0 and token[0, 2] == 65
    np.testing.assert_array_equal(seen, [[True, True, False]])


def test_representation_checkpoint_binds_neural_graph_and_preserves_sample_independence(tmp_path):
    from dataclasses import asdict

    from metacompass.v7_bulk import BULK_REVISION, BULK_WEIGHTS
    from metacompass.v7_checkpoint import FrozenRepresentation
    from metacompass.v7_network import representation_graph_sha256

    net, mapping = fixture()
    m = model(net, mapping)
    spec = m.backbone.spec
    # The checkpoint schema uses a released 256-wide contextual input.
    trained = MetabolicPrototype(net, mapping, bulk_width=256, spec=spec).backbone.eval()
    path = tmp_path / "representation.pt"
    torch.save({
        "version": 2, "capacity": asdict(spec), "graph_sha256": representation_graph_sha256(net),
        "physical_sha256": net.physical_sha256, "upstream_revision": BULK_REVISION, "upstream_sha256": BULK_WEIGHTS,
        "rna_genes": net.genes, "reactions": net.reactions, "species": net.species, "modules": net.modules,
        "concepts": net.concepts, "backbone": trained.state_dict(),
        "rna_location": torch.zeros(4), "rna_scale": torch.ones(4), "context_fit_mean": torch.zeros(4, 256),
    }, path)
    restored = FrozenRepresentation(net, path)
    assert not any(p.requires_grad for p in restored.parameters())
    input_ = torch.tensor([[1., 2., float("nan"), 0.], [0., 1., 4., 2.]])
    encoded_single = restored(input_[:1])
    encoded_batch = restored(input_)
    for name in ("reaction", "species", "module", "concept"):
        torch.testing.assert_close(getattr(encoded_single, name), getattr(encoded_batch, name)[:1])
    with pytest.raises(ValueError, match="graph and upstream"):
        FrozenRepresentation(structural_control(net, 1), path)
    with pytest.raises(ValueError, match="observed-gene mask"):
        restored(input_, torch.ones(2, 4, 256))
