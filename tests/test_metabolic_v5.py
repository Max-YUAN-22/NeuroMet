import torch

from metacompass.v5_experiment import _forecasts_for_study, _loss, _target_names
from models.metabolic_v5 import MetabolicV5


def _toy_graph():
    return {
        "kind": "real",
        "axis": {"genes": ["G1", "G2"], "ensembl": {"G1": "E1", "G2": "E2"}},
        "reactions": ["R1"],
        "species": ["A_c", "B_c"],
        "compartment_count": 1,
        "gpr_levels": [{"children": [[0, 1]], "all_required": [False]}],
        "gpr_terminal": [3],
        "species_compartment": [0, 0],
        "reaction_class": [[False, False, True]],
        "edges": [[0, 0, 0, 1.0], [0, 1, 1, 1.0]],
        "gene_links": [[0, 0], [1, 0]],
        "generic_input": [0],
    }


def test_full_biochemical_path_trains_gene_reaction_and_metabolite_states():
    model = MetabolicV5(_toy_graph(), targets=1, target_species=[(0, 1)], width=8, rank=4, blocks=1)
    expression = torch.tensor([[0.8, 0.2], [0.2, 0.8]])
    observed = torch.ones_like(expression, dtype=torch.bool)
    graph_input = torch.logit(expression)

    prediction = model(expression, observed, graph_input)
    prediction.square().mean().backward()

    assert prediction.shape == (2, 1)
    for parameter in (
        model.graph.gene_state,
        model.graph.reaction_state,
        model.graph.metabolite_state,
        model.graph.enzyme_projection.weight,
    ):
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().sum() > 0


def test_pairwise_objective_prefers_correct_metabolite_rank_order():
    target = torch.tensor([[0.1], [0.5], [0.9]])
    baseline = torch.full_like(target, 0.5)
    mask = torch.ones_like(target, dtype=torch.bool)
    correct = _loss(torch.tensor([[-0.3], [0.0], [0.3]]), baseline, target, mask)
    reversed_order = _loss(torch.tensor([[0.3], [0.0], [-0.3]]), baseline, target, mask)

    assert correct < reversed_order


def test_flattened_forecast_archive_keys_are_partitioned_by_study():
    forecasts = {
        "rna_ridge__COAD": [1, 2],
        "real_3019__COAD": [3, 4],
        "rna_ridge__HCC": [5, 6],
    }

    assert _forecasts_for_study(forecasts, "COAD") == {
        "rna_ridge": [1, 2],
        "real_3019": [3, 4],
    }


def test_target_identity_records_have_stable_display_names():
    records = {
        ("CAMP1", "M1"): {"identity_key": "camp:1", "canonical_name": "Lactate"},
        ("CAMP2", "M2"): {"identity_key": "camp:1", "canonical_name": "Lactic acid"},
    }

    assert _target_names(records) == {"camp:1": "Lactate"}
