import pytest
import torch
from torch import nn

from models.metabolic_omniple import DEFAULT_ACTIVE_GROUPS, GROUPS, OmniPLE, group_for_family


def trunk(**kwargs):
    torch.manual_seed(3019)
    return OmniPLE(width=12, heads=3, dropout=0., **kwargs)


def has_gradient(module):
    return any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in module.parameters())


def no_gradient(module):
    return all(p.grad is None for p in module.parameters())


def record_calls(model):
    calls = []

    def attach(layer_index, route, modules):
        for name, module in modules:
            def record(_module, _args, _output, index=layer_index, branch=route, key=name):
                calls.append((index, branch, key))

            module.register_forward_hook(record)

    for index, layer in enumerate(model.layers):
        attach(index, "expert", [("shared", layer.shared), *layer.private.items()])
        attach(index, "task_gate", layer.task_gates.items())
        if layer.shared_gate is not None:
            attach(index, "shared_gate", layer.shared_gate.items())
    return calls


def test_detached_met_expert_remains_in_shared_forward_and_receives_its_own_supervision():
    blocked = trunk(detach_met=True)
    open_edge = trunk(detach_met=False)
    open_edge.load_state_dict(blocked.state_dict())
    tokens = torch.randn(3, 7, 12)

    a = blocked(tokens, group="protein")
    b = open_edge(tokens, group="protein")
    torch.testing.assert_close(a, b, atol=0., rtol=0.)
    a.square().mean().backward()
    b.square().mean().backward()
    assert no_gradient(blocked.layers[0].private["met"])
    assert blocked.group_bias["met"].grad is None
    assert has_gradient(open_edge.layers[0].private["met"])
    assert has_gradient(blocked.layers[0].private["protein"])
    assert has_gradient(blocked.layers[0].shared_gate["met"])
    assert no_gradient(blocked.layers[-1].private["met"])

    blocked.zero_grad(set_to_none=True)
    blocked(tokens, group="met").square().mean().backward()
    assert all(has_gradient(layer.private["met"]) for layer in blocked.layers)
    assert all(has_gradient(layer.task_gates["met"]) for layer in blocked.layers)
    assert no_gradient(blocked.layers[-1].private["protein"])


def test_inactive_group_is_outside_shared_softmax_and_adamw_updates():
    model = trunk(active_groups=("met", "protein"))
    policy_change = trunk(active_groups=GROUPS)
    assert tuple(model.state_dict()) == tuple(policy_change.state_dict())
    calls = record_calls(model)
    tokens = torch.randn(3, 7, 12)
    before = {key: value.detach().clone() for key, value in model.named_parameters() if "perturb" in key}
    opt = torch.optim.AdamW(model.parameters(), lr=.03, weight_decay=.5)

    hidden, diagnostics = model(tokens, group="met", return_gates=True)
    hidden.square().mean().backward()
    opt.step()
    assert set(diagnostics[0]["shared"]) == {"shared", "met", "protein"}
    probabilities = torch.stack(tuple(diagnostics[0]["shared"].values()), dim=-1)
    torch.testing.assert_close(probabilities.sum(-1), torch.ones(3))
    assert probabilities.grad is None
    assert not any(name == "perturb" for _, _, name in calls)
    for key, param in model.named_parameters():
        if key in before:
            assert param.grad is None
            torch.testing.assert_close(before[key], param, atol=0., rtol=0.)

    with pytest.raises(ValueError, match="Inactive"):
        model(tokens, group="perturb")
    single = model(tokens, group="met", active_groups=("met",), return_gates=True)
    assert set(single[1][0]["shared"]) == {"shared", "met"}
    model.set_active_groups(("met", "perturb"))
    assert model(tokens, group="perturb").shape == tokens.shape


@pytest.mark.parametrize("layers", [1, 2, 3])
def test_final_layer_calls_only_shared_and_requested_task_expert(layers):
    model = trunk(layers=layers)
    calls = record_calls(model)
    tokens = torch.randn(2, 4, 12)
    output, diagnostics = model(tokens, group="rppa", return_gates=True)
    assert output.shape == tokens.shape
    assert len(diagnostics) == layers
    assert model.layers[-1].shared_gate is None
    assert [(route, name) for index, route, name in calls if index == layers - 1] == [
        ("expert", "shared"), ("expert", "rppa"), ("task_gate", "rppa")
    ]
    for index, report in enumerate(diagnostics[:-1]):
        assert set(report["shared"]) == {"shared", *DEFAULT_ACTIVE_GROUPS}
        assert {name for at, route, name in calls if at == index and route == "expert"} == set(report["shared"])
    assert diagnostics[-1]["shared"] == {}
    assert tuple(diagnostics[-1]["tasks"]) == ("rppa",)


def test_masked_rna_pretrain_only_updates_shared_experts_and_reconstruction_path():
    model = trunk(active_groups=GROUPS)
    tokenizer = nn.Linear(1, 12)
    reconstruction = nn.Linear(12, 1)
    calls = record_calls(model)
    original = torch.randn(3, 7, 1)
    masked = torch.rand_like(original) < .5
    tokens = tokenizer(original.masked_fill(masked, 0.))
    state, diagnostics = model(tokens, group=None, return_gates=True)
    loss = (reconstruction(state)[masked] - original[masked]).square().mean()
    loss.backward()

    assert calls == [(0, "expert", "shared"), (1, "expert", "shared")]
    assert diagnostics == ()
    assert has_gradient(tokenizer) and has_gradient(reconstruction)
    assert all(has_gradient(layer.shared) for layer in model.layers)
    assert all(no_gradient(layer.private) and no_gradient(layer.task_gates) for layer in model.layers)
    assert no_gradient(model.group_bias) and no_gradient(model.layers[0].shared_gate)


def test_uniform_gate_and_family_routing():
    model = trunk(gate_mode="uniform", shared_ffn_ratio=3, private_ffn_ratio=1)
    tokens = torch.randn(2, 4, 12)
    result, diagnostics = model(tokens, group=group_for_family("dependency"), return_gates=True)
    assert result.shape == tokens.shape
    assert model.layers[0].shared.ff[1].out_features == 36
    assert model.layers[0].private["met"].ff[1].out_features == 12
    for weights in diagnostics[0]["shared"].values():
        torch.testing.assert_close(weights, torch.full((2,), .2))
    torch.testing.assert_close(diagnostics[-1]["tasks"]["drug_dependency"], torch.full((2, 2), .5))
    assert group_for_family("metabolite") == group_for_family("lipid") == "met"
    assert group_for_family("protein") == group_for_family("phosphosite") == "protein"
    assert group_for_family("drug") == "drug_dependency"
    with pytest.raises(ValueError, match="Unknown OmniPLE family"):
        group_for_family("not_a_family")
