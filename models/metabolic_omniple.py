"""Progressive layered extraction over common RNA program tokens."""

import torch
from torch import nn

from models.metabolic_v8 import Block


GROUPS = ("met", "protein", "rppa", "drug_dependency", "perturb")
DEFAULT_ACTIVE_GROUPS = GROUPS[:-1]
FAMILY_GROUP = {
    "metabolite": "met",
    "abundance": "met",
    "lipid": "met",
    "protein": "protein",
    "phosphosite": "protein",
    "rppa": "rppa",
    "drug": "drug_dependency",
    "dependency": "drug_dependency",
    "perturb": "perturb",
}


def group_for_family(family):
    try:
        return FAMILY_GROUP[family]
    except KeyError as error:
        raise ValueError(f"Unknown OmniPLE family: {family!r}") from error


def _active_groups(requested):
    groups = tuple(requested)
    if len(set(groups)) != len(groups) or set(groups) - set(GROUPS):
        raise ValueError(f"Active OmniPLE groups must be distinct members of {GROUPS}")
    return tuple(group for group in GROUPS if group in groups)


def _mix(experts, weights):
    return sum(expert * weight[:, None, None]
               for expert, weight in zip(experts, weights.unbind(-1), strict=True))


class ExtractionLayer(nn.Module):
    def __init__(self, width, heads, shared_ratio, private_ratio, dropout, final):
        super().__init__()
        self.shared = Block(width, heads, shared_ratio, dropout)
        self.private = nn.ModuleDict({group: Block(width, heads, private_ratio, dropout) for group in GROUPS})
        self.task_gates = nn.ModuleDict({group: nn.Linear(width, 2) for group in GROUPS})
        # Separate score parameters keep an inactive gate out of both autograd
        # and the optimizer update, including decoupled weight decay.
        self.shared_gate = None if final else nn.ModuleDict({
            name: nn.Linear(width, 1) for name in ("shared", *GROUPS)
        })

    def task_weights(self, group, state, mode):
        if mode == "uniform":
            return state.new_full((len(state), 2), .5)
        return self.task_gates[group](state.mean(1)).softmax(-1)

    def shared_weights(self, candidates, state, mode):
        if mode == "uniform":
            return state.new_full((len(state), len(candidates)), 1 / len(candidates))
        pooled = state.mean(1)
        scores = torch.cat([self.shared_gate[name](pooled) for name in candidates], dim=-1)
        return scores.softmax(-1)


class OmniPLE(nn.Module):
    """Two-stage task extraction with a shared-only RNA reconstruction path.

    Configuring an inactive group preserves the state-dict layout. Its experts
    and gates are never called and its logits are outside the active softmax.
    Group `None` runs the same shared experts used by supervised batches.
    """

    def __init__(self, width=96, heads=4, layers=2, ffn_ratio=2, dropout=.1, *,
                 active_groups=DEFAULT_ACTIVE_GROUPS, detach_met=True, gate_mode="learned",
                 shared_ffn_ratio=None, private_ffn_ratio=None):
        super().__init__()
        shared_ratio = ffn_ratio if shared_ffn_ratio is None else shared_ffn_ratio
        private_ratio = ffn_ratio if private_ffn_ratio is None else private_ffn_ratio
        if min(width, heads, layers, shared_ratio, private_ratio) < 1 or width % heads or not 0 <= dropout < 1:
            raise ValueError("Invalid OmniPLE attention or expert dimensions")
        if gate_mode not in {"learned", "uniform"}:
            raise ValueError("OmniPLE gate mode must be learned or uniform")
        self.width = width
        self.detach_met = detach_met
        self.gate_mode = gate_mode
        self.set_active_groups(active_groups)
        self.group_bias = nn.ParameterDict({group: nn.Parameter(torch.randn(width) * .02) for group in GROUPS})
        self.layers = nn.ModuleList([
            ExtractionLayer(width, heads, shared_ratio, private_ratio, dropout, final=index == layers - 1)
            for index in range(layers)
        ])

    def set_active_groups(self, groups):
        self.active_groups = _active_groups(groups)

    def forward(self, tokens, group=None, *, active_groups=None, return_gates=False):
        if tokens.ndim != 3 or tokens.shape[1] == 0 or tokens.shape[2] != self.width:
            raise ValueError("OmniPLE expects [batch, program/register tokens, width]")
        if group is None:
            for layer in self.layers:
                tokens = layer.shared(tokens)
            return (tokens, ()) if return_gates else tokens

        active = self.active_groups if active_groups is None else _active_groups(active_groups)
        if group not in active:
            raise ValueError(f"Inactive OmniPLE task group: {group!r}")

        shared = tokens
        private_inputs = (group,) if len(self.layers) == 1 else active
        tasks = {name: tokens + self.group_bias[name] for name in private_inputs}
        diagnostics = []
        for index, layer in enumerate(self.layers):
            final = index == len(self.layers) - 1
            shared_expert = layer.shared(shared)
            private = {name: layer.private[name](state) for name, state in tasks.items()}

            # At the final layer only the selected group stream is required.
            # At the penultimate layer other private experts still feed shared.
            task_outputs = (group,) if index >= len(self.layers) - 2 else active
            task_weights = {name: layer.task_weights(name, tasks[name], self.gate_mode) for name in task_outputs}
            tasks = {name: _mix((shared_expert, private[name]), weights) for name, weights in task_weights.items()}

            shared_gates = {}
            if not final:
                sources = ("shared", *active)
                shared_weights = layer.shared_weights(sources, shared, self.gate_mode)
                if self.detach_met and "met" in private:
                    private["met"] = private["met"].detach()
                shared = _mix((shared_expert, *(private[name] for name in active)), shared_weights)
                if return_gates:
                    shared_gates = dict(zip(sources, shared_weights.detach().unbind(-1), strict=True))
            if return_gates:
                diagnostics.append({"shared": shared_gates,
                                    "tasks": {name: weights.detach() for name, weights in task_weights.items()}})

        result = tasks[group]
        return (result, tuple(diagnostics)) if return_gates else result
