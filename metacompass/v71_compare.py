"""Aggregate paired development contrasts and readout diagnostics for fixed v7.1 fits."""
import argparse
import math
from pathlib import Path

import numpy as np
import torch

from metacompass.v71_data import json_write
from metacompass.v71_network import load_graph
from metacompass.v71_train import Dataset, autocast, correlation, model_for, output


@torch.inference_mode()
def predictions(data, cfg, name, device):
    graph = load_graph(cfg.gem, cfg.seed+21 if name == "rewired" else None)
    model = model_for(data, graph, name, "sparse").to(device)
    checkpoint = torch.load(cfg.runs / name / "B/best.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    result, branch = {}, {}
    for panel in data.panels.values():
        if panel.task not in {"abundance", "dependency"}:
            continue
        idx = data.task_indices.get(panel.task)
        targets = None if idx is None else torch.as_tensor(idx, device=device)
        values = []
        for rows in np.array_split(panel.query, math.ceil(len(panel.query)/cfg.batch)):
            domain = torch.full((len(rows),), panel.domain, device=device, dtype=torch.long)
            with autocast(device):
                direct, local = output(model, data.inputs(panel.row[rows], device), panel.task, targets, domain)
            values.append(np.stack((direct.float().cpu().numpy(), local.float().cpu().numpy())))
        direct, local = np.concatenate(values, axis=1)
        y = panel.targets[panel.query] if idx is None else panel.targets[np.ix_(panel.query, idx)]
        selected = np.isfinite(y).sum(0) >= 8
        if panel.task == "abundance":
            mapped = selected & (data.status == "mapped")
        else:
            mapped = selected
        used, over = y[:, mapped], direct[:, mapped]+local[:, mapped]
        graph_scale = local[:, mapped].std(axis=0)
        direct_scale = direct[:, mapped].std(axis=0)
        mask = direct_scale > 1e-6
        branch[panel.name] = {
            "graph_to_direct_sd_ratio_median": float(np.median(graph_scale[mask]/direct_scale[mask])) if mask.any() else None,
            "mapped_or_gene_targets": int(mapped.sum()),
            "combined": correlation(used, over),
            "direct": correlation(used, direct[:, mapped]),
            "graph": correlation(used, local[:, mapped]) if model.spec.blocks else None,
        }
        result[panel.name] = (y[:, selected], (direct+local)[:, selected], data.donors[panel.row[panel.query]], panel.task)
    return result, branch


def compare(pack, other, reps, seed):
    keys = tuple(pack)
    all_donors, codes = np.unique(np.concatenate([pack[key][2] for key in keys]), return_inverse=True)
    by_source = np.split(codes, np.cumsum([len(pack[key][2]) for key in keys])[:-1])
    if any(not np.array_equal(pack[key][2], other[key][2]) for key in keys):
        raise ValueError("Validation donor axes differ between arms")

    def deltas(weights=None):
        result = {}
        for key, code in zip(keys, by_source, strict=True):
            y, pred, _, _ = pack[key]
            ref = other[key][1]
            chosen = np.arange(len(y))
            if weights is not None:
                chosen = np.repeat(chosen, weights[code])
            a = correlation(y[chosen], pred[chosen], minimum=8 if weights is None else 4)["rho"]
            b = correlation(y[chosen], ref[chosen], minimum=8 if weights is None else 4)["rho"]
            result[key] = float(a-b) if a is not None and b is not None else np.nan
        for task in ("abundance", "dependency"):
            source = [result[key] for key in keys if pack[key][3] == task]
            result[task] = float(np.mean(source))
        result["joint"] = (result["abundance"]+result["dependency"])/2
        return result

    observed = deltas()
    rng = np.random.default_rng(seed)
    # One deterministic Poisson multiplicity per canonical donor, shared across endpoints.
    trials = [deltas(rng.poisson(1., len(all_donors))) for _ in range(reps)]
    output = {}
    for key, value in observed.items():
        array = np.array([row[key] for row in trials])
        finite = array[np.isfinite(array)]
        interval = np.quantile(finite, [.025, .975]).tolist() if len(finite) >= 20 else None
        output[key] = {"core_minus_control": value, "bootstrap_95": interval, "valid_replicates": len(finite)}
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("prepared", "cache", "gem", "runs", "out"):
        p.add_argument("--"+arg, required=True, type=Path)
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--replicates", type=int, default=250)
    p.add_argument("--seed", type=int, default=3019)
    cfg = p.parse_args()
    torch.set_num_threads(6)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    data = Dataset(cfg.prepared, cfg.cache)
    normalizer = torch.load(cfg.runs / "core/normalizer.pt", weights_only=True)
    if normalizer["contract"] != {"input": data.digest, "cache": data.cache_contract}:
        raise ValueError("Fitting-only normalization belongs to different data")
    data.norm = {k: v.numpy() for k, v in normalizer["values"].items()}
    core, branch = predictions(data, cfg, "core", device)
    results = {"readout_diagnostics": {"core": branch}, "contrasts": {},
               "resampling": "canonical donor Poisson multipliers shared across endpoints",
               "replicates": cfg.replicates}
    for name in ("rewired", "non_graph"):
        other, branch = predictions(data, cfg, name, device)
        results["readout_diagnostics"][name] = branch
        results["contrasts"][name] = compare(core, other, cfg.replicates, cfg.seed)
        print(name, results["contrasts"][name]["joint"], flush=True)
    json_write(cfg.out, results)


if __name__ == "__main__":
    main()
