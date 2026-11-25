"""Measure full-axis device costs for v7.1 on A100/H800 or local Apple MPS."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch

from metacompass.v71_data import json_write
from metacompass.v71_network import load_graph
from metacompass.v71_train import Dataset, autocast, counts, model_for


def synchronize(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


def measure(function, device, repeat):
    function()
    synchronize(device)
    samples = []
    for _ in range(repeat):
        start = time.monotonic()
        function()
        synchronize(device)
        samples.append(time.monotonic()-start)
    return {"median_seconds": float(np.median(samples)), "seconds": samples}


def profile(data, graph, device, configs, batches, backend, repeat):
    output = {}
    for name in configs:
        model = model_for(data, graph, name, backend).to(device)
        measurements = {}
        for size in batches:
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            target = torch.arange(32, device=device)
            domain = torch.zeros(size, device=device, dtype=torch.long)
            positions = np.flatnonzero(~data.held)[:size]
            loading = measure(lambda: data.inputs(positions, device), device, repeat)
            x, seen, context = data.inputs(positions, device)
            # A synthetic context measures accelerator cost when the bulk cache is unavailable.
            if context is None:
                context = torch.randn(size, x.shape[1], 256, device=device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=.0001)

            def forward_and_backward():
                optimizer.zero_grad(set_to_none=True)
                with autocast(device):
                    encoded = model.backbone(x, seen, context)
                    a, b = model.predict(encoded, "abundance", domain=domain)
                    c, d = model.predict(encoded, "dependency", targets=target)
                    value = (a+b).float().square().mean() + (c+d).float().square().mean()
                value.backward()
                optimizer.step()

            timed = measure(forward_and_backward, device, repeat)
            one = {"data_fetch": loading, "step": timed, "samples_per_second": size/timed["median_seconds"]}
            if name != "non_graph":
                with torch.inference_mode(), autocast(device):
                    state = model.backbone(x, seen, context)
                    block = model.backbone.blocks[0]
                    evidence = state.availability.mean(-1, keepdim=True)
                    one["one_sparse_role"] = measure(
                        lambda: model.backbone.into_r[0](block.to_reaction.value(state.species)), device, repeat,
                    )
                    one["backbone_inference"] = measure(lambda: model.backbone(x, seen, context), device, repeat)
                    for k in (1, 2):
                        one[f"exact_ko_{k}"] = measure(lambda: model.virtual_ko_difference(
                            x, seen, context, target[:k], state), device, repeat)
            if device.type == "cuda":
                one["peak_allocated_MiB"] = torch.cuda.max_memory_allocated(device)/2**20
                one["peak_reserved_MiB"] = torch.cuda.max_memory_reserved(device)/2**20
            elif device.type == "mps":
                one["MPS_driver_allocated_MiB"] = torch.mps.driver_allocated_memory()/2**20
                one["MPS_recommended_MiB"] = torch.mps.recommended_max_memory()/2**20
            measurements[str(size)] = one
            print(name, size, one["samples_per_second"], flush=True)
        output[name] = {"parameters": counts(model), "batches": measurements}
    return {"device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "torch": torch.__version__, "backend": backend, "synthetic_context": data.hidden is None,
            "measurements": output, "graph": graph.inventory}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepared", required=True, type=Path)
    p.add_argument("--gem", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--backend", default="sparse", choices=("sparse", "index"))
    p.add_argument("--cache", type=Path)
    p.add_argument("--configs", nargs="+", default=("lite", "core", "strong"),
                   choices=("lite", "core", "strong", "non_graph"))
    p.add_argument("--batches", nargs="+", type=int, default=(2, 8))
    p.add_argument("--repeat", type=int, default=3)
    cfg = p.parse_args()
    torch.set_num_threads(4)
    data = Dataset(cfg.prepared, cfg.cache, raw_only=cfg.cache is None)
    data.norm = data.fit_normalizer()
    cfg.out.parent.mkdir(parents=True, exist_ok=True)
    json_write(cfg.out, profile(data, load_graph(cfg.gem), torch.device(cfg.device), cfg.configs,
                                cfg.batches, cfg.backend, cfg.repeat))


if __name__ == "__main__":
    main()
