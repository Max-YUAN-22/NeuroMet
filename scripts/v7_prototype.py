"""Audit development inputs, profile full Human-GEM, or run a bounded development pilot."""
import argparse
import json
from pathlib import Path
import platform
import resource
import statistics
import time

import numpy as np
import pandas as pd
import torch

from metacompass.v7_bulk import BulkRNABert, gene_axis
from metacompass.v7_data import audit_nci60, development_inputs, prepare_functional_archives
from metacompass.v7_network import assay_routes, load_network, structural_control
from metacompass.v7_pilot import run_pilot
from models.metabolic_v7 import EXPRESSIVE, REFERENCE, MetabolicPrototype


def validate_device(device):
    selected = torch.device(device)
    if selected.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if selected.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS requested but unavailable")
    return selected


def gradients(model):
    groups = {}
    for name, param in model.named_parameters():
        prefix = ".".join(name.split(".")[:2]) if name.startswith("backbone.") else name.split(".")[0]
        tally = groups.setdefault(prefix, {"parameters": 0, "gradient_l2": 0., "tensors_nonzero": 0})
        tally["parameters"] += param.numel()
        if param.grad is not None:
            norm = param.grad.detach().float().norm().item()
            tally["gradient_l2"] += norm**2
            tally["tensors_nonzero"] += int(norm > 0)
    for tally in groups.values():
        tally["gradient_l2"] = tally["gradient_l2"]**.5
    return groups


def profile(net, args, device, backend):
    spec = REFERENCE if args.capacity == "reference" else EXPRESSIVE
    torch.manual_seed(3019)
    # Keep the same readout cardinality when comparing the two graph capacities.
    map_keys = [f"mapped_{i}" for i in range(292)]
    keys = map_keys + [f"unmapped_{i}" for i in range(251)]
    with_gpr = net.gene_reaction.getnnz(axis=0) > 0
    connected = net.stoichiometry[:, with_gpr].getnnz(axis=1) > 0
    candidates = tuple(np.asarray(net.species)[connected])
    selected = np.linspace(0, len(candidates)-1, len(map_keys), dtype=int)
    mapping = {key: (candidates[i],) for key, i in zip(map_keys, selected, strict=True)}
    model = MetabolicPrototype(net, assay_routes(net, keys, mapping), n_domains=7,
                               spec=spec, backend=backend).to(device)
    n = args.batch_size
    x = torch.randn(n, len(net.genes), device=device)
    hidden = torch.randn(n, len(net.genes), 256, device=device)
    seen = torch.rand_like(x) > .1
    enzyme = torch.from_numpy(np.flatnonzero(net.gene_reaction.getnnz(axis=1) > 0)[:64]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elif device.type == "mps":
            torch.mps.synchronize()

    def step():
        opt.zero_grad(set_to_none=True)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        sync()
        start = time.perf_counter()
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.bf16):
            state = model.encode(x, seen, hidden)
            source = torch.zeros(n, dtype=torch.long, device=device)
            y = model.abundance(state, source)
            dependency = model.gene_task(state, enzyme, "dependency")
            protein = model.gene_task(state, enzyme, "protein")
            loss = y.square().mean() + dependency.square().mean() + protein.square().mean()
        sync()
        forward = time.perf_counter()-start
        start = time.perf_counter()
        loss.backward()
        sync()
        backward = time.perf_counter()-start
        start = time.perf_counter()
        opt.step()
        sync()
        return state, y, dependency, protein, (forward, backward, time.perf_counter()-start)

    for _ in range(args.warmup):
        step()
    timings = []
    for _ in range(args.steps):
        state, y, deps, prot, timing = step()
        timings.append(timing)
    memory = {"peak_process_RSS_MiB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss /
              (1024**2 if platform.system() == "Darwin" else 1024)}
    if device.type == "cuda":
        memory.update(peak_allocated_MiB=torch.cuda.max_memory_allocated(device)/1024**2,
                      peak_reserved_MiB=torch.cuda.max_memory_reserved(device)/1024**2)
    if device.type == "mps":
        memory["post_step_Metal_allocated_MiB"] = torch.mps.current_allocated_memory()/1024**2
        memory["post_step_Metal_driver_MiB"] = torch.mps.driver_allocated_memory()/1024**2
    group_results = gradients(model)
    with torch.inference_mode():
        zero = model.encode(torch.zeros_like(x), seen, torch.zeros_like(hidden))
        end = model.abundance(model.encode(x, seen, hidden))
        intervened = model.abundance(model.encode(x, seen, hidden, hierarchy=False))
        mx = max(float(t.abs().max()) for k, t in vars(zero).items() if k != "availability")
    total = sum(p.numel() for p in model.parameters())
    return {
        "torch": torch.__version__, "platform": platform.platform(), "device": str(device), "backend": backend,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "threads": torch.get_num_threads(), "batch": n, "warmup": args.warmup, "steps": args.steps,
        "dtype": "bf16_autocast" if args.bf16 else "float32", "capacity": args.capacity,
        "physical_nnz": net.stoichiometry.nnz, "physical_sha256": net.physical_sha256,
        "neural_typed_ports": sum(r.nnz for r in net.neural_roles),
        "permuted_neural_ports": structural_control(net).neural_permuted_ports,
        "parameters": total, "components": group_results,
        "shapes": {k: list(v.shape) for k, v in vars(state).items()} |
                  {"assay": list(y.shape), "dependency": list(deps.shape), "protein": list(prot.shape)},
        "median_s": dict(zip(("forward", "backward", "optimizer"),
                             map(statistics.median, zip(*timings, strict=True)), strict=True)),
        "memory": memory, "zero_dynamic_max_abs": mx,
        "hierarchy_mapped_intervention_mean_abs": float((end[:, model.mapped] -
                                                        intervened[:, model.mapped]).abs().mean()),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("audit", "profile", "pilot"))
    p.add_argument("--root", type=Path, default=Path.cwd())
    p.add_argument("--out", type=Path, required=True, help="Aggregate JSON output")
    p.add_argument("--bulk", type=Path, help="Pinned BulkRNABert directory")
    p.add_argument("--bulkformer-vocab", type=Path)
    p.add_argument("--chronos", type=Path)
    p.add_argument("--nci-source", type=Path, help="Pinned FluxProfilingREGP source checkout")
    p.add_argument("--audit-protein", action="store_true")
    p.add_argument("--prepare-functional", type=Path, help="Local-only directory for RNA/functional joins")
    p.add_argument("--device", default="cpu")
    p.add_argument("--encoder-device", default="cpu")
    p.add_argument("--backend", choices=("sparse", "index"))
    p.add_argument("--threads", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--steps", type=int, default=3)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--capacity", choices=("reference", "expressive"), default="expressive")
    p.add_argument("--bf16", action="store_true", help="CUDA profiler only")
    p.add_argument("--samples", type=int, default=64)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--seed", type=int, default=3019)
    args = p.parse_args()
    device = validate_device(args.device)
    if min(args.threads, args.batch_size, args.steps) < 1 or args.warmup < 0:
        p.error("Choose positive thread, batch, and step counts")
    if args.bf16 and (args.action != "profile" or device.type != "cuda" or not torch.cuda.is_bf16_supported()):
        p.error("BF16 is supported only in profiles on supported CUDA devices")
    torch.set_num_threads(args.threads)
    backend = args.backend or ("index" if device.type == "mps" else "sparse")
    if args.prepare_functional and (args.action != "audit" or not (args.chronos or args.audit_protein)):
        p.error("--prepare-functional requires audit and at least one functional source")
    if args.out.exists():
        p.error("Use a new aggregate output file")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    net = load_network(args.root / "data/v3")
    if args.action == "profile":
        record = profile(net, args, device, backend)
    else:
        if not args.bulk:
            p.error("--bulk is required for an input-axis audit or pilot")
        axes = {"BulkRNABert": gene_axis(args.bulk)}
        if args.bulkformer_vocab:
            axes["BulkFormer"] = tuple(pd.read_csv(args.bulkformer_vocab).ensembl_gene)
        joined = development_inputs(args.root, net, axes, args.chronos, args.audit_protein)
        if args.action == "audit":
            record = joined[-1]
            if args.prepare_functional:
                record["functional_archives"] = prepare_functional_archives(args.prepare_functional, net,
                                                                              joined[3], joined[4])
            if args.nci_source:
                record["nci60"] = audit_nci60(args.nci_source, net, joined[0].network,
                                              args.root / "data/v3/source/ccle/Model.csv")
        else:
            enc = BulkRNABert(args.bulk, validate_device(args.encoder_device))
            record = run_pilot(net, joined, enc, args.out.parent, device, backend, args.samples,
                               args.batch_size, args.epochs, args.seed)
    args.out.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    print(json.dumps(record, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
