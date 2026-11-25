"""Run the published BulkFormer Latest CPU/GPU path on two public RNA examples."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import resource
import time

import numpy as np
import pandas as pd
import torch

from metacompass.v7_bulk import BulkRNABert, gene_axis
from metacompass.v7_network import load_network


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--bulk", type=Path, required=True, help="Pinned BulkRNABert release")
    parser.add_argument("--latest", type=Path, required=True, help="Verified BulkFormer Latest bundle")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=5)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--check-bulk-rnabert", action="store_true")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a new output path")
    from bulkformer.inference import load_latest, extract_latest
    from bulkformer.preprocessing import prepare_latest_input

    torch.set_num_threads(args.threads)
    sample_path = args.bulk / "tcga_sample.csv"
    frame = pd.read_csv(sample_path, index_col="identifier").iloc[:2].copy()
    # One deliberate missingness challenge using the same deterministic positions.
    frame.iloc[1, ::20] = np.nan
    net = load_network(args.root / "data/v3")
    start = time.perf_counter()
    model, vocab = load_latest(args.latest, args.device)
    load_time = time.perf_counter() - start
    x, coverage = prepare_latest_input(frame, vocab, input_scale="tpm")
    genes = tuple(vocab.ensembl_gene)
    selected = np.flatnonzero(vocab.ensembl_gene.isin(net.genes))
    start = time.perf_counter()
    outputs = extract_latest(model, x, gene_indices=selected, return_expression=True,
                             precision="fp32", batch_size=1, progress=False)
    elapsed = time.perf_counter() - start
    report = {
        "candidate": "BulkFormer Latest", "checkpoint": model.release_metadata,
        "parameters": sum(p.numel() for p in model.parameters()), "device": args.device,
        "axis_genes": len(genes), "axis_sha256": hashlib.sha256("\n".join(genes).encode()).hexdigest(),
        "matched_GEM_genes": len(selected), "verified_release": True,
        "load_s": load_time, "seconds_for_two_example_profiles": elapsed,
        "peak_process_RSS_MiB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss /
        (1024**2 if platform.system() == "Darwin" else 1024),
        "observed_genes": coverage.observed_genes.tolist(),
        "shapes": {k: list(v.shape) for k, v in outputs.items()},
        "all_values_finite": all(np.isfinite(v).all() for v in outputs.values()),
    }
    if args.check_bulk_rnabert:
        model = None
        bert = BulkRNABert(args.bulk, args.device)
        axis = gene_axis(args.bulk)
        lookup = {gene: i for i, gene in enumerate(axis)}
        x = frame.reindex(columns=axis).to_numpy(np.float32)
        start = time.perf_counter()
        hidden = bert.extract(x, "TPM", [lookup.get(g, -1) for g in net.genes])
        report["BulkRNABert_same_examples"] = {
            "observed_genes": np.isfinite(x).sum(1).tolist(), "shape": list(hidden.shape),
            "all_values_finite": bool(hidden.isfinite().all()),
            "seconds_for_two_example_profiles": time.perf_counter() - start,
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
