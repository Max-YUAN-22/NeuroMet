"""Check the PR #26 BulkFormer release on RNA-only profiles and compare CPU with Metal."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from data_pipeline.download import file_digest
from metacompass.v8_upstream import to_metal


def run(args):
    from bulkformer.inference import extract_latest, load_latest
    from bulkformer.preprocessing import prepare_latest_input

    archive = json.loads(args.archive.read_text())["frozen_sources"]
    weight_hash = file_digest(args.bundle / "model.pt")
    if weight_hash != archive["weight_sha256"]:
        raise ValueError("BulkFormer weights differ from the PR #26 archive")
    model, vocabulary = load_latest(args.bundle, device="cpu")
    if model.release_metadata["checkpoint_id"] != archive["upstream"]["checkpoint"]:
        raise ValueError("BulkFormer checkpoint identity differs from the PR #26 archive")

    with args.rna.open(newline="") as stream:
        genes = next(csv.reader(stream))[1:]
    if not genes or not all(genes) or len(set(genes)) != len(genes):
        raise ValueError("Expected named, unique RNA columns")
    frame = pd.read_csv(args.rna, index_col=0)
    if args.gene_axis == "symbol":
        unique = vocabulary.loc[vocabulary.symbol.notna() & ~vocabulary.symbol.duplicated(keep=False)]
        symbols = unique.set_index("symbol").ensembl_gene
        frame = frame.loc[:, frame.columns.isin(symbols.index)].rename(columns=symbols)
    aligned, coverage = prepare_latest_input(frame, vocabulary, input_scale=args.input_scale)

    def extract():
        start = perf_counter()
        result = extract_latest(model, aligned, precision="fp32", batch_size=1, progress=False)["sample_embeddings"]
        if not np.isfinite(result).all():
            raise ValueError("BulkFormer produced a non-finite embedding")
        return result, perf_counter() - start

    reference, seconds = extract()
    report = {
        "checkpoint": model.release_metadata["checkpoint_id"], "weight_sha256": weight_hash,
        "bundle_manifest_sha256": file_digest(args.bundle / "manifest.json"),
        "input_sha256": file_digest(args.rna), "gene_axis": args.gene_axis, "input_scale": args.input_scale,
        "pooling": "mean_observed_genes", "model_genes": len(vocabulary),
        "observed_genes": coverage.observed_genes.tolist(),
        "missing_fraction": coverage.missing_fraction.tolist(), "embedding_shape": list(reference.shape),
        "torch": torch.__version__, "precision": "float32", "cpu_seconds": seconds,
    }
    if args.compare_mps:
        to_metal(model)
        accelerated, elapsed = extract()
        errors = np.linalg.norm(accelerated - reference, axis=1) / np.linalg.norm(reference, axis=1)
        report["metal"] = {"seconds": elapsed, "cpu_sparse_graph": True, "relative_l2": errors.tolist(),
                           "within_1e-4": bool(np.all(errors <= 1e-4))}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "archive", "rna", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--gene-axis", choices=("ensembl", "symbol"), required=True)
    parser.add_argument("--input-scale", choices=("counts", "tpm", "log1p_tpm", "log2_tpm"), required=True)
    parser.add_argument("--compare-mps", action="store_true")
    args = parser.parse_args()
    if args.compare_mps and not torch.backends.mps.is_available():
        parser.error("The Metal backend is unavailable")
    torch.set_num_threads(6)
    report = run(args)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
