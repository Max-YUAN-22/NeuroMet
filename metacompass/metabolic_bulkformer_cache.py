"""Rebuild pooled BulkFormer features for the original v1.2 fitting rows."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from data_pipeline.download import file_digest
from metacompass.metabolic_formal_baselines import file_verified, frozen_release_rna
from metacompass.v8_upstream import WEIGHTS, load, to_metal, transcribe


KIND = "regenerated-v12-fitting-rna"


def fitting_inputs(release, scope, archive):
    contract_path = scope / "contract.json"
    scope_hash = file_verified(contract_path, archive["scope_sha256"])
    contract = json.loads(contract_path.read_text())
    manifest, x, _, fitting, _, (manifest_hash, split_hash, rna_hash) = frozen_release_rna(release, contract)
    coverage = json.loads((release / "assays" / "coverage.json").read_text())
    if coverage["prepared_rna_sha256"] != manifest_hash:
        raise ValueError("Added assay ledger is incompatible with frozen RNA")

    fit_rows = []
    for name in contract["metabolism_development_panels"]:
        parent = "prepared" if name in manifest["sources"] else "assays"
        path = release / parent / f"{name}.npz"
        file_verified(path, manifest["sha256"].get(path.name))
        with np.load(path, allow_pickle=False) as panel:
            rows = panel["rows"]
        if (rows.ndim != 1 or rows.dtype.kind not in "iu" or not len(rows) or np.min(rows) < 0
                or np.max(rows) >= len(x) or len(np.unique(rows)) != len(rows)):
            raise ValueError(f"Invalid RNA row index for {name}")
        fit_rows.append(rows[fitting[rows]])
    if not fit_rows or not any(len(rows) for rows in fit_rows):
        raise ValueError("No original fitting RNA rows for the locked assay scope")
    rows = np.unique(np.concatenate(fit_rows)).astype(np.int64)
    return rows, x, tuple(manifest["bulk_axis"]), {
        "scope_sha256": scope_hash, "prepared_manifest_sha256": manifest_hash,
        "donor_split_sha256": split_hash, "bulk_sha256": rna_hash,
    }


def pooled_features(raw, native_axis, weights, device, batch):
    """Extract the archived float32 observed-gene pooled representation from log2 TPM."""
    from bulkformer.inference import extract_latest

    if batch <= 0:
        raise ValueError("Batch size must be positive")
    model, model_axis, upstream = load(weights, "cpu" if device == "mps" else device)
    if device == "mps":
        to_metal(model)
    model_input = transcribe(raw, native_axis, model_axis)
    start = perf_counter()
    values = extract_latest(model, model_input, precision="fp32", batch_size=batch)["sample_embeddings"]
    if values.shape != (len(raw), model.config.dim) or values.dtype != np.float32 or not np.isfinite(values).all():
        raise ValueError("Unexpected pooled BulkFormer feature shape, type or values")
    return values, {"upstream": upstream, "weight_sha256": upstream["weight_sha256"], "device": device,
                    "cpu_sparse_graph": device == "mps", "batch": batch, "numeric": "float32",
                    "pooling": "mean-observed-v1", "seconds": perf_counter() - start,
                    "observed_genes_per_profile": (model_input >= 0).sum(1).tolist()}


def rebuild(release, scope, archive, weights, out, device, batch):
    if out.exists():
        raise FileExistsError(f"Choose a new cache directory: {out}")
    reference = json.loads(archive.read_text())
    if reference["frozen_sources"]["weight_sha256"] != WEIGHTS:
        raise ValueError("BulkFormer weights differ from the archived comparison")
    rows, raw, native_axis, source = fitting_inputs(release, scope, reference)
    values, encoder = pooled_features(raw[rows], native_axis, weights, device, batch)

    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as scratch:
        stage = Path(scratch) / "cache"
        stage.mkdir(mode=0o700)
        np.save(stage / "pooled.npy", values, allow_pickle=False)
        np.save(stage / "rows.npy", rows, allow_pickle=False)
        receipt = {"kind": KIND, **source, **encoder, "profiles": len(rows), "width": values.shape[1],
                   "feature_sha256": file_digest(stage / "pooled.npy"),
                   "rows_sha256": file_digest(stage / "rows.npy")}
        (stage / "completed.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
        stage.rename(out)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("release", "scope", "archive", "weights", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--batch", type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(6)
    print(json.dumps(rebuild(**vars(args)), indent=2))


if __name__ == "__main__":
    main()
