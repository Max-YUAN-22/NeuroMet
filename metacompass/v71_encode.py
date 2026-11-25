"""Exact observed-token BulkRNABert inference and resumable feature caching."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import resource
import time

import numpy as np
import torch

from data_pipeline.download import file_digest
from metacompass.v7_bulk import BulkRNABert, bins, to_tpm
from metacompass.v71_data import json_write, rna_contract


@torch.inference_mode()
def compact(encoder, ids, observed, selection, precision="float32"):
    """Remove unavailable keys while preserving absolute gene identities.

    All remaining queries attend to the same keys as the original masked forward.
    No pad token participates in transformer interactions.
    """
    positions = np.flatnonzero(observed)
    if not len(positions):
        raise ValueError("Empty observed BulkRNABert input")
    model = encoder.model
    device = encoder.device
    index = torch.from_numpy(positions).to(device)
    tokens = torch.from_numpy(ids[:, positions]).to(device)
    used = np.flatnonzero((selection >= 0) & np.isin(selection, positions))
    selected = torch.from_numpy(np.searchsorted(positions, selection[used])).to(device)
    dtypes = {"bfloat16": torch.bfloat16, "float16": torch.float16}
    autocast = torch.autocast("cuda", dtype=dtypes[precision]) if precision in dtypes else nullcontext()
    with autocast:
        x = model.expression_embedding_layer(tokens) + model.fc_gene_embedding(model.gene_embedding_layer(index))
        for layer in model.transformer_layers:
            x = layer(x)["embeddings"]
        retained = x.index_select(1, selected).float().cpu().numpy()
    if not np.isfinite(retained).all():
        raise FloatingPointError("Nonfinite frozen BulkRNABert outputs")
    result = np.zeros((len(ids), len(selection), x.shape[-1]), dtype=np.float32)
    result[:, used] = retained
    return result


def encode(prepared, upstream, cache, device, batch, precision="float32", max_rows=None):
    prepared, cache = Path(prepared), Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((prepared / "manifest.json").read_text())
    if file_digest(prepared / "bulk.npy") != manifest["sha256"]["bulk.npy"]:
        raise ValueError("RNA does not match the prepared input manifest")
    encoder = BulkRNABert(upstream, device)
    if tuple(manifest["bulk_axis"]) != encoder.genes:
        raise ValueError("Bulk checkpoint and prepared gene axes disagree")
    x = np.load(prepared / "bulk.npy", mmap_mode="r")
    lookup = {key: i for i, key in enumerate(encoder.genes)}
    selection = np.array([lookup.get(g, -1) for g in manifest["genes"]], dtype=np.int64)
    shape = (len(x), len(selection), 256)
    identity = {"rna": rna_contract(manifest), "shape": list(shape), "precision": precision}
    context_path, state_path = cache / "context.npy", cache / "done.npy"
    config_path = cache / "contract.json"
    if config_path.exists():
        previous = json.loads(config_path.read_text())
        legacy = [{"manifest": file_digest(prepared / "manifest.json"), "shape": list(shape), "bf16": False},
                  {"rna": rna_contract(manifest), "shape": list(shape), "bf16": False}]
        if previous != identity and (precision != "float32" or previous not in legacy):
            raise ValueError("Cache variant or input manifest mismatch")
        output = np.load(context_path, mmap_mode="r+")
        done = np.load(state_path, mmap_mode="r+")
        if previous != identity:
            json_write(config_path, identity)
    else:
        output = np.lib.format.open_memmap(context_path, mode="w+", dtype=np.float16, shape=shape)
        done = np.lib.format.open_memmap(state_path, mode="w+", dtype=np.bool_, shape=(len(x),))
        done[:] = False
        done.flush()
        json_write(config_path, identity)
    todo = np.flatnonzero(~done)
    if max_rows is not None:
        todo = todo[:max_rows]
    masks = {}
    for i in todo:
        mask = np.isfinite(x[i])
        masks.setdefault(np.packbits(mask).tobytes(), []).append(i)
    if encoder.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    completed = 0
    for rows in masks.values():
        for offset in range(0, len(rows), batch):
            ids = np.asarray(rows[offset:offset + batch])
            tokens, seen = bins(to_tpm(x[ids], "log2_TPM_plus_1"), encoder.tokenizer)
            output[ids] = compact(encoder, tokens, seen[0], selection, precision).astype(np.float16)
            output.flush()
            done[ids] = True
            done.flush()
            completed += len(ids)
            if completed % 64 < len(ids) or completed == len(todo):
                print(f"cache +{completed}/{len(todo)}; {int(done.sum())}/{len(done)} total", flush=True)
    report = {
        "device": str(device), "torch": torch.__version__, "batch": batch, "contexts": int(done.sum()),
        "new_contexts": completed, "seconds": time.monotonic()-start, "precision": precision,
        "process_maxrss_platform_units": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "gpu": torch.cuda.get_device_name() if encoder.device.type == "cuda" else None,
        "peak_cuda_allocated_MiB": torch.cuda.max_memory_allocated()/2**20 if encoder.device.type == "cuda" else None,
    }
    json_write(cache / "encode-receipt.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--precision", choices=("float32", "float16", "bfloat16"), default="float32")
    parser.add_argument("--max-rows", type=int)
    args = parser.parse_args()
    if args.batch < 1 or args.threads < 1 or (args.precision != "float32" and not args.device.startswith("cuda")):
        parser.error("Choose positive dimensions and CUDA for autocast")
    torch.set_num_threads(args.threads)
    print(json.dumps(encode(args.prepared, args.upstream, args.out, args.device, args.batch,
                            args.precision, args.max_rows), indent=2))


if __name__ == "__main__":
    main()
