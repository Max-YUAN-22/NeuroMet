"""Run the original author's BulkFormer-147M sample readout on CPU or Metal."""

import importlib
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from data_pipeline.download import file_digest
from metacompass.v8_upstream import transcribe


PAPER_CHECKPOINT = "BulkFormer-147M-paper"


def features(raw, genes, release, device, spec):
    config = spec["paper_release"]
    weights = release / "BulkFormer-147M.pt"
    sources = {"BulkFormer-147M.pt": spec["weight_sha256"], **config["assets_sha256"]}
    for name, sha in sources.items():
        if file_digest(release / name) != sha:
            raise ValueError(f"Unexpected paper BulkFormer asset {name}")
    modules = {}
    for name, sha in config["upstream_code_sha256"].items():
        imported = importlib.import_module(name.removesuffix(".py").replace("/", "."))
        if file_digest(Path(imported.__file__)) != sha:
            raise ValueError(f"Unexpected paper BulkFormer code for {name}")
        modules[name] = imported
    vocabulary = pd.read_csv(release / "bulkformer_gene_info.csv", usecols=["ensg_id"]).ensg_id
    settings = modules["model/config.py"].model_params
    if len(vocabulary) != settings["gene_length"] or not vocabulary.is_unique or vocabulary.isna().any():
        raise ValueError("Original BulkFormer gene vocabulary is invalid")
    model_input = transcribe(raw, genes, vocabulary)
    fractions = (model_input == -10).mean(1)
    if not len(fractions) or not np.all(fractions == fractions[0]) or fractions[0] == 1:
        raise ValueError("The registered paper aggregation needs one common observed axis")

    edge, value = [torch.load(release / name, map_location="cpu", weights_only=True)
                   for name in ("G_tcga.pt", "G_tcga_weight.pt")]
    if (edge.dtype != torch.int64 or edge.shape != (2, len(value)) or value.dtype != torch.float32
            or not torch.isfinite(value).all() or edge.min() < 0 or edge.max() >= len(vocabulary)):
        raise ValueError("Original BulkFormer graph is invalid")
    # The upstream notebook transposes SparseTensor(row=edge[1], col=edge[0]).
    graph = torch.sparse_coo_tensor(edge, value, (len(vocabulary),) * 2).coalesce().to_sparse_csr()
    model = modules["utils/BulkFormer.py"].BulkFormer(**settings, graph=graph, gene_emb=None)
    state = torch.load(weights, map_location="cpu", weights_only=True, mmap=True)
    model.load_state_dict({key.removeprefix("module."): value for key, value in state.items()}, strict=True)
    model.eval().requires_grad_(False).to(device)
    # Native sparse matrix multiplication needs a 2D tensor. Inference uses a single sample per batch.
    for block in model.gb_formers:
        layer = block.g.cpu()
        layer.register_forward_pre_hook(lambda _, inputs: (inputs[0][0].cpu(), *inputs[1:]))
        layer.register_forward_hook(lambda _, inputs, result: result[None].to(device))

    start = perf_counter()
    pooled = []
    with torch.inference_mode():
        for row in model_input:
            tokens = model(torch.as_tensor(row[None], device=device), mask_prob=float(fractions[0]))
            pooled.append(tokens.cpu().numpy().mean(1)[0])
    result = np.asarray(pooled)
    if result.shape != (len(raw), settings["dim"] + 3) or result.dtype != np.float32 or not np.isfinite(result).all():
        raise ValueError("Invalid original BulkFormer pooled readout")
    return result, {
        "upstream": {"checkpoint": PAPER_CHECKPOINT, "code_commit": config["source_commit"],
                     "trainable_parameters": 0, "architecture": settings},
        "weight_sha256": sources["BulkFormer-147M.pt"], "device": device, "cpu_sparse_graph": True,
        "batch": 1, "numeric": "float32", "pooling": "mean-all-gene-tokens-with-summary-channels",
        "seconds": perf_counter() - start, "observed_genes_per_profile": (model_input >= 0).sum(1).tolist(),
        "assets_sha256": sources, "torch_version": torch.__version__,
    }
