"""Pinned BulkRNABert inferences and local, input-bound contextual cache."""
import csv
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from types import MethodType

import numpy as np
import torch
from torch.nn import functional as F

from data_pipeline.download import file_digest
from metacompass.training_runtime import atomic_save

BULK_REPO = "InstaDeepAI/BulkRNABert"
BULK_REVISION = "4ee84d56647299e0b0143a6f1b91d9905209f6df"
BULK_WEIGHTS = "20769ab08873906efaec0509f065530243240b60db0090452b6aa5606863f340"
BULK_AXIS = "a93accc9a436780ee3da5bc2475539748d504caaebbc1b7adf3b2f48157d433c"
BULK_MODULE_FILES = {
    "bulkrnabert.py": "3b3c1d70a4365421f84a9b747bf625646ca164f2aa10247b40e8df42d4d08d89",
    "config.json": "f514e8f2fdb214d1d357cd5c26d039f9df6fc53b1751c7f542caed89ed173ae9",
    "tokenizer_config.json": "2c22574d04ba868d30608786e896a8283d41a9b85a3b9543bba7ffe21225ac36",
}
TPM_UNITS = {"TPM", "log2_TPM_plus_1", "length_normalized_log2_TPM_plus_1"}
CACHE_VERSION = "bulkRNA-keymask-v1"


def gene_axis(directory):
    with (Path(directory) / "tcga_sample.csv").open(newline="") as file:
        genes = tuple(gene for gene in next(csv.reader(file)) if gene != "identifier")
    digest = hashlib.sha256("\n".join(genes).encode()).hexdigest()
    if digest != BULK_AXIS or len(genes) != len(set(genes)):
        raise ValueError("Unexpected BulkRNABert gene axis")
    return genes


def to_tpm(values, unit):
    if unit not in TPM_UNITS:
        raise ValueError(f"Cannot use {unit} as TPM")
    values = np.asarray(values, dtype=np.float32)
    if np.isinf(values).any() or (values[np.isfinite(values)] < 0).any():
        raise ValueError("TPM or log2(TPM+1) must be finite nonnegative where measured")
    return values if unit == "TPM" else np.expm1(values * np.float32(np.log(2)))


def exact_sdpa(self, query, key, value, attention_mask=None, attention_weight_bias=None):
    """Same Q/K/V weights using SDPA. Requires no attention map output."""
    if attention_weight_bias is not None:
        raise ValueError("Pinned BulkRNABert does not use a score bias")
    def project(projection, tensor, dim):
        return projection(tensor).reshape(len(tensor), tensor.shape[1], self.num_heads, dim).transpose(1, 2)

    q = project(self.w_q, query, self.key_size)
    k = project(self.w_k, key, self.key_size)
    v = project(self.w_v, value, self.value_size)
    hidden = F.scaled_dot_product_attention(q, k, v, attn_mask=attention_mask, dropout_p=0.)
    return {
        "embeddings": self.output(hidden.transpose(1, 2).reshape(len(query), query.shape[1], -1)),
        "attention_weights": None,
    }


def bins(tpm, config):
    n = config["n_expressions_bins"]
    expression = np.log10(1 + tpm) / config["normalization_factor"]
    seen = np.isfinite(tpm)
    edges = np.linspace(config["min_omic_value"], config["max_omic_value"], n)
    tokens = np.digitize(np.where(seen, expression, 0), edges).clip(0, n-1)
    tokens[tpm == 0] = 0
    tokens[~seen] = n + 1
    return tokens, seen


class BulkRNABert:
    def __init__(self, directory, device="cpu"):
        from safetensors.torch import load_file

        directory = Path(directory)
        for filename, sha in {*BULK_MODULE_FILES.items(), ("model.safetensors", BULK_WEIGHTS)}:
            if file_digest(directory / filename) != sha:
                raise ValueError(f"Unexpected BulkRNABert release file {filename}")
        self.genes = gene_axis(directory)
        self.tokenizer = json.loads((directory / "tokenizer_config.json").read_text())
        self.device = torch.device(device)
        spec = spec_from_file_location("author_bulkrnabert_v7", directory / "bulkrnabert.py")
        upstream = module_from_spec(spec)
        spec.loader.exec_module(upstream)
        settings = json.loads((directory / "config.json").read_text())
        settings["embeddings_layers_to_save"] = (4,)
        config = upstream.BulkRNABertConfig(**settings)
        self.model = upstream.BulkRNABert(config)
        self.model.load_state_dict(load_file(directory / "model.safetensors"), strict=True)
        for layer in self.model.transformer_layers:
            layer.mha.forward = MethodType(exact_sdpa, layer.mha)
        self.model.requires_grad_(False).eval().to(self.device)

    @torch.inference_mode()
    def extract(self, values, unit, selected, batch_size=1):
        if values.ndim != 2 or values.shape[1] != len(self.genes) or not 0 < batch_size:
            raise ValueError("Expected [samples, released genes] and a positive batch size")
        selected = np.asarray(selected, dtype=np.int64)
        if np.any(selected >= len(self.genes)) or np.any(selected < -1):
            raise ValueError("Unexpected contextual gene index")
        tpm = to_tpm(values, unit)
        results = []
        for start in range(0, len(tpm), batch_size):
            token, seen = bins(tpm[start:start+batch_size], self.tokenizer)
            if not seen.any(1).all():
                raise ValueError("At least one measured bulk gene is needed per sample")
            x = torch.from_numpy(token).to(self.device)
            mask = torch.from_numpy(seen).to(self.device)
            result = self.model(x, attention_mask=mask[:, None, None, :])["embeddings_4"]
            keep = torch.as_tensor(selected.clip(0), device=self.device)
            aligned = result.index_select(1, keep)
            observed = mask.index_select(1, keep) & torch.as_tensor(selected >= 0, device=self.device)
            results.append(aligned.masked_fill(~observed[..., None], 0).float().cpu())
        return torch.cat(results)

    def cached(self, path, values, unit, selected, batch_size=1):
        values = np.asarray(values, dtype="<f4", order="C")
        select = np.asarray(selected, dtype="<i8")
        digest = hashlib.sha256(CACHE_VERSION.encode() + BULK_WEIGHTS.encode() + BULK_AXIS.encode()
                                + unit.encode() + select.tobytes())
        digest.update(np.asarray(values.shape, dtype="<i8").tobytes())
        digest.update(memoryview(values).cast("B"))
        key = digest.hexdigest()
        path = Path(path)
        if path.exists():
            result = torch.load(path, weights_only=True, map_location="cpu")
            if result["key"] != key:
                raise ValueError("Bulk context cache is stale or comes from a different sample/axis")
            return result["hidden"]
        hidden = self.extract(values, unit, select, batch_size).half()
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_save({"key": key, "hidden": hidden}, path)
        return hidden
