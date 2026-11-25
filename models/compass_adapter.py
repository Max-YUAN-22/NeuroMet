"""Frozen official COMPASS inference and feature-contract checks."""

import json
import os
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from data_pipeline.download import file_digest


def read_tpm(path: Path) -> pd.DataFrame:
    from data_pipeline.verify import tpm_matrix

    tpm_matrix(path, genes_in_rows=False)
    return pd.read_csv(path, sep="\t", index_col=0, dtype={"Index": str}, keep_default_na=False)


def resolve_device(device: str) -> str:
    if device == "auto":
        if torch.cuda.is_available():
            return "cuda"
        return "mps" if torch.backends.mps.is_available() else "cpu"
    parsed = torch.device(device)
    if parsed.type == "cuda":
        if not torch.cuda.is_available() or (parsed.index is not None and parsed.index >= torch.cuda.device_count()):
            raise ValueError(f"Requested CUDA device unavailable: {device}")
    elif parsed.type == "mps":
        if parsed.index not in (None, 0) or not torch.backends.mps.is_available():
            raise ValueError(f"Requested MPS device unavailable: {device}")
        return "mps"
    elif device != "cpu":
        raise ValueError("Supported devices are cpu, mps, cuda, cuda:<index>, and auto")
    return device


class CompassAdapter:
    def __init__(self, cache: Path, config: Path, kind: str, device: str):
        self.config = json.loads(config.read_text())
        self.kind = kind
        resolved = resolve_device(device)
        # The pinned official provider keeps preprocessing and inference native on CPU for Metal runs.
        self.device = "cpu" if resolved == "mps" else resolved
        if kind not in self.config["checkpoints"] or (kind != "pt" and not kind.endswith("_loco")):
            raise ValueError(f"Unsupported COMPASS checkpoint: {kind}")
        self.checkpoint = self.config["checkpoints"][kind]
        self.path = cache / self.checkpoint["filename"]
        package = self.config["package"]
        if version(package) != self.config["version"]:
            raise ValueError(f"Install the pinned {package}=={self.config['version']}")
        self.sha256 = file_digest(self.path)
        if self.sha256 != self.checkpoint["sha256"]:
            raise ValueError(f"Unexpected SHA-256 for official checkpoint {self.path.name}")

        from compass import FineTuner, PreTrainer, loadcompass

        # The pinned upstream loader deletes absolute paths in its temporary directory.
        self.model = loadcompass(os.path.relpath(self.path), map_location="cpu")
        if not isinstance(self.model, (PreTrainer if kind == "pt" else FineTuner)):
            raise ValueError(f"Unexpected upstream checkpoint type for {kind}")
        self.model.device = self.device
        self.model.model.eval().requires_grad_(False)
        self.genes = list(self.model.feature_name)
        if len(self.genes) != self.config["n_genes"] or len(set(self.genes)) != len(self.genes):
            raise ValueError("Unexpected checkpoint gene ordering")

    def prepare_tpm(self, expression: pd.DataFrame) -> pd.DataFrame:
        if expression.empty or not expression.index.is_unique or not expression.columns.is_unique:
            raise ValueError("Expression must be nonempty with unique sample and feature IDs")
        if any(not isinstance(key, str) or not key or "$$" in key for key in expression.index):
            raise ValueError("Sample IDs must be nonempty strings without the upstream delimiter $$")
        expected = ["cancer_code", *self.genes]
        if set(expression.columns) != set(expected):
            raise ValueError(f"COMPASS TPM requires the checkpoint gene panel ({len(self.genes)} genes) and cancer_code")
        ordered = expression.loc[:, expected]
        cancer = ordered["cancer_code"].to_numpy(dtype=float)
        if not np.isin(cancer, range(33)).all():
            raise ValueError("Invalid COMPASS cancer code")
        values = ordered.to_numpy(dtype=np.float32)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("Expression must contain finite nonnegative TPM")
        return ordered

    @torch.inference_mode()
    def features(self, expression: pd.DataFrame, *, batch_size: int = 16) -> tuple[pd.DataFrame, pd.DataFrame]:
        if self.kind != "pt":
            raise ValueError("Immune feature extraction requires the TCGA-only PT model")
        x = self.prepare_tpm(expression)
        _, scores = self.model.extract(x, batch_size=batch_size, num_workers=0)
        _, vectors = self.model.project(x, batch_size=batch_size, num_workers=0)
        if not scores.index.equals(x.index) or scores.shape != (len(x), self.config["extract_columns"]):
            raise ValueError("Unexpected official extract sample alignment or shape")
        concepts = [key for key in scores.columns if key != "CANCER"]
        if len(concepts) != self.config["project_concepts"] or len(set(concepts)) != len(concepts):
            raise ValueError("Unexpected official concept axis")
        keys = pd.Index([f"{sample}$${concept}" for sample in x.index for concept in concepts])
        if not vectors.index.is_unique or set(vectors.index) != set(keys):
            raise ValueError("Unexpected official project identifiers")
        vectors = vectors.loc[keys]
        if vectors.shape != (len(keys), self.config["project_channels"]):
            raise ValueError("Unexpected official project channels")
        if not np.isfinite(scores.to_numpy()).all() or not np.isfinite(vectors.to_numpy()).all():
            raise ValueError("Nonfinite COMPASS features")
        return scores, vectors

    @torch.inference_mode()
    def response(self, expression: pd.DataFrame, *, batch_size: int = 16) -> pd.Series:
        if not self.kind.endswith("_loco"):
            raise ValueError("Response benchmark requires an official LOCO checkpoint")
        x = self.prepare_tpm(expression)
        _, probs = self.model.predict(x, batch_size=batch_size, num_workers=0)
        if not probs.index.equals(x.index) or list(probs.columns) != [0, 1]:
            raise ValueError("Unexpected official response output")
        values = probs.to_numpy()
        if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
            raise ValueError("Invalid official response probabilities")
        return probs[1].rename("probability_response")
