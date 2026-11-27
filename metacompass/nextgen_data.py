"""Shared fit/query contracts and immutable next-generation forecast exports."""
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import subprocess
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.stats import rankdata

from data_pipeline.download import file_digest
from metacompass.metabolic_formal_residual import grouped_splits

MIN_DONORS = 8


@dataclass(frozen=True)
class Profiles:
    x: np.ndarray
    sample: np.ndarray
    donor: np.ndarray
    study: np.ndarray
    genes: np.ndarray
    targets: np.ndarray
    tokens: np.ndarray | None = None

    def __post_init__(self):
        n = len(self.sample)
        if self.x.shape != (n, len(self.genes)) or self.donor.shape != (n,) or self.study.shape != (n,):
            raise ValueError("RNA and sample, donor, study or gene coordinates do not align")
        if not n or any(axis.ndim != 1 or axis.dtype.kind != "U" or np.any(axis == "")
                        for axis in (self.sample, self.donor, self.study, self.genes, self.targets)):
            raise ValueError("Profile coordinates must be nonempty text identifiers")
        if any(len(np.unique(axis)) != len(axis) for axis in (self.sample, self.genes, self.targets)):
            raise ValueError("Sample, gene and target coordinates must be unique")
        if not len(self.targets) or not len(self.genes) or np.isinf(self.x).any():
            raise ValueError("Invalid RNA values or empty feature axis")
        if self.tokens is not None and (self.tokens.ndim != 2 or len(self.tokens) != n
                                        or not self.tokens.shape[1] or np.isinf(self.tokens).any()):
            raise ValueError("Invalid frozen BulkFormer token features")

    def take(self, rows):
        return Profiles(self.x[rows], self.sample[rows], self.donor[rows], self.study[rows],
                        self.genes, self.targets, None if self.tokens is None else self.tokens[rows])


def validate_labels(profiles, y):
    y = np.asarray(y, dtype=float)
    if y.shape != (len(profiles.x), len(profiles.targets)) or np.isinf(y).any():
        raise ValueError("Fitting assay shape or encoding differs from its coordinates")
    return y


def disjoint(fit, query):
    for name in ("genes", "targets"):
        if not np.array_equal(getattr(fit, name), getattr(query, name)):
            raise ValueError(f"Fitting and query {name} axes differ")
    require_separate(fit.donor, query.donor)
    if np.intersect1d(fit.sample, query.sample).size:
        raise ValueError("A sample appears in both fitting and query roles")
    if (fit.tokens is None) != (query.tokens is None) or (
        fit.tokens is not None and fit.tokens.shape[1] != query.tokens.shape[1]
    ):
        raise ValueError("Fitting and query token feature axes differ")


def require_separate(fit_donors, query_donors):
    if np.intersect1d(fit_donors, query_donors).size:
        raise ValueError("A donor appears in both fitting and validation/query roles")


def inner_splits(data, strategy):
    if strategy == "study":
        studies = np.unique(data.study)
        if len(studies) < 2:
            raise ValueError("Leave-study-out validation requires two fitting studies")
        splits = ((~np.isin(data.donor, data.donor[held]), held)
                  for study in studies for held in [data.study == study])
    elif strategy == "donor":
        if np.unique(data.donor).size < 3:
            raise ValueError("Three donor folds require at least three donors")
        splits = grouped_splits(data.donor, "nextgen-inner-v1", count=3)
    else:
        raise ValueError(f"Unknown inner split strategy {strategy}")
    for fit, val in splits:
        if not fit.any() or not val.any():
            raise ValueError("Inner split has an empty fitting or validation role")
        require_separate(data.donor[fit], data.donor[val])
        assert not np.any(fit & val)
        yield fit, val


def support(y, donors, minimum=MIN_DONORS):
    _, inverse = np.unique(donors, return_inverse=True)
    observed = np.zeros((inverse.max() + 1, y.shape[1]), dtype=bool)
    np.logical_or.at(observed, inverse, np.isfinite(y))
    return observed.sum(0) >= minimum


def target_rhos(y, pred, donor, study, minimum=MIN_DONORS):
    """Equal study weight with matched masks and within-study donor aggregation."""
    cells = []
    for cohort in np.unique(study):
        rows = study == cohort
        a, b = y[rows], pred[rows]
        valid = np.isfinite(a) & np.isfinite(b)
        _, inverse = np.unique(donor[rows], return_inverse=True)
        n = inverse.max() + 1
        if n != len(inverse):
            count = np.zeros((n, a.shape[1]))
            aa, bb = np.zeros_like(count), np.zeros_like(count)
            np.add.at(count, inverse, valid)
            np.add.at(aa, inverse, np.where(valid, a, 0))
            np.add.at(bb, inverse, np.where(valid, b, 0))
            valid = count > 0
            a, b = aa / count.clip(1), bb / count.clip(1)
        rank_a = rankdata(np.where(valid, a, np.nan), axis=0, nan_policy="omit")
        rank_b = rankdata(np.where(valid, b, np.nan), axis=0, nan_policy="omit")
        count = valid.sum(0)
        rank_a = np.where(valid, rank_a - (count + 1) / 2, 0)
        rank_b = np.where(valid, rank_b - (count + 1) / 2, 0)
        norm_a = np.linalg.norm(rank_a, axis=0)
        norm = norm_a * np.linalg.norm(rank_b, axis=0)
        corr = np.divide((rank_a * rank_b).sum(0), norm, out=np.zeros_like(norm), where=norm > 0)
        cells.append(np.where((count >= minimum) & (norm_a > 0), corr, np.nan))
    return available_mean(np.asarray(cells), axis=0)


def available_mean(values, axis=None):
    count = np.isfinite(values).sum(axis)
    total = np.nansum(values, axis=axis)
    return np.divide(total, count, out=np.full_like(total, np.nan, dtype=float), where=count > 0)


def read_packet(path, *, fitting):
    """Only open a role-specific packet with the exact permitted members."""
    axes = {"x", "sample", "donor", "study", "genes", "targets"}
    required = axes | ({"y"} if fitting else set())
    if path.name == "protected_donors.csv":
        raise ValueError("A protected registry cannot be used as input")
    with np.load(path, allow_pickle=False) as packet:
        if set(packet.files) not in (required, required | {"tokens"}):
            raise ValueError("Unexpected arrays in the fitting or query RNA-only packet")
        profiles = Profiles(**{key: packet[key] for key in axes},
                            tokens=packet["tokens"] if "tokens" in packet else None)
        return (profiles, validate_labels(profiles, packet["y"])) if fitting else profiles


def source_sha():
    receipt = os.environ.get("METACOMPASS_BASE_SHA")
    if receipt is None:
        receipt = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[1], text=True
        ).strip()
    if not re.fullmatch(r"[0-9a-f]{40}", receipt):
        raise ValueError("A full Git commit SHA is required")
    return receipt


def new_output(path):
    path = path.resolve()
    for parent in (path, *path.parents):
        if parent.name in {"programhub_diagnosis", "metaridge-kernel", "kernel-complementarity"} or (
            parent.name == "results" and parent.parent.name == "course_benchmark"
        ):
            raise ValueError(f"An archive cannot be used for output: {path}")
    path.mkdir(parents=True, exist_ok=False, mode=0o700)
    return path


def seal(path, query, predictions, fit):
    """Reserve a fresh directory and publish the receipt after the forecast is complete."""
    allowed = {"git_sha", "seed", "inner_cv_scores", "selected_hyperparams", "trainable_params",
               "gpu_model", "wall_seconds", "query_outcomes_read"}
    if not allowed <= set(fit) or fit["query_outcomes_read"] != 0:
        raise ValueError("Missing blinded fitting provenance")
    assert fit["query_outcomes_read"] == 0
    values = {key: np.asarray(value) for key, value in predictions.items()}
    if not values or any(value.shape != (len(query.x), len(query.targets)) or np.isinf(value).any()
                         for value in values.values()):
        raise ValueError("Invalid forecast matrix or axes")
    path = new_output(path)
    forecast = path / "predictions.npz"
    coordinates = {key: getattr(query, key) for key in ("sample", "donor", "study", "targets")}
    if set(coordinates) & set(values):
        raise ValueError("Prediction names collide with forecast coordinates")
    with NamedTemporaryFile(dir=path, suffix=".npz", delete=False) as staged:
        np.savez_compressed(staged, **coordinates, **values)
    Path(staged.name).rename(forecast)
    with (path / "fit.json").open("x") as stream:
        json.dump(fit | {"predictions_sha256": file_digest(forecast)}, stream, allow_nan=False, indent=2)
        stream.write("\n")


def read_sealed(path, query):
    fit = json.loads((path / "fit.json").read_text())
    forecast = path / "predictions.npz"
    if fit["query_outcomes_read"] != 0 or fit["predictions_sha256"] != file_digest(forecast):
        raise ValueError("Forecast fingerprint or blindness receipt does not match")
    with np.load(forecast, allow_pickle=False) as saved:
        for key in ("sample", "donor", "study", "targets"):
            if not np.array_equal(saved[key], getattr(query, key)):
                raise ValueError(f"Forecast differs from the registered {key} coordinate")
        return {key: saved[key] for key in saved.files if key not in {"sample", "donor", "study", "targets"}}
