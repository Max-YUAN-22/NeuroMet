"""Run donor-disjoint Track A regression on the frozen v1.2 development probes."""

import argparse
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time
import warnings
from zipfile import ZipFile

import numpy as np
from scipy.stats import rankdata
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet
from threadpoolctl import threadpool_limits
import torch
from torch import nn

from data_pipeline.download import file_digest
from metacompass.v6_baselines import features, kernel_predict, kernels, mask_groups
from metacompass.v71_data import json_write
from metacompass.v71_train import correlation, scale_fit
from metacompass.v8_optimization import internal_donor_mask
from metacompass.v8_train import ASSAY_TASKS, selection_scores


RIDGE = (.05, 1., 8.)
ELASTIC = ((.05, .25), (.15, .5), (.5, .5))
MLP = ((32, .005), (64, .05))
SEEDS = (3019, 3027, 3041)
IDENTITY_LABELS = ("reliable_compound_or_lipid_identity", "explicitly_unknown_MS_features",
                   "other_or_unresolved", "putative_mass_only_features")


@dataclass(frozen=True)
class Panel:
    name: str
    task: str
    targets: np.ndarray
    identity: np.ndarray
    x_fit: np.ndarray
    x_dev: np.ndarray
    y_fit: np.ndarray
    y_dev: np.ndarray
    fit_donors: np.ndarray
    dev_donors: np.ndarray
    inherited_transform: bool
    assay_sha256: str
    fit_rows: np.ndarray
    dev_rows: np.ndarray


def file_verified(path, expected):
    value = file_digest(path)
    if expected and value != expected:
        raise ValueError(f"Frozen input fingerprint mismatch for {path}")
    return value


def identity_labels(strata, name, targets):
    by_coordinate = {}
    for kind, coordinates in strata[name].items():
        if kind not in IDENTITY_LABELS:
            raise ValueError(f"Unregistered identity class {kind}")
        for k in coordinates:
            if k in by_coordinate:
                raise ValueError(f"Multiple evidence strata for {name}/{k}")
            by_coordinate[k] = kind
    return np.array([by_coordinate[k] for k in targets])


def frozen_release_rna(release, contract):
    """Verify the frozen expression and donor roles without loading assay values."""
    prepared = release / "prepared"
    manifest_path = prepared / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest_digest = file_verified(manifest_path, contract["prepared_manifest_sha256"])
    split_digest = file_verified(prepared / "split.npz", contract["donor_split_sha256"])
    file_verified(prepared / "split.npz", manifest["sha256"]["split.npz"])
    rna_digest = file_verified(prepared / "bulk.npy", manifest["sha256"]["bulk.npy"])
    x = np.load(prepared / "bulk.npy", mmap_mode="r")
    if x.shape[1] != len(manifest["bulk_axis"]):
        raise ValueError("Frozen expression axis differs from its manifest")
    with np.load(prepared / "split.npz", allow_pickle=False) as frozen:
        donors, outer = frozen["donor"], frozen["held"]
    if donors.shape != (len(x),) or outer.shape != donors.shape or outer.dtype != bool:
        raise ValueError("Frozen donor roles and expression rows differ")
    inner = internal_donor_mask(donors, outer)
    fitting = ~(outer | inner)
    roles = [set(donors[selector]) for selector in (fitting, inner, outer)]
    if any(roles[i] & roles[j] for i in range(3) for j in range(i)):
        raise ValueError("Donor crosses freeze partitions")
    protected_path = release / "registry/protected_donors.csv"
    with protected_path.open(newline="") as stream:
        protected = {row["donor_sha256"] for row in csv.DictReader(stream)}
    if protected & (roles[0] | roles[1]):
        raise ValueError("A protected donor appears in fitting or development")
    return manifest, x, donors, fitting, inner, (manifest_digest, split_digest, rna_digest)


def fitting_assay_values(path, fitting, expected_rows):
    """Decode the allowed fitting rows of a zipped NumPy assay matrix."""
    with ZipFile(path) as archive, archive.open("targets.npy") as stream:
        version = np.lib.format.read_magic(stream)
        headers = {(1, 0): np.lib.format.read_array_header_1_0, (2, 0): np.lib.format.read_array_header_2_0}
        if version not in headers:
            raise ValueError(f"Unsupported assay matrix header in {path}")
        shape, column_major, dtype = headers[version](stream)
        if len(shape) != 2 or shape[0] != expected_rows or dtype.kind not in "fiu":
            raise ValueError(f"Unexpected assay shape or dtype in {path}")
        width = shape[1]
        start = stream.tell()
        positions = np.flatnonzero(fitting)
        values = np.empty((len(positions), width), dtype=dtype)
        if column_major:
            size = dtype.itemsize
            for col in range(width):
                column = memoryview(stream.read(expected_rows * size))
                for i, row in enumerate(positions):
                    offset = int(row) * size
                    values[i, col] = np.frombuffer(column[offset:offset + size], dtype=dtype, count=1)[0]
        else:
            stride = width * dtype.itemsize
            for i, row in enumerate(positions):
                stream.seek(start + int(row) * stride)
                values[i] = np.frombuffer(stream.read(stride), dtype=dtype)
    return values


def load_panels(release, contract, strata, seed, budget, *, fitting_only=False):
    prepared = release / "prepared"
    manifest, x, donors, fitting, inner, fingerprints = frozen_release_rna(release, contract)
    ledger_path = release / "assays/coverage.json"
    ledger = json.loads(ledger_path.read_text())
    if ledger["prepared_rna_sha256"] != fingerprints[0]:
        raise ValueError("Added assay ledger is incompatible with frozen RNA")
    for name in contract["metabolism_development_panels"]:
        inherited = name in manifest["sources"]
        path = (prepared if inherited else release / "assays") / f"{name}.npz"
        digest = file_verified(path, manifest["sha256"].get(path.name))
        with np.load(path, allow_pickle=False) as data:
            rows = data["rows"]
            if (rows.ndim != 1 or rows.dtype.kind not in "iu" or np.any(rows < 0) or np.any(rows >= len(x))
                    or not np.array_equal(np.unique(rows), np.sort(rows))):
                raise ValueError(f"Invalid RNA mappings in {name}")
            if not fitting_only:
                raw = data["targets"]
            task = manifest["sources"][name]["task"] if inherited else str(data["task"])
        if not inherited:
            endpoint = ledger["panels"][name].get("provenance", {}).get("endpoint")
            task = ASSAY_TASKS.get(endpoint, task)
        if task != contract["task_by_panel"][name] or task not in ("abundance", "lipid"):
            raise ValueError(f"Unexpected endpoint for {name}")
        a, b = fitting[rows], inner[rows]
        if fitting_only:
            fit_values = fitting_assay_values(path, a, len(rows))
            b = np.zeros_like(a)
            dev_values = np.empty((0, fit_values.shape[1]), dtype=fit_values.dtype)
        else:
            fit_values, dev_values = raw[a], raw[b]
        # Match Study._append for the frozen seen-target probes. No outer row is
        # consumed or used to determine the target permutation.
        target = np.flatnonzero(np.isfinite(fit_values).sum(0) >= 8)
        np.random.default_rng(seed + sum(map(ord, name))).shuffle(target)
        target = target[:budget]
        if not len(target) or (not fitting_only and not b.any()):
            raise ValueError(f"Unscorable frozen panel {name}")
        yield Panel(name, task, target, identity_labels(strata, name, target),
                    x[rows[a]], x[rows[b]], fit_values[:, target], dev_values[:, target],
                    donors[rows[a]], donors[rows[b]], inherited, digest, rows[a], rows[b]), fingerprints


def scale_targets(y_fit, y_dev, inherited):
    if inherited:
        center, spread = scale_fit(y_fit)
        return np.clip((y_fit - center) / spread, -8., 8.), np.clip((y_dev - center) / spread, -8., 8.)
    center = np.zeros(y_fit.shape[1])
    spread = np.ones(y_fit.shape[1])
    for j in np.flatnonzero(np.isfinite(y_fit).sum(0) >= 8):
        center[j] = np.nanmean(y_fit[:, j])
        spread[j] = max(np.nanstd(y_fit[:, j]), .0001)
    return ((y_fit - center) / spread).astype(np.float32), ((y_dev - center) / spread).astype(np.float32)


def elastic_paths(x_fit, x_dev, y, donors, choices):
    result = {choice: np.full((len(x_dev), y.shape[1]), np.nan, np.float32) for choice in choices}
    for rows, columns in mask_groups(y, np.ones(y.shape[1], bool), 8):
        obs = y[np.ix_(rows, columns)]
        fit = x_fit[rows]
        # A supervised screen is recalculated inside each nested fit.
        unique, inverse, repeats = np.unique(donors[rows], return_inverse=True, return_counts=True)
        if len(unique) < 2:
            continue
        weights = 1. / repeats[inverse]
        scale = obs - np.average(obs, weights=weights, axis=0)
        cov = np.abs(fit.T @ (scale * weights[:, None]))
        count = min(192, x_fit.shape[1])
        screen = np.argsort(-cov, axis=0, kind="stable")[:count]
        for j, col in enumerate(columns):
            axis = screen[:, j]
            if not np.ptp(obs[:, j]):
                for prediction in result.values():
                    prediction[:, col] = obs[0, j]
                continue
            sub = np.asfortranarray(fit[:, axis], dtype=np.float64)
            query = x_dev[:, axis]
            for choice in choices:
                alpha, ratio = choice
                # High collinearity on small cohorts can make the weaker grid
                # points slow. Require a converged nested and final solution.
                model = ElasticNet(alpha=alpha, l1_ratio=ratio, max_iter=25000, tol=.0001,
                                   selection="random", precompute=False, random_state=3019)
                with warnings.catch_warnings():
                    warnings.simplefilter("error", ConvergenceWarning)
                    model.fit(sub, obs[:, j].astype(np.float64), sample_weight=weights)
                result[choice][:, col] = model.predict(query)
    return result


def mlp_paths(x_fit, x_dev, y, donors, choices, seeds):
    count = min(32, len(x_fit) - 1, x_fit.shape[1])
    pca = PCA(n_components=count, whiten=True, svd_solver="randomized", random_state=3019)
    a = torch.from_numpy(np.ascontiguousarray(pca.fit_transform(x_fit), dtype=np.float32))
    b = torch.from_numpy(np.ascontiguousarray(pca.transform(x_dev), dtype=np.float32))
    observed = np.isfinite(y)
    eligible = observed.sum(0) >= 8
    fit_y = torch.from_numpy(np.where(observed[:, eligible], y[:, eligible], 0.).astype(np.float32))
    _, inverse, repeats = np.unique(donors, return_inverse=True, return_counts=True)
    weights = torch.from_numpy((observed[:, eligible] / repeats[inverse, None]).astype(np.float32))
    total = weights.sum(0).clamp_min(1)
    result = {}
    for width, decay in choices:
        outputs = []
        for seed in seeds:
            torch.manual_seed(seed)
            model = nn.Sequential(nn.Linear(count, width), nn.GELU(), nn.Dropout(.10),
                                  nn.Linear(width, int(eligible.sum())))
            optimizer = torch.optim.AdamW(model.parameters(), lr=.005, weight_decay=decay)
            for _ in range(140):
                optimizer.zero_grad()
                loss = (((model(a) - fit_y).square() * weights).sum(0) / total).mean()
                loss.backward()
                optimizer.step()
            model.eval()
            with torch.inference_mode():
                out = np.full((len(b), y.shape[1]), np.nan, np.float32)
                out[:, eligible] = model(b).numpy()
            outputs.append(out)
        result[width, decay] = outputs
    return result


def predictions(x_fit, x_dev, y, donors, log_choices, chosen=None, seeds=(3019,)):
    local = {}
    for transform in log_choices:
        a, b, axis = features(x_fit, x_dev, transform)
        gram, cross = kernels(a, b, "linear")
        ridge = (chosen["Ridge"][1],) if chosen else RIDGE
        eligible = np.isfinite(y).sum(0) >= 8
        for penalty, predicted in kernel_predict(gram, cross, y, np.repeat("same assay", len(y)), donors,
                                                 eligible, ridge, minimum=8).items():
            local["Ridge", transform, penalty] = ([predicted], len(axis))
        if chosen is None or chosen["Elastic Net"][0] == transform:
            elastic = (chosen["Elastic Net"][1],) if chosen else ELASTIC
            for cfg, predicted in elastic_paths(a, b, y, donors, elastic).items():
                local["Elastic Net", transform, cfg] = ([predicted], len(axis))
        if chosen is None or chosen["MLP"][0] == transform:
            mlp = (chosen["MLP"][1],) if chosen else MLP
            for cfg, predicted in mlp_paths(a, b, y, donors, mlp, seeds).items():
                local["MLP", transform, cfg] = (predicted, len(axis))
    return local


def target_scores(y, predicted):
    measured = np.isfinite(y)
    columns = measured.sum(0) >= 8
    if not np.isfinite(predicted[:, columns]).all():
        raise ValueError("Missing predictions on a common supported target")
    out = np.full(y.shape[1], np.nan)
    rmse = np.full(y.shape[1], np.nan)
    for i in np.flatnonzero(columns):
        obs = measured[:, i]
        r = rankdata(y[obs, i])
        p = rankdata(predicted[obs, i])
        out[i] = np.corrcoef(r, p)[0, 1] if np.ptp(r) and np.ptp(p) else 0.
        rmse[i] = np.sqrt(np.mean((predicted[obs, i] - y[obs, i])**2))
    return out, rmse


def score(y, pred, identity):
    rho, rmse = target_scores(y, pred)
    summary = correlation(y, pred)
    if summary["targets"]:
        summary["rmse"] = float(np.nanmean(rmse))
        if not np.isclose(summary["rho"], np.nanmean(rho)):
            raise ValueError("Per-feature score differs from the formal evaluation")
    strata = {}
    for kind in IDENTITY_LABELS:
        mask = np.isfinite(rho) & (identity == kind)
        if mask.any():
            strata[kind] = {"targets": int(mask.sum()), "rho": float(rho[mask].mean()),
                            "rmse": float(rmse[mask].mean())}
    return summary | {"identity_strata": strata}, rho


def fit_panel(panel, transforms=("log", "rank")):
    donors = sorted(set(panel.fit_donors), key=lambda d: hashlib.sha256(f"formal-a-tune/3019/{d}".encode()).digest())
    folds = {donor: i % 3 for i, donor in enumerate(donors)}
    assigned = np.array([folds[d] for d in panel.fit_donors])
    candidates = {}
    for fold in range(3):
        validation = assigned == fold
        fit = ~validation
        if set(panel.fit_donors[fit]) & set(panel.fit_donors[validation]):
            raise ValueError("Tuning donor leakage")
        y_fit, y_dev = scale_targets(panel.y_fit[fit], panel.y_fit[validation], panel.inherited_transform)
        estimates = predictions(panel.x_fit[fit], panel.x_fit[validation], y_fit, panel.fit_donors[fit], transforms)
        for key, (prediction, _) in estimates.items():
            rho = correlation(y_dev, prediction[0], minimum=4)["rho"]
            candidates.setdefault(key, []).append(rho)

    methods = ("Ridge", "Elastic Net", "MLP")
    selected = {}
    for method in methods:
        eligible = [(np.mean(v), key) for key, v in candidates.items()
                    if key[0] == method and all(x is not None for x in v)]
        if not eligible:
            raise ValueError(f"{panel.name} has no finite nested donor score for {method}")
        selected[method] = max(eligible)[1][1:]
    y_fit, y_dev = scale_targets(panel.y_fit, panel.y_dev, panel.inherited_transform)
    fitted = predictions(panel.x_fit, panel.x_dev, y_fit, panel.fit_donors,
                         tuple(sorted({v[0] for v in selected.values()})), selected, SEEDS)
    result = {}
    by_target = np.isfinite(y_dev).sum(0)
    table = [{"panel": panel.name, "task": panel.task, "feature_index": int(i),
              "identity_evidence": str(k), "dev_observations": int(n)}
             for i, k, n in zip(panel.targets, panel.identity, by_target, strict=True)]
    for method, (transform, cfg) in selected.items():
        key = method, transform, cfg
        pred, axis = fitted[key]
        # Ridge and Elastic Net are deterministic. Preserve individual MLP
        # repeats and average performance rather than ensemble predictions.
        entries = [score(y_dev, p, panel.identity) for p in pred]
        aggregate = entries[0][0].copy()
        if aggregate["rho"] is not None:
            aggregate.update({field: float(np.mean([v[field] for v, _ in entries])) for field in ("rho", "rmse")})
            for kind, summary in aggregate["identity_strata"].items():
                for field in ("rho", "rmse"):
                    summary[field] = float(np.mean([v["identity_strata"][kind][field] for v, _ in entries]))
        for j, record in enumerate(table):
            values = [r[j] for _, r in entries]
            record[method] = float(np.mean(values)) if np.isfinite(values).all() else None
        result[method] = {"development": aggregate, "view": transform, "hyperparameters": cfg,
                          "input_features": axis, "inner_fold_rho": candidates[key],
                          "repeat_rho": [v["rho"] for v, _ in entries]}
    panel_receipt = {"task": panel.task, "probe_count": len(panel.targets),
                     "probe_sha256": hashlib.sha256(panel.targets.astype("<i8").tobytes()).hexdigest(),
                     "assay_sha256": panel.assay_sha256,
                     "fit_profiles": len(panel.fit_donors), "fit_donors": len(donors),
                     "development_profiles": len(panel.dev_donors), "development_donors": len(set(panel.dev_donors)),
                     "models": result}
    return panel_receipt, table


def summarize(panels):
    result = {}
    for method in ("Ridge", "Elastic Net", "MLP"):
        strata = {}
        methods = {name: x["models"][method]["development"] for name, x in panels.items()}
        macro = {}
        for task in ("abundance", "lipid"):
            values = [value["rho"] for name, value in methods.items() if panels[name]["task"] == task
                      and value["rho"] is not None]
            if values:
                macro[task] = float(np.mean(values))
        for tag in IDENTITY_LABELS:
            cells = [score["identity_strata"][tag] for score in methods.values() if tag in score["identity_strata"]]
            if cells:
                strata[tag] = {"panels": len(cells), "panel_target_pairs": sum(c["targets"] for c in cells),
                               "panel_macro_rho": float(np.mean([c["rho"] for c in cells]))}
        result[method] = selection_scores(macro) | {"identity_sensitivity": strata}
    return result


def run(release, scope, target_strata, out, threads=4):
    out.mkdir(parents=True, exist_ok=True)
    config = json.loads(scope.read_text())
    strata = json.loads(target_strata.read_text())
    seed, targets = config["evaluation_seed"], config["evaluation_targets"]
    if config["gene_limit"] is not None:
        raise ValueError("Formal baseline requires the frozen full gene axis")
    panels, target_rows = {}, []
    start = time.monotonic()
    torch.set_num_threads(threads)
    with threadpool_limits(threads):
        for panel, fingerprint in load_panels(release, config, strata, seed, targets):
            panels[panel.name], rows = fit_panel(panel)
            target_rows.extend(rows)
            print(panel.name, {k: v["development"]["rho"] for k, v in panels[panel.name]["models"].items()},
                  flush=True)
            json_write(out / "panels.json", panels)
    report = {
        "role": "Track A formal comparator",
        "split": "inner", "eval_seed": seed, "probe_budget": targets, "mlp_seeds": SEEDS,
        "scope_sha256": file_digest(scope),
        "strata_sha256": file_digest(target_strata),
        "manifest_sha256": fingerprint[0], "split_sha256": fingerprint[1], "bulk_sha256": fingerprint[2],
        "baseline_features": "Frozen full 19,062-gene input passed to train-only screens; Elastic Net caps selected genes at 192 per target; MLP uses at most 32 train-only PCs.",
        "hyperparameter_selection": "Panel-local threefold donor-grouped tuning inside the frozen fit partition. Nested transforms refit independently. Common probes and eight-observation support match the model score.",
        "identity_evidence": "Identical to formal frozen target strata. Identity evidence is assay-specific.",
        "holdouts": "Only nine requested assay panels opened. Outer and externally reserved rows are excluded before scaling, fitting, or scoring.",
        "score": summarize(panels), "panels": panels, "wall_seconds": time.monotonic() - start,
    }
    json_write(out / "baseline_summary.json", report)
    with (out / "development_target_scores.tsv").open("w", newline="") as stream:
        table = csv.DictWriter(stream, fieldnames=list(target_rows[0]), delimiter="\t")
        table.writeheader()
        table.writerows(target_rows)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("release", "scope", "target-strata", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--threads", type=int, default=4)
    run(**vars(cli.parse_args()))
