"""Paired development comparisons for frozen metabolic prediction exports.

The JSON comparison spec has left and right entries with names and a list of
checkpoints (run directory, step number or "best"). The right entry can use
source="saved_ridge" or source="track_a" with a run directory and method key.
Each seed contributes one full checkpoint or two complementary S3 arms.
"""

import argparse
from collections import defaultdict
from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from scipy.stats import rankdata

from data_pipeline.download import file_digest


ENDPOINTS = {"abundance": "metabolite", "lipid": "lipid"}
MINIMUM = 8
METRIC_NAMES = (*ENDPOINTS.values(), "metabolism")
TRACK_A_SEEDS = (3019, 3027, 3041)
SKCM_PANEL = re.compile(r"^PDC000(?:739|740|741)_")


@dataclass(frozen=True)
class Prediction:
    donor: np.ndarray
    profile_row: np.ndarray
    target: np.ndarray
    identity: np.ndarray
    truth: np.ndarray
    predicted: np.ndarray
    supported: np.ndarray
    ridge: np.ndarray | None = None
    scale: tuple | None = None


def checked_prediction(**items):
    p = Prediction(**items)
    n, q = len(p.profile_row), len(p.target)
    if (p.profile_row.shape != (n,) or p.target.shape != (q,) or p.donor.shape != (n,)
            or p.identity.shape != (q,) or p.truth.shape != (n, q) or p.predicted.shape != (n, q)
            or p.supported.shape != (q,) or p.supported.dtype.kind != "b"):
        raise ValueError("Prediction axes, truth or support shape differs")
    if (not n or not q or len(np.unique(p.profile_row)) != n or len(np.unique(p.target)) != q
            or p.profile_row.dtype.kind not in "iu" or p.target.dtype.kind not in "iu"
            or np.any(p.profile_row < 0) or np.any(p.target < 0)
            or p.donor.dtype.kind not in "US" or np.any(p.donor == "")):
        raise ValueError("Missing or duplicate prediction identifiers")
    if np.isinf(p.truth).any() or np.isinf(p.predicted).any():
        raise ValueError("Infinite truth or forecast")
    if (np.any(np.isfinite(p.truth[:, p.supported]).sum(0) < MINIMUM)
            or not np.isfinite(p.predicted[:, p.supported]).all()):
        raise ValueError("Prediction support disagrees with the observations")
    if p.ridge is not None and (p.ridge.shape != (n, q) or np.isinf(p.ridge).any()
                               or not np.isfinite(p.ridge[:, p.supported]).all()):
        raise ValueError("Saved Ridge is missing or nonfinite on supported targets")
    if p.scale is not None:
        center, spread, clip = p.scale
        if (center.shape != (q,) or spread.shape != (q,) or not np.isfinite(center).all()
                or not np.isfinite(spread).all() or np.any(spread <= 0)
                or (clip.shape != () and clip.shape != (2,))):
            raise ValueError("Invalid saved target-scale metadata")
    return p


def load_prediction(path):
    names = ("donor", "profile_row", "target", "identity", "truth", "predicted", "supported")
    scale_names = ("target_center", "target_spread", "truth_clip")
    with np.load(path, allow_pickle=False) as archive:
        present = set(archive.files)
        if set(scale_names) & present and not set(scale_names) <= present:
            raise ValueError(f"Incomplete target-scale metadata in {path}")
        scale = tuple(archive[key] for key in scale_names) if set(scale_names) <= present else None
        return checked_prediction(**{key: archive[key] for key in names},
                                  ridge=archive["ridge"] if "ridge" in present else None, scale=scale)


def equal(a, b):
    return np.array_equal(a, b, equal_nan=True)


def check_pair(a, b, panel, *, rank_only=False, check_ridge=False):
    for key in ("profile_row", "donor", "target", "identity", "supported"):
        if not np.array_equal(getattr(a, key), getattr(b, key)):
            raise ValueError(f"{panel}: incompatible {key} axis or mask")
    if not np.array_equal(np.isfinite(a.truth), np.isfinite(b.truth)):
        raise ValueError(f"{panel}: incompatible truth observation masks")
    if rank_only:
        y, z = (rankdata(p.truth[:, p.supported], axis=0, nan_policy="omit") for p in (a, b))
        if not equal(y, z):
            raise ValueError(f"{panel}: truth ranks differ after source-specific scaling or clipping")
    elif not equal(a.truth, b.truth):
        raise ValueError(f"{panel}: truth differs on the saved target scale")
    if not rank_only and a.scale is not None and b.scale is not None:
        if not all(equal(x, y) for x, y in zip(a.scale, b.scale, strict=True)):
            raise ValueError(f"{panel}: target scale metadata differs")
    if check_ridge and (a.ridge is None or b.ridge is None or not equal(a.ridge, b.ridge)):
        raise ValueError(f"{panel}: S3 Ridge predictions differ across arms")


def combine_arms(arms, panel):
    """Average the two common-scale predictions within a seed before scoring."""
    if len(arms) == 1:
        return arms[0]
    a, b = arms
    check_pair(a, b, panel, check_ridge=True)
    return replace(a, predicted=np.mean(np.stack((a.predicted, b.predicted)), axis=0, dtype=np.float64))


def read_json(path):
    return json.loads(Path(path).read_text())


@dataclass(frozen=True)
class Checkpoint:
    path: Path
    step: int
    config: dict
    evidence: dict
    panels: dict


def seed_role(config):
    return config["seed"], config.get("dropout_seed", config["seed"]), config.get("tape_seed")


def metabolic_tape(path, updates):
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    batches = 0
    with path.open() as stream:
        for cursor in range(updates):
            line = stream.readline()
            if not line:
                raise ValueError(f"Sampling log ends before checkpoint: {path}")
            record = json.loads(line)
            if record["step"] != cursor:
                raise ValueError(f"Sampling log cursor differs at update {cursor}: {path}")
            if record.get("family") not in ENDPOINTS:
                continue
            data = [record[k] for k in ("family", "panel", "profile_rows", "targets", "observed_labels")]
            digest.update((json.dumps(data, separators=(",", ":"))+"\n").encode())
            batches += 1
    return {"sha256": digest.hexdigest(), "metabolic_updates": batches}


def load_checkpoint(entry, split, panels, contract, scope_sha):
    path = Path(entry["run"])
    config_file = path / "configuration.json"
    config = read_json(config_file)
    expected = {"scope": scope_sha, "prepared": contract["prepared_manifest_sha256"],
                "split": contract["donor_split_sha256"]}
    if any(config["data"].get(k) != value for k, value in expected.items()):
        raise ValueError(f"{path}: prediction checkpoint differs from frozen data contract")
    if config["stage"] not in {"posttrain", "fine-tune"}:
        raise ValueError(f"{path}: no supervised predictions for this stage")
    learning = path / "learning.json"
    state = read_json(learning) if learning.is_file() else {}
    requested = entry["step"]
    step = state["best"][1] if requested == "best" else requested
    if not isinstance(step, int) or step < 1:
        raise ValueError("Checkpoint step must be a positive integer or best")
    result, receipts = {}, {}
    for panel in panels:
        archive_path = path / "predictions" / split / f"{step:06d}-{panel}.npz"
        pred = load_prediction(archive_path)
        if (pred.ridge is not None) != (config["stage"] == "fine-tune"):
            raise ValueError(f"{archive_path}: saved Ridge does not match the reported stage")
        result[panel] = pred
        receipts[panel] = file_digest(archive_path)
    endpoint = next((row for row in state.get("history", ()) if row["step"] == step), None)
    environment = state.get("environment", {})
    evidence = {"run": str(path), "step": step, "selection": "monitor_best" if requested == "best" else "specified",
                "seed": config["seed"], "dropout_seed": seed_role(config)[1], "tape_seed": seed_role(config)[2],
                "dropout": config["settings"]["dropout"], "stage": config["stage"], "arm": config["arm"],
                "arch": config["arch"], "regime": config["regime"], "program_sha256": config.get("program_sha256"),
                "config_sha256": file_digest(config_file), "prediction_sha256": receipts,
                "device": environment.get("device"), "precision": environment.get("precision"),
                "metabolic_tape": metabolic_tape(path / "sampling.jsonl", step),
                "endpoint": ({k: endpoint[k] for k in ("seconds_cumulative", "seconds_validation", "exposure",
                                                       "peak_cuda_allocated") if k in endpoint}
                             if endpoint is not None else None)}
    return Checkpoint(path, step, config, evidence, result)


def checkpoint_groups(spec, split, panels, contract, scope_sha):
    grouped = defaultdict(list)
    for entry in spec["checkpoints"]:
        run = load_checkpoint(entry, split, panels, contract, scope_sha)
        grouped[run.config["seed"]].append(run)
    if not grouped:
        raise ValueError("At least one checkpoint is required")
    for seed, runs in grouped.items():
        if len(runs) == 1 and runs[0].config["arm"] != "full":
            raise ValueError(f"Seed {seed}: paired support/calibration requires both arm 0 and arm 1")
        if len(runs) != 1 and (len(runs) != 2 or {r.config["arm"] for r in runs} != {"0", "1"}
                               or {r.config["stage"] for r in runs} != {"fine-tune"}):
            raise ValueError(f"Seed {seed}: require one full checkpoint or two complementary S3 arms")
        runs.sort(key=lambda r: r.config["arm"])
        if any(r.config["fit_donor_sha256"] == runs[0].config["fit_donor_sha256"] for r in runs[1:]):
            raise ValueError(f"Seed {seed}: complementary support fingerprints must differ")
    return dict(sorted(grouped.items()))


def check_runs(left, right):
    first = next(iter(left.values()))[0].config
    runs = [r for arm in (left, right) for values in arm.values() for r in values]
    for run in runs:
        cfg = run.config
        if cfg["data"] != first["data"] or cfg["settings"]["dropout"] != first["settings"]["dropout"]:
            raise ValueError("Data or dropout settings differ across runs")
    layout = tuple(run.config["arm"] for run in next(iter(left.values())))
    for arm in (left, right):
        for values in arm.values():
            cfgs = [run.config for run in values]
            if tuple(cfg["arm"] for cfg in cfgs) != layout:
                raise ValueError("Prediction checkpoint arm layout changed")
            if any(seed_role(cfg) != seed_role(cfgs[0]) for cfg in cfgs):
                raise ValueError("Tape, initialization or dropout seeds differ across arms")
    if not right:
        return
    if tuple(left) != tuple(right):
        raise ValueError("Unequal paired initialization seed lists")
    for seed, left_runs in left.items():
        for a, b in zip(left_runs, right[seed], strict=True):
            if seed_role(a.config) != seed_role(b.config):
                raise ValueError("Paired initialization, dropout or tape seed differs")
            if (a.config["fit_donor_sha256"] != b.config["fit_donor_sha256"]
                    or a.config["stage"] != b.config["stage"]):
                raise ValueError("Paired checkpoint fitting donor set or stage differs")


def track_a(right, split, panels, seeds, scope_sha):
    root = Path(right["run"])
    run = read_json(root / "summary.json")
    receipts = read_json(root / "panels.json")
    if run["scope_sha256"] != scope_sha or run.get("split", "historical") != split:
        raise ValueError("Track A used a different probe scope or split")
    method = right["method"]
    results = {seed: {} for seed in seeds}
    digests = {}
    repeat_seeds = tuple(right.get("seeds", TRACK_A_SEEDS))
    for panel in panels:
        path = root / "predictions" / f"{panel}.npz"
        digest = file_digest(path)
        if digest != receipts[panel]["prediction_sha256"]:
            raise ValueError(f"Track A prediction digest differs for {panel}")
        digests[panel] = digest
        with np.load(path, allow_pickle=False) as archive:
            truth, prediction = archive["truth"], archive[method]
            if prediction.ndim == 2:
                prediction = prediction[None]
            if prediction.ndim != 3 or len(prediction) not in (1, len(repeat_seeds)):
                raise ValueError(f"Track A seed axis differs for {panel}")
            for seed in seeds:
                output = prediction[0 if len(prediction) == 1 else repeat_seeds.index(seed)]
                mask = (np.isfinite(truth).sum(0) >= MINIMUM) & np.isfinite(output).all(0)
                results[seed][panel] = checked_prediction(donor=archive["donors"], profile_row=archive["query_rows"],
                                                           target=archive["targets"], identity=archive["identity"],
                                                           truth=truth, predicted=output, supported=mask)
    return results, {"run": str(root), "method": method, "prediction_sha256": digests}


def study_groups(contract, panels):
    declared = contract.get("study_by_panel", {})
    return {name: declared.get(name, "CPTAC-SKCM" if SKCM_PANEL.match(name) else name) for name in panels}


def donor_draws(panel_donors, studies, nboot, seed):
    """One multinomial multiplicity per donor per study, reused by all assays."""
    rng = np.random.default_rng(seed)
    study_donors = defaultdict(set)
    for panel, donors in panel_donors.items():
        study_donors[studies[panel]].update(donors)
    owner, draws, sizes = {}, {}, {}
    for study, names in sorted(study_donors.items()):
        donors = np.array(sorted(names))
        if set(owner) & names:
            raise ValueError("A donor belongs to multiple study groups; assign a common study cluster")
        owner.update({donor: study for donor in donors})
        mult = rng.multinomial(len(donors), np.full(len(donors), 1. / len(donors)), size=nboot)
        sizes[study] = len(donors)
        for panel, members in panel_donors.items():
            if studies[panel] == study:
                draws[panel] = mult[:, np.searchsorted(donors, members)]
    return draws, sizes


class WeightedRanks:
    """Fast midranks equivalent to physically repeating each donor's rows."""

    def __init__(self, values, observed):
        self.order = np.argsort(np.where(observed, values, np.inf), axis=0, kind="stable")
        self.inverse = np.argsort(self.order, axis=0)
        sorted_values = np.take_along_axis(values, self.order, axis=0)
        changes = sorted_values[1:] != sorted_values[:-1]
        first = np.arange(len(values))[:, None]
        self.begin = np.maximum.accumulate(np.where(np.vstack((np.ones((1, values.shape[1]), bool), changes)),
                                                    first, 0), axis=0)
        self.end = np.minimum.accumulate(np.where(np.vstack((changes, np.ones((1, values.shape[1]), bool))),
                                                  first + 1, len(values))[::-1], axis=0)[::-1]

    def normalized(self, mass):
        ordered = np.take_along_axis(mass, self.order[None], axis=1)
        total = mass.sum(1, keepdims=True)
        cumulative = np.pad(np.cumsum(ordered, axis=1), ((0, 0), (1, 0), (0, 0)))
        begin = np.take_along_axis(cumulative, self.begin[None], axis=1)
        end = np.take_along_axis(cumulative, self.end[None], axis=1)
        # The average rank is (begin + end + 1)/2. Its centered value is
        # (begin + end - total)/2; the 1/2 cancels during normalization.
        centered = np.take_along_axis((begin + end - total).astype(np.float64), self.inverse[None], axis=1)
        vector = centered * np.sqrt(mass)
        norm = np.linalg.norm(vector, axis=1, keepdims=True)
        return np.divide(vector, norm, out=np.zeros_like(vector), where=norm > 0)


def macro(panel_values, panels, tasks, weights, *, studies=None):
    endpoints = defaultdict(list)
    for panel in panels:
        value = panel_values[panel]
        if value is not None:
            endpoints[tasks[panel]].append((studies[panel] if studies is not None else panel, value))
    result = {}
    for task, name in ENDPOINTS.items():
        terms = defaultdict(list)
        for group, value in endpoints[task]:
            terms[group].append(value)
        result[name] = (np.mean([np.mean(group, axis=0) for group in terms.values()], axis=0)
                        if terms else None)
    result["metabolism"] = None if any(result[k] is None for k in ENDPOINTS.values()) else sum(
        weights[task] * result[name] for task, name in ENDPOINTS.items())
    return result


def plain(values):
    return {key: None if v is None else float(v) for key, v in values.items()}


def grade_panel(left, right, draws, rank_only):
    seeds = tuple(left)
    base = left[seeds[0]]
    mask = base.supported
    truth = base.truth[:, mask]
    observed = np.isfinite(truth)
    n, q = truth.shape
    if not q:
        return None
    observed_counts = observed.sum(0)
    _, donor_rows = np.unique(base.donor, return_inverse=True)
    donor_observed = np.zeros((donor_rows.max() + 1, q), dtype=bool)
    np.logical_or.at(donor_observed, donor_rows, observed)
    first = np.unique(donor_rows, return_index=True)[1]
    original_donors = donor_observed.sum(0)
    candidates = {"left": left, "right": right}
    forecasts = {k: [lookup[seed].predicted[:, mask] for seed in seeds] for k, lookup in candidates.items()}
    rankers = {k: [WeightedRanks(p, observed) for p in collection] for k, collection in forecasts.items()}
    outcome = WeightedRanks(truth, observed)
    point_mass = observed[None]
    outcome_rank = outcome.normalized(point_mass)
    points = {k: np.concatenate([(outcome_rank * r.normalized(point_mass)).sum(1) for r in collection], axis=0)
              for k, collection in rankers.items()}
    rmse = {k: None if rank_only else np.array([
        np.sqrt(np.where(observed, (prediction - truth) ** 2, 0.).sum(0) / observed_counts)
        for prediction in collection]) for k, collection in forecasts.items()}
    effects, sparse, degenerate = [], 0, 0
    for start in range(0, len(draws), 32):
        current = draws[start:start + 32]
        mass = current[..., None] * observed[None]
        truth_rank = outcome.normalized(mass)
        active = (current[:, first] > 0).astype(np.int64) @ donor_observed
        sparse += int((active < MINIMUM).sum())
        degenerate += int((active < 2).sum())
        per_seed = [(truth_rank * (a.normalized(mass) - b.normalized(mass))).sum(1).mean(1)
                    for a, b in zip(rankers["left"], rankers["right"], strict=True)]
        effects.extend(np.mean(per_seed, axis=0))
    return {"n": n, "q": q, "observations": int(observed.sum()), "identity": base.identity[mask],
            "rho": points, "rmse": rmse, "delta_bootstrap": np.asarray(effects),
            "has_eight_donors": original_donors >= MINIMUM, "low_support_target_replicates": sparse,
            "below_two_donor_target_replicates": degenerate}


def interval(draws):
    return None if draws is None or not len(draws) else np.quantile(draws, [.025, .975]).tolist()


def budget_side(runs):
    values = [run.evidence for run in runs]
    endpoints = [v["endpoint"] for v in values]
    if not all(endpoints):
        return None
    required = {"seconds_cumulative", "exposure"}
    if any(not required <= set(endpoint) for endpoint in endpoints):
        return None
    labels, profiles = defaultdict(int), defaultdict(int)
    for row in endpoints:
        for task, counts in row["exposure"].items():
            labels[task] += counts["labels"]
            profiles[task] += counts["profiles"]
    return {"stage_wall_seconds": sum(e["seconds_cumulative"] for e in endpoints),
            "hardware_and_precision": sorted({(v["device"] or "unknown", v["precision"] or "unknown") for v in values}),
            "label_exposures": dict(labels), "profile_exposures": dict(profiles),
            "metabolic_tapes": [v["metabolic_tape"] for v in values]}


def budget_match(left, right):
    reports = {}
    for seed in left:
        a, b = budget_side(left[seed]), budget_side(right.get(seed, ())) if right else None
        comparable = bool(a and b and a["hardware_and_precision"] == b["hardware_and_precision"]
                          and b["stage_wall_seconds"] > 0 and a["stage_wall_seconds"] > 0
                          and all("unknown" not in fields for fields in a["hardware_and_precision"]))
        ratio = a["stage_wall_seconds"] / b["stage_wall_seconds"] if comparable else None
        same = bool(a and b and all(a[key].get(task, 0) == b[key].get(task, 0)
                                    for key in ("label_exposures", "profile_exposures") for task in ENDPOINTS))
        reports[seed] = {"left": a, "right": b, "stage_wall_ratio": ratio,
                         "within_10pct_same_hardware_stage_wall": None if ratio is None else .9 <= ratio <= 1.1,
                         "identical_metabolic_exposure_counts": same if a and b else None,
                         "identical_metabolic_tape": (a["metabolic_tapes"] == b["metabolic_tapes"]
                             if a and b and all(a["metabolic_tapes"] + b["metabolic_tapes"]) else None)}
    return reports


def compare(scope, specification, split, out, nboot=2000, seed=None):
    contract, spec = read_json(scope), read_json(specification)
    if split not in {"monitor", "historical"} or nboot < 0:
        raise ValueError("Compare monitor or historical development with a nonnegative bootstrap count")
    panels = contract["metabolism_development_panels"]
    tasks, weights = contract["task_by_panel"], contract["selection_weights"]
    if len(set(panels)) != len(panels) or not all(tasks[p] in ENDPOINTS for p in panels):
        raise ValueError("Inconsistent fixed metabolic scope")
    if weights != {"abundance": .7, "lipid": .3}:
        raise ValueError("Metabolic selection weights differ from the frozen 70/30 metric")
    scope_sha = file_digest(scope)
    lspec, rspec = spec["left"], spec["right"]
    left = checkpoint_groups(lspec, split, panels, contract, scope_sha)
    source = rspec.get("source", "checkpoints")
    if source not in {"checkpoints", "saved_ridge", "track_a"}:
        raise ValueError("Right source must be checkpoints, saved_ridge or track_a")
    right = checkpoint_groups(rspec, split, panels, contract, scope_sha) if source == "checkpoints" else {}
    check_runs(left, right)
    seeds = tuple(left)
    left_points, right_points = ({s: {p: combine_arms([r.panels[p] for r in group[s]], p) for p in panels}
                                  for s in seeds} if group else {} for group in (left, right))
    external = None
    if source == "saved_ridge":
        if any(p.ridge is None for per_seed in left_points.values() for p in per_seed.values()):
            raise ValueError("Saved Ridge requires S3 predictions with an explicit anchor")
        right_points = {s: {p: replace(left_points[s][p], predicted=left_points[s][p].ridge) for p in panels}
                        for s in seeds}
    rank_only = source == "track_a"
    if rank_only:
        right_points, external = track_a(rspec, split, panels, seeds, scope_sha)
    for panel in panels:
        base = left_points[seeds[0]][panel]
        for s in seeds:
            a, b = left_points[s][panel], right_points[s][panel]
            check_pair(base, a, panel, check_ridge=base.ridge is not None)
            check_pair(a, b, panel, rank_only=rank_only, check_ridge=a.ridge is not None and not rank_only)

    studies = study_groups(contract, panels)
    bootstrap_seed = contract["evaluation_seed"] if seed is None else seed
    donors = {p: left_points[seeds[0]][p].donor for p in panels}
    draws, sizes = donor_draws(donors, studies, nboot, bootstrap_seed)
    scores = {panel: grade_panel({s: left_points[s][panel] for s in seeds},
                                 {s: right_points[s][panel] for s in seeds}, draws[panel], rank_only) for panel in panels}

    def values(key, *, select=None):
        return {p: None if m is None else select(m[key]) if select else m[key] for p, m in scores.items()}

    def point(k, selection, *, filter_targets=None, study_balanced=False):
        mapped = {}
        for p, grade in scores.items():
            keep = None if grade is None or filter_targets is None else filter_targets(grade)
            score = None if grade is None or (keep is not None and not keep.any()) else grade["rho"][k]
            mapped[p] = None if score is None else np.mean(score if keep is None else score[:, keep], axis=1)
        return macro(mapped, selection, tasks, weights, studies=studies if study_balanced else None)

    def summarized(selection, **kwargs):
        a, b = (point(side, selection, **kwargs) for side in ("left", "right"))
        delta = {name: None if a[name] is None else a[name] - b[name] for name in METRIC_NAMES}
        return {side: plain({name: None if runs is None else np.mean(runs) for name, runs in terms.items()})
                for side, terms in (("left", a), ("right", b), ("delta_left_minus_right", delta))}

    boot = macro(values("delta_bootstrap"), panels, tasks, weights)
    exact_a, exact_b = (point(side, panels) for side in ("left", "right"))
    each_seed = {s: {metric: None if exact_a[metric] is None else float(exact_a[metric][i] - exact_b[metric][i])
                     for metric in METRIC_NAMES} for i, s in enumerate(seeds)}
    grades = {}
    for panel, details in scores.items():
        grade = {"study": studies[panel], "task": tasks[panel], "donors": len(set(donors[panel])),
                 "profiles": len(donors[panel]), "probe_targets": len(left_points[seeds[0]][panel].target),
                 "scored_targets": 0, "observations": 0, "rho_left": None, "rho_right": None}
        if details is not None:
            grade |= {"scored_targets": details["q"], "observations": details["observations"],
                      "rho_left": float(details["rho"]["left"].mean()), "rho_right": float(details["rho"]["right"].mean()),
                      "delta_ci95": interval(details["delta_bootstrap"]),
                      "low_support_target_replicates": details["low_support_target_replicates"],
                      "below_two_donor_target_replicates": details["below_two_donor_target_replicates"],
                      "rmse": {side: None if value is None else float(value.mean())
                               for side, value in details["rmse"].items()},
                      "identity": {str(identity): {"targets": int((details["identity"] == identity).sum()),
                                                   **{side: float(measure[:, details["identity"] == identity].mean())
                                                      for side, measure in details["rho"].items()}}
                                   for identity in np.unique(details["identity"])}}
        grades[panel] = grade
    report = {
        "split": split, "independent_validation": False,
        "evidence_role": "fit-internal model selection monitor" if split == "monitor" else "previously examined historical development",
        "left": lspec["name"], "right": rspec["name"], "scope_sha256": scope_sha, "seeds": seeds,
        "comparison": summarized(panels), "seed_deltas": each_seed, "panels": grades,
        "sensitivity": {"study_balanced": summarized(panels, study_balanced=True),
                        "at_least_eight_donors_per_target": summarized(panels, filter_targets=lambda g: g["has_eight_donors"]),
                        "reliable_identity": summarized(panels, filter_targets=lambda g: g["identity"] ==
                                                        "reliable_compound_or_lipid_identity"),
                        "leave_one_study_out": {study: summarized([p for p in panels if studies[p] != study]) for study in sizes},
                        "leave_one_panel_out": {name: summarized([p for p in panels if p != name]) for name in panels}},
        "bootstrap": {"replicates": nboot, "seed": bootstrap_seed, "donors_by_study": sizes,
                      "target_policy": "Original common support remains fixed; a zero-variance resample contributes zero rho.",
                      "scope": "Donors resampled within each observed study; no inference to new studies.",
                      "paired_delta_ci95": {k: interval(v) for k, v in boot.items()}},
        "scale": ("Track A matched measured-mask truth ranks only; paired RMSE unavailable across fit scales."
                  if rank_only else "Identical exported truth scale; paired S3 anchors must be exactly equal."),
        "checkpoint_evidence": {side: [r.evidence for runs in groups.values() for r in runs]
                                for side, groups in (("left", left), ("right", right))},
        "external_reference": external,
        "budget": {"scope": "Saved stage wall time, excluding upstream stages, cache and unsuccessful attempts.",
                   "per_seed": budget_match(left, right)},
    }
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    staging = out.with_suffix(out.suffix + ".tmp")
    staging.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    staging.replace(out)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", type=Path, required=True, help="Frozen development contract.json")
    parser.add_argument("--specification", type=Path, required=True, help="JSON comparing paired checkpoint routes")
    parser.add_argument("--split", choices=("monitor", "historical"), required=True)
    parser.add_argument("--out", type=Path, required=True, help="Write only aggregate development statistics")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, help="Resampling seed, defaulting to the contract evaluation seed")
    args = parser.parse_args()
    compare(args.scope, args.specification, args.split, args.out, args.bootstrap, args.seed)


if __name__ == "__main__":
    main()
