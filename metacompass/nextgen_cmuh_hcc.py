"""Donor-isolated CMUH RNA-to-lipid benchmark with checked blind forecasts."""

import argparse
import csv
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from course_benchmark.metrics import Panel, evaluate
from course_benchmark.run import write_table
from data_pipeline.download import file_digest
from metacompass.metabolic_cmuh_workbench import END, HEADER_SHA256, START
from metacompass.metabolic_formal_residual import grouped_splits
from metacompass.nextgen_adaptive_metaridge import PENALTIES, AdaptiveMetaRidge, forecast
from metacompass.nextgen_data import (
    MIN_DONORS, Profiles, available_mean, disjoint, inner_splits, new_output, read_sealed, seal, source_sha,
    support, target_rhos,
)
from metacompass.nextgen_deepkernel import fit_deepkernel_v2
from metacompass.nextgen_fluxrank import SEEDS_V2, fit_predict, match_genes
from metacompass.v6_baselines import features, kernels
from scripts.audit_nextgen_v12 import fold_scores, standardize
from scripts.metabolic_cmuh_audit import CROSSWALK_SHA256, audit

METHODS = {
    "ridge": "Ridge",
    "adaptive": "AdaptiveMetaRidge inductive",
    "ranknet": "RankNet (5-seed)",
    "deepkernel": "DeepKernel-MetaRidge v2",
}
TRACKS = {"A": "TP", "B": "NT", "C": None}
BOOT = 2000
TABLE = "ST005107.mwtab.txt"
JSON_TABLE = "ST005107.mwtab.json"
FOLD_LABEL = "nextgen-cmuh-hcc-20261127"


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def pmol(cell):
    if not cell.strip():
        return np.nan
    value = float(cell)
    if not np.isfinite(value) or value < 0:
        raise ValueError("Nonfinite or negative deposited pmol")
    return value


def assay_header(stream):
    header = []
    for line in stream:
        if line.rstrip("\r\n") == START:
            break
        header.append(line)
        if len(header) > 3000:
            raise ValueError("Missing Workbench data block sentinel")
    if hashlib.sha256("".join(header).encode()).hexdigest() != HEADER_SHA256:
        raise ValueError("Workbench header SHA-256 differs from the audited absolute-pmol release")
    sample_line = stream.readline().rstrip("\r\n").split("\t")
    factors = stream.readline().rstrip("\r\n").split("\t")
    if len(factors) == len(sample_line) + 1 and factors[-1] == "":
        factors.pop()
    columns = sample_line[1:]
    if (sample_line[0] != "Samples" or factors[0] != "Factors" or len(factors) != len(sample_line)
            or len(columns) != len(set(columns)) or "" in columns):
        raise ValueError("Malformed or ambiguous Workbench sample/factor header")
    return columns, dict(zip(columns, factors[1:], strict=True))


def assay_rows(stream):
    for line in stream:
        row = line.rstrip("\r\n")
        if row == END:
            return
        terms = row.split("\t")
        if not terms[0] or len(terms) < 2:
            raise ValueError("Malformed Workbench lipid row")
        yield terms[0], terms[1:]
    raise ValueError("Truncated Workbench lipid data block")


def assay_design(inputs):
    """Check specimen and feature axes, resolving only JSON-confirmed trailing blanks."""
    with (inputs / "sample_crosswalk_public.csv").open(newline="") as stream:
        crosswalk = {r["lipidomics_mb_sample_id"]: r["lipidomics_matrix_column"]
                     for r in csv.DictReader(stream) if r["has_lipidomics"] == "Y"}
    factor_rows = {r["local_sample_id"]: r["factors"] for r in read_json(inputs / "workbench-factors.txt").values()}
    with (inputs / TABLE).open(newline="") as stream:
        columns, factors = assay_header(stream)
        if len(columns) != 168 or set(columns) != set(crosswalk.values()) or factors != factor_rows:
            raise ValueError("Workbench sample/factor axes differ from the audited join")
        names, ragged = [], {}
        for name, cells in assay_rows(stream):
            names.append(name)
            if len(cells) != len(columns):
                ragged[name] = cells
    if len(names) != 2324 or len(set(names)) != len(names):
        raise ValueError("Unexpected deposited lipid feature axis")
    record, = read_json(inputs / JSON_TABLE)
    identity = record["METABOLOMICS WORKBENCH"]
    data = record["MS_METABOLITE_DATA"]
    if (identity["STUDY_ID"], identity["ANALYSIS_ID"], data["Units"]) != ("ST005107", "AN008693", "pmol"):
        raise ValueError("Workbench JSON is from a different analysis or measurement unit")
    json_rows = {r["Metabolite"]: r for r in data["Data"]}
    if len(json_rows) != len(data["Data"]) or set(json_rows) != set(names):
        raise ValueError("Workbench text and JSON lipid axes differ")
    trailing_blanks = {}
    for name, cells in ragged.items():
        official = json_rows[name]
        absent = columns[len(cells):]
        if (not absent or set(official) != {"Metabolite", *columns}
                or cells != [str(official[s]) for s in columns[:len(cells)]]
                or any(official[s] != "" for s in absent)):
            raise ValueError(f"Workbench JSON does not confirm the location of omitted blanks for {name}")
        trailing_blanks[name] = absent
    return names, crosswalk, columns, trailing_blanks


def read_labels(inputs, design, samples):
    """Parse only the numeric cells requested by this command, in its own sample order."""
    path = inputs / TABLE
    if file_digest(path) != design["inputs_sha256"][TABLE]:
        raise ValueError("Workbench file SHA-256 differs from the frozen design")
    with path.open(newline="") as stream:
        columns, _ = assay_header(stream)
        if columns != design["assay_columns"]:
            raise ValueError("Workbench column order differs from the frozen design")
        lookup = {sample: j for j, sample in enumerate(columns)}
        positions = [lookup[design["crosswalk"][sample]] for sample in samples]
        labels = []
        for (name, cells), expected in zip(assay_rows(stream), design["targets"], strict=True):
            omitted = design["trailing_blank_coordinates"].get(name, [])
            if name != expected or len(cells) + len(omitted) != len(columns) or omitted != columns[len(cells):]:
                raise ValueError("Workbench feature order or row width differs from the frozen design")
            labels.append([pmol(cells[j]) if j < len(cells) else np.nan for j in positions])
    return np.log1p(np.asarray(labels, dtype=float).T)


def donor_folds(donor):
    return np.stack([held for _, held in grouped_splits(donor, FOLD_LABEL)]).argmax(0)


def roles(donor, tissue, fold, track, outer):
    restrict = TRACKS[track]
    active = np.ones(len(donor), dtype=bool) if restrict is None else tissue == restrict
    fit, test = (fold != outer) & active, (fold == outer) & active
    if not fit.any() or not test.any() or np.intersect1d(donor[fit], donor[test]).size:
        raise ValueError("CMUH outer split must strictly separate donor blocks")
    return fit, test


def paired_indices(donor, tissue, fold):
    sides = {t: {d: i for i, d in enumerate(donor) if tissue[i] == t} for t in ("TP", "NT")}
    if any(len(sides[t]) != (tissue == t).sum() for t in sides):
        raise ValueError("CMUH pairs must contain one sample per donor and tissue")
    donors = sorted(sides["TP"].keys() & sides["NT"].keys())
    tp, nt = (np.asarray([sides[t][d] for d in donors], dtype=int) for t in ("TP", "NT"))
    if not np.array_equal(fold[tp], fold[nt]):
        raise ValueError("CMUH paired tissues belong to different held folds")
    return tp, nt


def paired_difference(values, tp, nt, exact_ratio=False):
    if exact_ratio:
        # log(expm1(z)) without overflow at large log1p concentrations.
        with np.errstate(invalid="ignore", divide="ignore"):
            values = np.where(values > 0, (values + np.log(-np.expm1(-values))) / np.log(2), np.nan)
    return values[tp] - values[nt]


def prepare(inputs, out):
    if file_digest(inputs / "sample_crosswalk_public.csv") != CROSSWALK_SHA256:
        raise ValueError("CMUH public crosswalk SHA-256 mismatch")
    targets, crosswalk, columns, trailing = assay_design(inputs)
    out = new_output(out)
    rna_path = out / "rna.npz"
    evidence = audit(inputs, rna_path)
    if (evidence["matched_donors"], evidence["matched_specimens"], evidence["matched_both_tissues_donors"],
            evidence["matched_specimens_by_tissue"]) != (67, 122, 55, {"TP": 59, "NT": 63}):
        raise ValueError("GEO and Workbench joins differ from the registered CMUH roster")
    with np.load(rna_path, allow_pickle=False) as rna:
        donor, tissue = (rna[k] for k in ("anonymized_patient_id", "tissue_type"))
        fold = donor_folds(donor)
    tp, _ = paired_indices(donor, tissue, fold)
    if len(tp) != 55:
        raise ValueError("CMUH paired donor count changed")
    evidence["input_sha256"].update({name: file_digest(inputs / name) for name in (TABLE, JSON_TABLE)})
    write_json(out / "design.json", {"targets": targets, "assay_columns": columns, "crosswalk": crosswalk,
               "trailing_blank_coordinates": trailing, "workbench_header_sha256": HEADER_SHA256,
               "inputs_sha256": evidence["input_sha256"], "rna_sha256": evidence["rna_sha256"],
               "rna_audit": evidence, "fold": fold.tolist(), "fold_label": FOLD_LABEL, "git_sha": source_sha()})


def load_design(path):
    design = read_json(path / "design.json")
    rna_path = path / "rna.npz"
    if file_digest(rna_path) != design["rna_sha256"]:
        raise ValueError("CMUH RNA packet SHA-256 differs from its design")
    with np.load(rna_path, allow_pickle=False) as rna:
        donor, tissue = (rna[k] for k in ("anonymized_patient_id", "tissue_type"))
        data = Profiles(np.log1p(rna["x"]), rna["lipidomics_mb_sample_id"], donor, np.repeat("CMUH", len(donor)),
                        rna["gene"], np.asarray(design["targets"]))
    fold = np.asarray(design["fold"])
    if not np.array_equal(fold, donor_folds(donor)):
        raise ValueError("CMUH fold assignments differ from the registered donor grouping")
    return design, data, tissue, fold


def partition_labels(inputs, design_path, out):
    design, data, tissue, fold = load_design(design_path)
    out = new_output(out)
    checksums = {}
    for track in TRACKS:
        for outer in range(3):
            fit, _ = roles(data.donor, tissue, fold, track, outer)
            name = f"{track}-outer-{outer}.npz"
            y = read_labels(inputs, design, data.sample[fit])
            np.savez_compressed(out / name, sample=data.sample[fit], targets=data.targets, y=y)
            checksums[name] = file_digest(out / name)
    write_json(out / "completed.json", {"design_sha256": file_digest(design_path / "design.json"),
               "source_sha256": design["inputs_sha256"][TABLE], "fit_packet_sha256": checksums})


def training_labels(training, design_path, fit, track, outer):
    manifest = read_json(training / "completed.json")
    name = f"{track}-outer-{outer}.npz"
    path = training / name
    digest = file_digest(path)
    if (manifest["design_sha256"] != file_digest(design_path / "design.json")
            or manifest["fit_packet_sha256"][name] != digest):
        raise ValueError("CMUH training pack does not match the frozen fold design")
    with np.load(path, allow_pickle=False) as labels:
        if (not np.array_equal(labels["sample"], fit.sample)
                or not np.array_equal(labels["targets"], fit.targets)
                or labels["y"].shape != (len(fit.sample), len(fit.targets))):
            raise ValueError("CMUH training pack includes mismatched sample or target coordinates")
        return labels["y"], digest


def fit_ridge(fit, y, test):
    disjoint(fit, test)
    options = [((), 0., alpha) for alpha in PENALTIES]
    scores = {view: [] for view in ("log", "rank")}

    def bank(a, b, view):
        left, right, _ = features(a.x, b.x, view)
        return {"raw": kernels(left, right, "linear")}

    for train, held in inner_splits(fit, "donor"):
        a, b = fit.take(train), fit.take(held)
        for view in scores:
            current = bank(a, b, view)
            fold_scores = []
            for k in range(len(options)):
                values = forecast(current, options, np.full(y.shape[1], k), y[train], a.donor)
                value = available_mean(target_rhos(y[held], values, b.donor, b.study, minimum=4))
                fold_scores.append(None if not np.isfinite(value) else float(value))
            scores[view].append(fold_scores)
    choices = [(round(float(np.mean(cells)), 12), view == "log", -k, view) for view, by_fold in scores.items()
               for k, cells in enumerate(zip(*by_fold, strict=True)) if None not in cells]
    if not choices:
        raise ValueError("No CMUH Ridge candidate has score support in all inner folds")
    _, _, index, view = max(choices)
    k = -index
    values = forecast(bank(fit, test, view), options, np.full(y.shape[1], k), y, fit.donor)
    return values, {"selected_hyperparams": {"view": view, "alpha": PENALTIES[k]},
                    "inner_cv_scores": scores, "trainable_params": None}


def fit_models(fit, y, test, registry, note):
    ridge, ridge_info = fit_ridge(fit, y, test)
    note("Ridge fit")
    cols = sorted(set(match_genes(fit.genes, registry).values()))
    adaptive, adaptive_info = AdaptiveMetaRidge(metabolic_genes=fit.genes[cols]).fit_predict(fit, y, test, strategy="donor")
    note("AdaptiveMetaRidge fit")
    rank, rank_info = fit_predict(fit, y, test, registry=registry, parents=[None] * len(fit.targets),
                                  arms=("ranknet",), strategy="donor", seeds=SEEDS_V2, scale="none",
                                  device="cpu", progress=note)
    deep, deep_info = fit_deepkernel_v2(fit, y, test, registry=registry, strategy="donor", device="cpu", progress=note)
    return ({"ridge": ridge, "adaptive": adaptive["predictions"], "ranknet": rank["ranknet"],
             "deepkernel": deep["deepkernel_metaridge_v2"]},
            {"ridge": ridge_info, "adaptive": adaptive_info, "ranknet": rank_info, "deepkernel": deep_info})


def train(training, design_path, registry, track, outer, out):
    start = perf_counter()
    if out.exists():
        raise FileExistsError(out)
    _, data, tissue, fold = load_design(design_path)
    train_rows, held_rows = roles(data.donor, tissue, fold, track, outer)
    fit, held = data.take(train_rows), data.take(held_rows)
    disjoint(fit, held)
    timing = lambda message: print(f"{track} fold {outer} {perf_counter() - start:.1f}s {message}", flush=True)
    y, fit_labels_sha = training_labels(training, design_path, fit, track, outer)
    keep = support(y, fit.donor, MIN_DONORS)
    if not keep.any():
        raise ValueError("No CMUH target has sufficient fitting support")
    a, b = replace(fit, targets=fit.targets[keep]), replace(held, targets=held.targets[keep])
    forecasts, info = fit_models(a, y[:, keep], b, read_json(registry), timing)
    values = {method: np.full((len(held.sample), len(held.targets)), np.nan) for method in forecasts}
    for method, prediction in forecasts.items():
        values[method][:, keep] = prediction
    seal(out, held, values, {"git_sha": source_sha(), "seed": list(SEEDS_V2), "gpu_model": "CPU",
         "wall_seconds": perf_counter() - start, "query_outcomes_read": 0,
         "inner_cv_scores": {k: v["inner_cv_scores"] for k, v in info.items()},
         "selected_hyperparams": {k: v["selected_hyperparams"] for k, v in info.items()},
         "trainable_params": {k: v["trainable_params"] for k, v in info.items()},
         "design_sha256": file_digest(design_path / "design.json"), "registry_sha256": file_digest(registry),
         "track": track, "outer": outer, "fit_donors": len(np.unique(fit.donor)), "query_donors": len(np.unique(held.donor)),
         "fit_samples_sha256": hashlib.sha256("\n".join(fit.sample).encode()).hexdigest(),
         "fit_labels_sha256": fit_labels_sha, "fit_supported_targets": int(keep.sum())})


def locked_predictions(design_path, training, forecasts, data, tissue, fold):
    """Verify all nine coordinates and receipts before the scoring path reads assays."""
    design_sha = file_digest(design_path / "design.json")
    fit_manifest = read_json(training / "completed.json")
    if fit_manifest["design_sha256"] != design_sha:
        raise ValueError("CMUH fitting-pack manifest differs from the locked design")
    result, receipts = {}, {}
    for track in TRACKS:
        values = {name: np.full((len(data.sample), len(data.targets)), np.nan) for name in METHODS.values()}
        for outer in range(3):
            fit_rows, held = roles(data.donor, tissue, fold, track, outer)
            path = forecasts / track / f"outer-{outer}"
            fit = read_json(path / "fit.json")
            sample_hash = hashlib.sha256("\n".join(data.sample[fit_rows]).encode()).hexdigest()
            label_hash = fit_manifest["fit_packet_sha256"][f"{track}-outer-{outer}.npz"]
            if (fit["design_sha256"], fit["track"], fit["outer"], fit["fit_samples_sha256"],
                    fit["fit_labels_sha256"]) != (design_sha, track, outer, sample_hash, label_hash):
                raise ValueError("CMUH forecast does not belong to the registered design or fitting fold")
            packet = read_sealed(path, data.take(held))
            if (set(packet) != set(METHODS) or any(v.shape != (held.sum(), len(data.targets))
                                                   or np.isinf(v).any() for v in packet.values())):
                raise ValueError("A sealed CMUH fold lacks a valid four-model matrix")
            for key, name in METHODS.items():
                values[name][held] = packet[key]
            receipts[f"{track}/{outer}"] = {"receipt_sha256": file_digest(path / "fit.json"),
                                          "prediction_sha256": fit["predictions_sha256"]}
        result[track] = values
    return result, receipts


def common_columns(y, predictions, fold):
    valid = np.isfinite(y) & np.logical_and.reduce([np.isfinite(v) for v in predictions.values()])
    keep = np.ones(y.shape[1], dtype=bool)
    for outer in range(3):
        block, observed = y[fold == outer], valid[fold == outer]
        keep &= ((observed.sum(0) >= MIN_DONORS)
                 & (np.max(block, axis=0, where=observed, initial=-np.inf)
                    > np.min(block, axis=0, where=observed, initial=np.inf)))
    return keep, valid[:, keep]


def score_endpoint(name, target, donor, fold, y, values):
    if len(donor) != len(set(donor)):
        raise ValueError("Each CMUH scoring endpoint requires one row per donor")
    columns, observed = common_columns(y, values, fold)
    if not columns.any():
        raise ValueError(f"No lipid meets common support in all folds for {name}")
    panel = Panel(name, "CMUH", name, donor, target[columns], np.zeros(columns.sum(), dtype=bool),
                  y[:, columns], {method: prediction[:, columns] for method, prediction in values.items()})
    within, details = fold_scores([(panel, fold)], boot=BOOT, endpoints=("all",))
    raw = evaluate([panel], boot=BOOT, infer_bh=False)["macro"]
    scaled = evaluate([standardize(panel, fold)], boot=BOOT, infer_bh=False)["macro"]
    # One unique target axis across scopes; the within-fold evaluator counts target-fold appearances.
    counts = {"unique_targets": int(columns.sum()), "common_observations": int(observed.sum()),
              "eligible_donors": len(donor), "fold_donors": np.bincount(fold, minlength=3).tolist(),
              "fold_observations": [int(observed[fold == k].sum()) for k in range(3)]}
    rows = {label: [{"track": name, **counts, **r} for r in result] for label, result in
            (("within-fold", within), ("within-fold-studies", details), ("pooled-raw", raw), ("pooled-fold-z", scaled))}
    targets = [{"track": name, "target": str(t), "observations": int(observed[:, k].sum()),
                **{f"outer_{i}_observations": int(observed[fold == i, k].sum()) for i in range(3)}}
               for k, t in enumerate(panel.targets)]
    return rows, counts, targets


def score(inputs, design_path, training, forecasts, out):
    if out.exists():
        raise FileExistsError(out)
    design, data, tissue, fold = load_design(design_path)
    values, receipts = locked_predictions(design_path, training, forecasts, data, tissue, fold)
    y = read_labels(inputs, design, data.sample)
    results = {key: [] for key in ("within-fold", "within-fold-studies", "pooled-raw", "pooled-fold-z")}
    support_rows, endpoints = [], {}

    def collect(name, idx, truth, predictions):
        result, counts, detail = score_endpoint(name, data.targets, data.donor[idx], fold[idx], truth, predictions)
        for key in result:
            results[key].extend(result[key])
        endpoints[name] = counts
        support_rows.extend(detail)
        print(f"{name}: {counts['unique_targets']} targets, {counts['common_observations']} shared cells", flush=True)

    for track, kind in (("A", "TP"), ("B", "NT"), ("C", "TP"), ("C", "NT")):
        idx = tissue == kind
        collect(f"{track}_{kind}", idx, y[idx], {key: val[idx] for key, val in values[track].items()})
    tp, nt = paired_indices(data.donor, tissue, fold)
    for name, exact in (("C_pair_log1p_difference", False), ("C_pair_log2_ratio", True)):
        collect(name, tp, paired_difference(y, tp, nt, exact),
                {key: paired_difference(val, tp, nt, exact) for key, val in values["C"].items()})
    out = new_output(out)
    for name, rows in results.items():
        write_table(out / f"{name}.tsv", rows)
    write_table(out / "shared-target-support.tsv", support_rows)
    write_json(out / "scored.json", {"design_sha256": file_digest(design_path / "design.json"),
               "training_manifest_sha256": file_digest(training / "completed.json"),
               "prediction_receipts": receipts, "endpoints": endpoints, "bootstrap_donor_draws": BOOT,
               "log_target_transform": "natural log1p(pmol); blanks NaN; deposited zeros retained",
               "git_sha": source_sha(), "observed_numeric_cells": int(np.isfinite(y).sum()),
               "deposited_zero_cells": int((y == 0).sum()), "blank_cells": int(np.isnan(y).sum())})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, paths in (("prepare", ("inputs",)), ("partition-labels", ("inputs", "design-path")),
                        ("train", ("training", "design-path", "registry")),
                        ("score", ("inputs", "design-path", "training", "forecasts"))):
        command = commands.add_parser(name)
        for path in ("out", *paths):
            command.add_argument(f"--{path}", type=Path, required=True)
        if name == "train":
            command.add_argument("--track", choices=TRACKS, required=True)
            command.add_argument("--outer", type=int, choices=range(3), required=True)
    args = vars(parser.parse_args())
    command = args.pop("command")
    torch.set_num_threads(1)
    with threadpool_limits(1):
        {"prepare": prepare, "partition-labels": partition_labels, "train": train, "score": score}[command](**args)


if __name__ == "__main__":
    main()
