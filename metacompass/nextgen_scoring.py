"""Independently verify frozen forecasts, then score authorized benchmarks."""
import argparse
from collections import defaultdict
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

from course_benchmark.inputs import CLASSICAL, NEURAL, RENAL_FIELDS, check_axes, gaze, neural_forecasts, read_npz
from course_benchmark.metrics import Panel, collapse_donors, evaluate
from course_benchmark.run import write_table
from metacompass.metabolic_gaze_final import STUDIES as GAZE_STUDIES
from metacompass.metabolic_published_compare import aligned
from metacompass.metabolic_unitedmet_native import RENAL, SCOPES, cohort_packets, reference_ranks
from metacompass.nextgen_benchmark import V12Inputs, renal_aliases, renal_assay, renal_roles, selected_assay
from metacompass.nextgen_data import new_output, read_sealed

BOOTSTRAP = 2000
ADAPTIVE = {"inductive": "AdaptiveMetaRidge inductive", "quantile": "AdaptiveMetaRidge quantile"}
METHODS = {
    "predictions": "AdaptiveMetaRidge",
    "ranknet": "RankNet",
    "ranknet_5seed": "RankNet (5-seed)",
    "deepkernel_metaridge_v2": "DeepKernel-MetaRidge v2",
    "deepkernel_metaridge_v2_raw": "DeepKernel-MetaRidge v2 raw",
    "ranknet_ridge": "RankNet-RidgeReadout",
    "deepkernel_metaridge": "DeepKernel-MetaRidge",
    "adaptive_flux": "AdaptiveMetaRidge flux",
    "fluxrank": "FluxRankNet",
    "unsigned": "Unsigned-FluxRankNet",
    "residual": "Ridge + Residual-FluxRankNet",
    "huber": "FluxRankNet Huber",
    "no_coral": "FluxRankNet no CORAL",
    "pairwise": "FluxRankNet pairwise",
    "all_genes": "FluxRankNet all genes",
    "mettoken_kernel": "BulkFormer MetToken kernel",
    "bulkformer_global_kernel": "BulkFormer global kernel",
    "mettoken_frozen": "BulkFormer MetToken frozen",
    "mettoken_lora": "BulkFormer MetToken LoRA",
}
EXTRA_PAIRS = (*((name, "MetaRidge") for name in ADAPTIVE.values()),
                ("AdaptiveMetaRidge quantile", "AdaptiveMetaRidge inductive"), ("FluxRankNet", "RankNet"),
               ("FluxRankNet", "Unsigned-FluxRankNet"), ("FluxRankNet", "FluxRankNet Huber"),
               ("FluxRankNet", "FluxRankNet no CORAL"), ("DeepKernel-MetaRidge v2", "DeepKernel-MetaRidge"),
               ("DeepKernel-MetaRidge v2", "DeepKernel-MetaRidge v2 raw"), ("DeepKernel-MetaRidge", "RankNet-RidgeReadout"),
               ("RankNet (5-seed)", "RankNet"),
               *((method, baseline) for method in ("RankNet", "RankNet-RidgeReadout", "DeepKernel-MetaRidge",
                                                    "AdaptiveMetaRidge inductive", "RankNet (5-seed)", "DeepKernel-MetaRidge v2",
                                                    "DeepKernel-MetaRidge v2 raw")
                 for baseline in ("MetaRidge-BulkFormer", "ProgramHub Direct")))


def forecasts(roots, relative, query):
    values = {}
    for root in roots:
        path = root / relative
        for field, data in read_sealed(path, query).items():
            if field not in METHODS:
                continue
            name = METHODS[field]
            if field == "predictions":
                fit = json.loads((path / "fit.json").read_text())
                alignment = fit["selected_hyperparams"].get("alignment")
                if alignment not in ADAPTIVE:
                    raise ValueError("Adaptive forecast lacks a recognized alignment receipt")
                name = ADAPTIVE[alignment]
            if name in values:
                raise ValueError(f"Multiple forecasts for {name} in one scoring lane")
            if data.shape != (len(query.sample), len(query.targets)) or np.isinf(data).any():
                raise ValueError("Unexpected shape or infinity in a sealed forecast")
            values[name] = data
    if not values:
        raise ValueError("The sealed files contain no recognized next-generation forecasts")
    return values


def renal_panels(args):
    assets = args.artifacts / "paper-native-final"
    packets = cohort_packets(args.inputs)
    plans = {(scope, study): renal_roles(packets, study, scope) for scope in SCOPES for study in RENAL}
    sealed = {(scope, study): forecasts(args.forecast, Path(scope) / study, query)
              for (scope, study), (_, query) in plans.items()}
    prior = json.loads(args.target_map.read_text())
    if prior["target_axis"] != next(iter(packets.values()))["target_axis"].tolist():
        raise ValueError("Renal chemistry and forecast target axes differ")
    parents = np.asarray([r["parent"] or "" for r in prior["targets"]])
    verified = parents != ""
    # No assay or GAZE assessment values enter the process until all eight
    # scope/rotation forecasts have passed their fingerprint and axis checks.
    source, aliases = renal_aliases(args.author_map)
    raw = {s: renal_assay(args.assays / f"matched_Harmonized_{suffix}.csv", packets[s], aliases[s],
                          np.ones(len(packets[s]["sample"]), bool)) for s, suffix in RENAL.items()}
    lanes = defaultdict(list)
    comparators = ("Ridge", "MetaRidge", "UnitedMet")
    for (scope, study), (rows, query) in plans.items():
        packet = packets[study]
        saved = read_npz(assets / "actual-run" / "predictions" / scope / study / "predictions.npz")
        check_axes(saved, sample=query.sample, targets=query.targets, donor=packet["donor"][rows[study]])
        predictions = {name: saved[RENAL_FIELDS[name]] for name in comparators} | sealed[scope, study]
        actual = reference_ranks(raw[study][rows[study]])
        donor = query.donor if scope == "strict_donor" else query.sample
        panel = Panel(study, study, "metabolite", donor, query.targets, verified & (study in GAZE_STUDIES),
                      actual, predictions, bootstrap_donors=query.donor if scope == "paper_specimen" else None)
        lanes[f"renal_{scope}"].append(collapse_donors(panel) if scope == "strict_donor" else panel)

    if args.gaze_release:
        views, _ = gaze(args.artifacts, args.gaze_release, args.registry, raw, packets, source, parents)
        for mode in ("cohort", "cohort_plus_targets"):
            for panel in views[mode]:
                study = panel.study
                for scope in SCOPES:
                    _, query = plans[scope, study]
                    index = {sample: i for i, sample in enumerate(query.sample)}
                    retain = np.array([key in index for key in panel.donors])
                    take = [index[key] for key in panel.donors[retain]]
                    columns = {target: i for i, target in enumerate(query.targets)}
                    targets = [columns[t] for t in panel.targets]
                    values = {name: pred[np.ix_(take, targets)] for name, pred in sealed[scope, study].items()}
                    if scope == "strict_donor":
                        archived = read_npz(assets / "actual-run" / "predictions" / scope / study / "predictions.npz")
                        check_axes(archived, sample=query.sample, targets=query.targets, donor=query.donor)
                        values.update({name: archived[RENAL_FIELDS[name]][np.ix_(take, targets)] for name in comparators})
                    preds = {m: matrix[retain] for m, matrix in panel.predictions.items()} | values
                    result = replace(panel, donors=query.donor[take] if scope == "strict_donor" else query.sample[take],
                                     values=panel.values[retain], predictions=preds,
                                     bootstrap_donors=query.donor[take] if scope == "paper_specimen" else None)
                    if scope == "strict_donor":
                        result = collapse_donors(result)
                    lanes[f"gaze_{mode}_{scope}"].append(result)
    return lanes


def _oof(parts, allowed, width):
    coverage = np.zeros(len(allowed), dtype=int)
    values = {m: np.full((len(allowed), width), np.nan) for m in parts[0][1]}
    for mask, data in parts:
        if values.keys() != data.keys():
            raise ValueError("Out-of-fold forecast methods differ")
        coverage += mask
        for key, pred in data.items():
            values[key][mask] = pred
    if not np.array_equal(coverage, allowed):
        raise ValueError("Each eligible observation must have exactly one outer forecast")
    return {key: value[allowed] for key, value in values.items()}


def v12_panels(args, data=None):
    if data is None:
        data = V12Inputs.open(args.release, args.scope, args.target_map)
    prepared = {}
    for name in data.contract["metabolism_development_panels"]:
        path, rows, targets = data.panel(name)
        parts = []
        for outer in range(3):
            _, mask = data.fit_role(rows, outer)
            query = data.profile(name, rows[mask], targets)
            parts.append((mask, forecasts(args.forecast, Path(f"outer-{outer}") / name, query)))
        allowed = data.allowed[rows]
        prepared[name] = (path, rows, targets, allowed, _oof(parts, allowed, len(targets)))
    panels = []
    for name, (path, rows, targets, allowed, predictions) in prepared.items():
        labels = selected_assay(path, allowed, targets)
        profile = data.profile(name, rows[allowed], targets)
        coordinates = SimpleNamespace(name=name, fit_donors=profile.donor, y_fit=labels, fit_rows=rows[allowed], targets=targets)
        for baseline in ("Ridge", "MetaRidge"):
            folder, field = CLASSICAL[baseline]
            label = "MetaRidge-BulkFormer" if baseline == "MetaRidge" else baseline
            prediction_path = args.artifacts / folder / f"{name}.npz"
            predictions[label] = aligned(prediction_path, coordinates, field)
            with np.load(prediction_path, allow_pickle=False) as saved:
                if "fold" in saved:
                    check_axes(saved, fold=np.stack(data.folds)[:, rows[allowed]].argmax(0))
        if getattr(args, "programhub_direct", False):
            folder, regime, field, seeds = NEURAL["ProgramHub Direct"]
            predictions["ProgramHub Direct"] = neural_forecasts(
                args.artifacts / folder, coordinates, data.folds, regime, field, seeds,
            )
        endpoint = "lipid" if data.contract["task_by_panel"][name] == "lipid" else "metabolite"
        panels.append(Panel(name, profile.study[0], endpoint, profile.donor, profile.targets,
                            np.asarray([r["strict_endpoint"] for r in data.mapping[name]]), labels, predictions))
    return {"v12_oof": panels}


def report(lanes, out):
    out = new_output(out)
    summaries = defaultdict(list)
    for lane, panels in lanes.items():
        results = evaluate(panels, boot=BOOTSTRAP, extra_pairs=EXTRA_PAIRS)
        for name, rows in results.items():
            summaries[name].extend({"lane": lane, **r} for r in rows)
    for key, filename in (("macro", "macro.tsv"), ("studies", "studies.tsv"), ("targets", "targets.tsv.gz")):
        write_table(out / filename, summaries[key])
    omitted = {"mean_rho", "median_rho", "positive_bh_fraction", "studies"}
    against_ridge = [{"reference": "Ridge", **{k: v for k, v in r.items() if k not in omitted}}
                     for r in summaries["studies"] + summaries["macro"] if r["method"] != "Ridge"]
    write_table(out / "pairs.tsv", against_ridge + summaries["contrasts"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="benchmark", required=True)
    renal = sub.add_parser("renal")
    for key in ("inputs", "assays", "author-map", "registry"):
        renal.add_argument(f"--{key}", type=Path, required=True)
    renal.add_argument("--gaze-release", type=Path)
    v12 = sub.add_parser("v12")
    v12.add_argument("--programhub-direct", action="store_true", help="Add the frozen ProgramHub Direct comparator")
    for key in ("release", "scope"):
        v12.add_argument(f"--{key}", type=Path, required=True)
    for cmd in (renal, v12):
        for key in ("artifacts", "target-map", "out"):
            cmd.add_argument(f"--{key}", type=Path, required=True)
        cmd.add_argument("--forecast", action="append", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    with threadpool_limits(4):
        report((renal_panels if args.benchmark == "renal" else v12_panels)(args), args.out)


if __name__ == "__main__":
    main()
