"""Compare sealed v1.2 forecasts on symmetric pooled and within-fold scales."""

import argparse
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from course_benchmark.metrics import evaluate, panel_result
from course_benchmark.run import write_table
from metacompass.metabolic_program_compare import donor_draws
from metacompass.nextgen_benchmark import V12Inputs
from metacompass.nextgen_data import new_output
from metacompass.nextgen_scoring import BOOTSTRAP, v12_panels

METHODS = ("Ridge", "MetaRidge-BulkFormer", "ProgramHub Direct", "RankNet (5-seed)", "DeepKernel-MetaRidge v2 raw")


def standardize(panel, fold):
    result = {name: np.full(panel.values.shape, np.nan) for name in panel.predictions}
    valid = np.logical_and.reduce([np.isfinite(a) for a in panel.predictions.values()])
    for k in np.unique(fold):
        keep = fold == k
        seen = valid[keep]
        counts = seen.sum(0).clip(1)
        for name, prediction in panel.predictions.items():
            block = prediction[keep]
            values = np.where(seen, block, 0.)
            centered = np.where(seen, values - values.sum(0) / counts, 0.)
            scale = np.sqrt(np.square(centered).sum(0) / counts)
            varies = (np.max(block, axis=0, where=seen, initial=-np.inf)
                      > np.min(block, axis=0, where=seen, initial=np.inf))
            scaled = np.divide(centered, scale, out=np.zeros_like(centered), where=varies & (scale > 0))
            result[name][keep] = np.where(seen, scaled, np.nan)
    return replace(panel, predictions=result)


def fold_scores(panels, boot=BOOTSTRAP, endpoints=("all", "verified")):
    # Draw donors once per study; use the same weights across all panels,
    # folds, and models before aggregating each paired replicate.
    draws, _ = donor_draws({p.name: p.donors for p, _ in panels},
                          {p.name: p.study for p, _ in panels}, boot, 3019)
    fold_rows, macro = [], []
    for endpoint in endpoints:
        points, effects = defaultdict(list), defaultdict(list)
        for panel, fold in panels:
            for k in np.unique(fold):
                held = fold == k
                part = replace(panel, donors=panel.donors[held], values=panel.values[held],
                               predictions={m: v[held] for m, v in panel.predictions.items()})
                rows, delta = panel_result(part, draws[panel.name][:, held], reference="Ridge",
                                           chemically_verified=endpoint == "verified", infer_bh=False)
                for row in rows:
                    points[k, panel.task, panel.study, row["method"]].append(row)
                count = len(rows) // len(panel.predictions)
                for method, samples in delta.items():
                    effects[k, panel.task, panel.study, method].append((samples, count))
        folds, fold_boot = defaultdict(list), defaultdict(list)
        for (k, task, study, method), rows in points.items():
            counts = effects[k, task, study, method]
            samples = np.average([a for a, _ in counts], weights=[n for _, n in counts], axis=0)
            rho = np.mean([a["rho"] for a in rows])
            ridge = np.mean([a["rho"] for a in points[k, task, study, "Ridge"]])
            record = {"endpoint": endpoint, "outer": int(k), "task": task, "study": study, "method": method,
                      "mean_rho": rho, "paired_delta": rho - ridge, "paired_ci95": np.quantile(samples, [.025, .975]),
                      "targets": len(rows), "observations": sum(a["n"] for a in rows)}
            fold_rows.append(record)
            folds[task, method, k].append(record)
            fold_boot[task, method, k].append(samples)
        groups, group_boot = defaultdict(list), defaultdict(list)
        for (task, method, k), rows in folds.items():
            groups[task, method].append((np.mean([r["mean_rho"] for r in rows]),
                                         np.mean([r["paired_delta"] for r in rows]),
                                         sum(r["targets"] for r in rows), sum(r["observations"] for r in rows)))
            group_boot[task, method].append(np.mean(fold_boot[task, method, k], axis=0))
        for (task, method), rows in groups.items():
            if len(rows) != 3:
                raise ValueError(f"Expected support in all three folds for {task} {endpoint}")
            rho, delta, targets, observations = np.asarray(rows).T
            interval = np.quantile(np.mean(group_boot[task, method], axis=0), [.025, .975])
            macro.append({"endpoint": endpoint, "task": task, "method": method, "folds": len(rows),
                          "targets": int(targets.sum()), "observations": int(observations.sum()),
                          "mean_rho": rho.mean(), "paired_delta": delta.mean(), "paired_ci95": interval})
    return macro, fold_rows


def run(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    data = V12Inputs.open(args.release, args.scope, args.target_map)
    args.programhub_direct = True
    saved = v12_panels(args, data)["v12_oof"]
    panels = []
    for panel in saved:
        _, rows, _ = data.panel(panel.name)
        held = rows[data.allowed[rows]]
        membership = np.stack(data.folds)[:, held]
        if (membership.shape != (3, len(panel.donors)) or not (membership.sum(0) == 1).all()
                or len(set(zip(panel.donors, membership.argmax(0), strict=True))) != len(set(panel.donors))):
            raise ValueError(f"Nonexclusive outer donor membership for {panel.name}")
        panels.append((replace(panel, predictions={m: panel.predictions[m] for m in METHODS}), membership.argmax(0)))
    raw = evaluate([p for p, _ in panels], boot=BOOTSTRAP, infer_bh=False)
    z = evaluate([standardize(p, fold) for p, fold in panels], boot=BOOTSTRAP, infer_bh=False)
    within, details = fold_scores(panels)
    out = new_output(args.out)
    for name, rows in (("pooled-raw", raw["macro"]), ("pooled-fold-z", z["macro"]),
                       ("within-fold", within), ("within-fold-studies", details),
                       ("pooled-raw-studies", raw["studies"]), ("pooled-fold-z-studies", z["studies"])):
        write_table(out / (name + ".tsv"), [{"reference": "Ridge", **r} for r in rows])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("release", "scope", "target-map", "artifacts", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--forecast", required=True, type=Path, action="append")
    with threadpool_limits(2):
        run(parser.parse_args())


if __name__ == "__main__":
    main()
