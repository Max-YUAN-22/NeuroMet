"""Freeze auxiliary-supervision ablations and summarize matched development scores."""
import argparse
import json
from pathlib import Path

import numpy as np

from data_pipeline.download import file_digest
from metacompass.v71_data import json_write
from metacompass.v8_train import Study


METABOLISM = {"abundance", "lipid"}
ALL = METABOLISM | {"protein", "phosphosite", "rppa", "dependency", "drug"}
ARMS = {
    "A": METABOLISM,
    "B": METABOLISM | {"protein"},
    "C": METABOLISM | {"protein", "phosphosite"},
    "D": METABOLISM | {"rppa"},
    "E": ALL,
    "F": ALL,
}


def freeze(release, out, seed=3019, targets=12, max_genes=3500):
    split = release / "prepared/split.npz"
    study = Study(release / "prepared", None, seed, targets, added=release / "assays",
                  max_genes=max_genes, split="inner", separate_assays=True)
    panels = {p.label: p.task for p in study.slices}
    evaluation = {p.label for p in study.slices if len(p.dev) >= 4}
    common = sorted(p for p in evaluation if panels[p] in METABOLISM)
    if {panels[p] for p in common} != METABOLISM:
        raise ValueError("Both metabolites and lipids need fitting and donor-disjoint development support")
    out.mkdir(parents=True, exist_ok=True)
    result = {"prepared_manifest_sha256": study.prepared.digest, "donor_split_sha256": file_digest(split),
              "evaluation_seed": seed, "evaluation_targets": targets, "gene_limit": max_genes,
              "metabolism_development_panels": common, "selection_weights":{"abundance":.7, "lipid":.3},
              "task_by_panel": panels, "overall_development_panels": sorted(evaluation), "profiles_no_assay_joins": study.unavailable_panels,
              "arms": {}}
    for arm, include in ARMS.items():
        train = sorted(p for p in panels if panels[p] in include)
        dev = sorted(set(train) & evaluation)
        if not set(common) <= set(dev):
            raise ValueError("A comparison model is missing agreed metabolic evaluation panels")
        json_write(out / f"{arm}-train.json", train)
        json_write(out / f"{arm}-dev.json", dev)
        result["arms"][arm] = {"train_panels": len(train), "development_panels": len(dev),
                                "perturbation_initialization": arm == "F"}
    json_write(out / "contract.json", result)
    return result


def summarize(contract, runs, destination, pilot=False):
    frozen = json.loads(contract.read_text())
    domains = frozen["task_by_panel"]
    fixed_metabolism = set(frozen["metabolism_development_panels"])
    fixed_all = set(frozen["overall_development_panels"])
    summary = {}
    for arm in ARMS:
        path = runs / arm / "learning.json"
        if not path.exists():
            raise FileNotFoundError(path)
        result = json.loads(path.read_text())
        if (result["split"] != "inner" or result["split_manifest"] != frozen["prepared_manifest_sha256"]
                or result.get("selection_metric") != "metabolism"):
            raise ValueError(f"{arm} deviated from the frozen v1.2 development contract")
        rows = [e for e in result["student"] if e["selection_scores"]["metabolism"] is not None]
        step = max(rows, key=lambda e: e["selection_scores"]["metabolism"])
        panel_scores = {}
        for name, value in step["validation"].items():
            candidate = value.get("seen", {}).get("combined" if result["mode"] == "jepa" else "gene", {})
            panel_scores[name] = candidate.get("rho")
        if not fixed_metabolism <= set(panel_scores):
            raise ValueError(f"{arm} is missing agreed metabolic development panels")
        summary[arm] = {"updates": rows[-1]["step"], "selected_step": step["step"], "selection": step["selection_scores"],
                        "overall_comparable": fixed_all == set(panel_scores), "panel_scores": panel_scores,
                        "task_by_panel": {p: domains[p] for p in panel_scores},
                        "profiles_processed_by_task": step.get("task_profiles", {}),
                        "observed_labels_by_task": step.get("task_labels", {}),
                        "gpu_hours": step.get("gpu_hours"), "seed": result["seed"],
                        "upstream": result["upstream"]}
    views = {}
    for metric in ("metabolite", "lipid", "metabolism", "overall"):
        candidates = [(arm, d["selection"][metric]) for arm, d in summary.items()
                      if (metric != "overall" or d["overall_comparable"]) and d["selection"][metric] is not None]
        views[metric] = sorted(candidates, key=lambda d: -d[1])
    if len({d["updates"] for d in summary.values()}) != 1:
        raise ValueError("Requested compute-matched runs completed unequal optimizer-update budgets")
    output = {"role": "engineering_pilot" if pilot else "fixed_development_ablation",
              "data": frozen["prepared_manifest_sha256"], "leaderboards": views, "arms": summary,
              "ranking_scope": "Retained development donors; indexed checkpoints at metabolism selection."}
    json_write(destination, output)
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("--release", type=Path, required=True)
    f.add_argument("--out", type=Path, required=True)
    f.add_argument("--seed", type=int, default=3019)
    f.add_argument("--targets", type=int, default=12)
    f.add_argument("--max-genes", type=int, default=3500)
    s = sub.add_parser("summarize")
    for name in ("contract", "runs", "destination"):
        s.add_argument(f"--{name}", type=Path, required=True)
    s.add_argument("--pilot", action="store_true")
    args = vars(p.parse_args())
    command = args.pop("command")
    (freeze if command == "freeze" else summarize)(**args)


if __name__ == "__main__":
    main()
