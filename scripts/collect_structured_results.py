"""Export the public, aggregate result bundle and learning curves."""
import argparse
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main(run, output):
    output.mkdir(parents=True, exist_ok=True)
    manifests = {label: json.loads((run / label / "run.json").read_text())
                 for label in ("cptac", "tcga", "joint", "clinical", "independent")}
    manifests["stage_b"] = json.loads((run / "cptac/stage_b.json").read_text())
    (output / "provenance.json").write_text(json.dumps(manifests, indent=2) + "\n")
    files = {"architecture_trace.json": run / "architecture_trace.json",
             "program_coverage.csv": run / "cptac/program_coverage.csv",
             "student_metrics.csv": run / "cptac/student_metrics.csv",
             "pathway_probes.csv": run / "probe/pathway_probes.csv",
             "outer_attention.csv": run / "probe/outer_attention.csv",
             "clinical_metrics.csv": run / "clinical/metrics.csv",
             "independent_metrics.csv": run / "independent/metrics.csv",
             "clinical_diagnostics.csv": run / "clinical/diagnostics.csv",
             "clinical_path_logits.csv": run / "clinical/path_logits.csv",
             "independent_diagnostics.csv": run / "independent/diagnostics.csv"}
    for dest, source in files.items():
        shutil.copyfile(source, output / dest)
    summary, probes, curves = [], [], []
    for stage in ("tcga", "cptac", "joint"):
        if (run / stage / "interaction_summary.csv").exists():
            summary.append(pd.read_csv(run / stage / "interaction_summary.csv").assign(stage=stage))
            probes.append(pd.read_csv(run / stage / "interaction_probes.csv").assign(stage=stage))
        patterns = ("tcga_*.csv",) if stage == "tcga" else ("interaction_*.csv", "teacher_*.csv", "student_*.csv")
        for pattern in patterns:
            for path in sorted((run / stage).glob(pattern)):
                table = pd.read_csv(path)
                if "epoch" in table:
                    curves.append(table.assign(stage=stage, model=path.stem))
    pd.concat(summary).to_csv(output / "interaction_summary.csv", index=False)
    pd.concat(probes).to_csv(output / "interaction_probes.csv", index=False)
    traces = pd.concat(curves, ignore_index=True)
    traces.to_csv(output / "optimization_curves.csv", index=False)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    exclusions = {"interaction_reactome_only", "interaction_no_protein"}
    for ax, stage, title in zip(axes, ("tcga", "cptac", "joint"),
                                ("TCGA RNA", "CPTAC", "TCGA → CPTAC"), strict=True):
        selected = traces[(traces.stage == stage) & traces.model.str.startswith(("interaction_", "tcga_"))]
        for name, table in selected.groupby("model"):
            if name not in exclusions:
                label = name.removeprefix("tcga_").removeprefix("interaction_").replace("_", " ")
                ax.plot(table.epoch, table.validation, label=label)
        ax.set(xlabel="Epoch", title=title)
        ax.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel("Development Smooth L1 objective")
    fig.savefig(output / "interaction_learning.png", dpi=180)
    plt.close(fig)
    clinical = pd.read_csv(run / "clinical/metrics.csv")
    clinical.groupby(["protocol", "model"])[["auroc", "auprc_average_precision"]].mean().to_csv(
        output / "clinical_macro.csv")
    pathways = pd.read_csv(run / "probe/pathway_probes.csv")
    patterns = set(pathways.loc[pathways.model.eq("cptac_reactome_only"), "pathway"])
    pathways.assign(panel=pathways.pathway.map(lambda p: "reactome" if p in patterns else "curated_program")).groupby(
        ["model", "panel"])["spearman"].agg(["mean", "count"]).to_csv(output / "pathway_probe_summary.csv")
    for section in ("clinical", "independent"):
        t = pd.read_csv(run / section / "curves.csv")
        # Retain selected epochs for the historical head, plus aggregate terminal traces.
        selected = t[t["is_best"].eq(True)]
        selected.to_csv(output / f"{section}_legacy_selected.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    main(args.runs, args.output)
