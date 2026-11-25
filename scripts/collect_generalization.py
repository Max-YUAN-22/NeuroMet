"""Export aggregate metrics, provenance and diagnostics from completed local runs."""

import argparse
import json
from pathlib import Path

import pandas as pd


def read_metrics(path):
    table = pd.read_csv(path)
    private = {"patient", "patient_id", "sample", "sample_id", "uuid", "exposed_patient_ids"}
    if private & set(table.columns):
        raise ValueError(f"Patient-level table is outside the report export contract: {path.name}")
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--primary-directory", default="clinical")
    parser.add_argument("--sensitivity-directory", default="clinical_six")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {"protein": {}, "clinical": {}}
    scores, deltas, pathways, optimization = [], [], [], []
    for cancer in ("pdac", "gbm"):
        folder = args.runs / cancer
        protein = folder / "protein"
        manifest["protein"][cancer] = {
            "foundation": json.loads((folder / "foundation/run.json").read_text()),
            "protein": json.loads((protein / "run.json").read_text()),
            "students": {p.parent.name: json.loads(p.read_text()) for p in sorted(protein.glob("*/checkpoint.json"))},
        }
        scores.append(read_metrics(protein / "summary.csv"))
        deltas.append(read_metrics(protein / "paired_deltas.csv"))
        pathways.append(read_metrics(protein / "pathway_metrics.csv").assign(cancer=cancer.upper()))
        for path in sorted(protein.glob("*/curve.csv")):
            table = read_metrics(path)
            for phase, trace in table.groupby("phase"):
                selected = trace[trace["is_best"]].iloc[0]
                optimization.append({"cancer": cancer.upper(), "run": path.parent.name, "phase": phase,
                                     "selected_epoch": int(selected["epoch"]), "epochs": len(trace),
                                     "selected_development_loss": selected["validation"], "updates": int(trace["updates"].sum()),
                                     "seconds_total": trace["seconds"].sum(), "median_epoch_seconds": trace["seconds"].median()})
    for name, table in [("protein_summary", pd.concat(scores)), ("protein_paired_deltas", pd.concat(deltas)),
                        ("protein_pathways", pd.concat(pathways)), ("protein_optimization", pd.DataFrame(optimization))]:
        table.to_csv(args.output / f"{name}.csv", index=False)
    for protocol, directory in (("clinical", args.primary_directory), ("clinical_six", args.sensitivity_directory)):
        source = args.runs / directory
        report = json.loads((source / "run.json").read_text())
        report["tide_reference"] = json.loads((source / "tide_reference.json").read_text())
        manifest["clinical"][protocol] = report
        bench = read_metrics(source / "benchmark.csv")
        fixed = bench["model"].isin(["official_compass_loco", "tide_fixed_reference"])
        detailed = bench.loc[~fixed]
        detailed.to_csv(args.output / f"{protocol}_benchmark.csv", index=False)
        bench.loc[fixed].to_csv(args.output / f"{protocol}_published_references.csv", index=False)
        fields = ["auroc", "auprc_average_precision"]
        detailed.groupby("model")[fields].mean().to_csv(args.output / f"{protocol}_macro.csv")
        learning = read_metrics(source / "learning_curve.csv")
        learning.loc[learning["is_best"]].to_csv(args.output / f"{protocol}_selected_updates.csv", index=False)
        for name in ("feature_utilization", "linear_selection", "logit_diagnostics"):
            read_metrics(source / f"{name}.csv").to_csv(args.output / f"{protocol}_{name}.csv", index=False)
    (args.output / "provenance.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
