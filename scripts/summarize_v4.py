"""Publish the aggregate results and a reproducible v4 experiment figure."""
import argparse
import json
from pathlib import Path
from shutil import copyfile

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def export(run, dest):
    dest.mkdir(parents=True, exist_ok=True)
    prefix = {"kernels-locked": "kernels", "adaptation": "readout", "ccle": "ccle", "rna": "rna",
              "paired-transfer": "paired_transfer"}
    names = ("lock.json", "development.csv", "study_summary.csv", "macro.csv", "paired.csv",
             "per_metabolite.csv.gz", "refit_curves.csv", "pretraining.json", "pretraining_curves.csv")
    for subdir, tag in prefix.items():
        for name in names:
            source = run/subdir/name
            if source.is_file():
                copyfile(source, dest/f"{tag}_{name}")

    labels = {
        "rna_ridge": "RNA Ridge", "study_kernel": "Study kernel", "real": "Real",
        "randomized": "Rewired", "generic": "Generic RNA", "rna_only": "RNA only",
        "untrained": "Untrained RNA", "direct_real": "Direct (paired)",
        "shuffled_real": "Direct (shuffled)",
    }
    rows = []
    registries = {
        "kernels": Path("data/v3/processed/metabolite_registry.json"),
        "readout": Path("data/v3/processed/metabolite_registry.json"),
        "ccle": Path("data/v3/converted_extensions/ccle/metabolite_registry.json"),
    }
    for tag, path in registries.items():
        mapped = {a["id"] for a in json.loads(path.read_text()) if a.get("gem_species")}
        frame = pd.read_csv(dest/f"{tag}_per_metabolite.csv.gz")
        frame = frame[(frame.status == "scored") & frame.model.isin(labels)].copy()
        frame["mapped"] = frame.metabolite_id.isin(mapped)
        result = frame.groupby(["held_study", "model", "mapped"]).spearman.agg(["median", "count"])
        rows.append(result.assign(experiment=tag).reset_index())
    pd.concat(rows).to_csv(dest/"mapping_strata.csv", index=False)

    curves = pd.read_csv(dest/"rna_pretraining_curves.csv")
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.1), layout="constrained")
    colors = ["#275D75", "#2B7B69", "#C06A43"]
    for (seed, values), color in zip(curves.groupby("seed"), colors, strict=True):
        axes[0].plot(values.epoch, values.validation_loss, color=color, label=str(seed))
        axes[0].plot(values.epoch, values.train_loss, color=color, ls=":", alpha=.65)
    axes[0].legend(title="Seed", frameon=False)
    axes[0].set(title="RNA denoising", xlabel="Epoch", ylabel="Masked Huber loss")
    axes[0].text(.98, .02, "Validation (solid) and train (dotted)",
                 ha="right", va="bottom", transform=axes[0].transAxes, fontsize=8)

    kernel = pd.read_csv(dest/"kernels_macro.csv", index_col="model").iloc[:, 0]
    readout = pd.read_csv(dest/"readout_macro.csv", index_col="model").iloc[:, 0]
    interval = pd.read_csv(dest/"readout_paired.csv")
    interval = interval[interval.study.eq("macro")]
    ccle = pd.read_csv(dest/"ccle_study_summary.csv", index_col="model")["median"]
    ccle_interval = pd.read_csv(dest/"ccle_paired.csv")
    for ax, title, values, intervals in (
        (axes[1], "UnitedMet retrospective", readout, interval),
        (axes[2], "CCLE Lung (168 donors)", ccle, ccle_interval),
    ):
        subset = intervals[intervals.model.eq("real") & intervals.comparator.isin(
            ["rna_ridge", "randomized", "generic", "rna_only"]
        )]
        for y, rec in enumerate(subset.itertuples()):
            point = values[rec.model] - values[rec.comparator]
            ax.hlines(y, rec.ci_lo, rec.ci_hi, color="#657785", linewidth=1.7)
            ax.scatter(point, y, color=colors[0], zorder=3)
        ax.axvline(0, color="#BBC4CB", lw=1)
        ax.set(title=title, xlabel="Real graph minus comparator (Spearman)")
        ax.set_yticks(np.arange(len(subset)), [labels[v] for v in subset.comparator])
        ax.invert_yaxis()
        ax.set_xlim(-.013, .025)
    for ax in axes:
        ax.spines[["right", "top"]].set_visible(False)
        ax.tick_params(length=0)
    fig.savefig(dest/"training_and_transfer.png", dpi=190)
    plt.close(fig)
    print(f"UnitedMet kernel {kernel['real']:.5f}, readout {readout['real']:.5f}; CCLE {ccle['real']:.5f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("artifacts/metabolic-v4"))
    parser.add_argument("--output", type=Path, default=Path("docs/metabolic-v4-results"))
    args = parser.parse_args()
    export(args.run, args.output)


if __name__ == "__main__":
    main()
