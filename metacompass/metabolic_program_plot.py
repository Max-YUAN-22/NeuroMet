"""Plot paired development probe deltas and observed GPU learning curves."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def json_data(path):
    return json.loads(path.read_text())


def plot_baselines(root):
    names = ("Ridge wide", "RRR", "Output shrinkage", "MetaRidge", "Low-rank residual",
             "Fit-selected portfolio")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True, layout="constrained")
    for axis, directory, title in zip(axes, ("fast", "fast-monitor"),
                                      ("Historical development", "Fit-internal donor monitor"), strict=True):
        results = json_data(root / directory / "summary.json")["macros"]
        for index, name in enumerate(names):
            row = results[name]
            low, high = row["metabolism_delta_ci95"]
            delta = row["delta_vs_ridge"]
            axis.plot([low, high], [index, index], color="#738695", lw=1.5)
            axis.scatter(delta, index, zorder=3, color="#003F5C" if delta >= 0 else "#A7463A")
        axis.axvline(0, color="#42484B", lw=1., linestyle="--")
        axis.set(title=title, xlabel="Paired difference in M vs. Raw RNA Ridge",
                 yticks=np.arange(len(names)), yticklabels=names)
        axis.grid(axis="x", color="#E3E7E8")
    axes[0].invert_yaxis()
    fig.savefig(root / "baseline_deltas.png", dpi=195)
    plt.close(fig)


def plot_training(root):
    runs = root / "sicc/runs"
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
    palette = {"programhub": "#127276", "omniple": "#9A4C16"}
    base = json_data(root / "fast-monitor/summary.json")["macros"]["Ridge"]
    for architecture, color in palette.items():
        run = runs / f"{architecture}-metabolic-program-full-3019-full"
        p0 = run / "pretrain/learning.json"
        if not p0.is_file():
            continue
        pretraining = json_data(p0)["history"]
        axes[0, 0].plot([x["step"] for x in pretraining], [x["monitor"]["rna_huber"] for x in pretraining],
                        label=architecture, color=color)
        for regime, dash in (("met", "-"), ("multi", "--")):
            path = run / regime / "posttrain/learning.json"
            if not path.is_file():
                continue
            trace = json_data(path)["history"]
            label = f"{architecture} / {regime}"
            elapsed = [x["seconds_cumulative"] for x in trace]
            exposure = [sum(x["exposure"].get(k, {"labels": 0})["labels"] for k in ("abundance", "lipid"))
                        / 1e6 for x in trace]
            for ax, endpoint in ((axes[0, 1], "metabolite"), (axes[0, 2], "lipid"),
                                 (axes[1, 0], "metabolism")):
                ax.plot(exposure, [x["monitor"]["selection"][endpoint] for x in trace], dash,
                        label=label, color=color, marker=".")
            axes[1, 1].plot(elapsed, [x["monitor"]["selection"]["metabolism"] for x in trace],
                            dash, color=color, marker=".")
            axes[1, 2].plot([x["step"] for x in trace], [x["train_huber"] for x in trace],
                            dash, color=color, marker=".")
    for ax, endpoint in ((axes[0, 1], "metabolite"), (axes[0, 2], "lipid"),
                         (axes[1, 0], "metabolism"), (axes[1, 1], "metabolism")):
        ax.axhline(base[endpoint], color="#53575A", lw=1, ls=":", label="Raw RNA Ridge")
    titles = ("Masked RNA monitor Huber", "Metabolite Spearman", "Lipid Spearman",
              "Metabolic M by exposure", "Metabolic M by training time", "Training Huber by update")
    labels = ("Optimizer updates", "Observed labels (millions)", "Observed labels (millions)",
              "Observed labels (millions)", "Recorded stage seconds", "Optimizer updates")
    for ax, title, label in zip(axes.ravel(), titles, labels, strict=True):
        ax.set(title=title, xlabel=label)
        ax.grid(alpha=.28)
    axes[1, 0].legend(loc="best", fontsize=8, frameon=False)
    fig.savefig(root / "v100_learning_curves.png", dpi=195)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact_root", type=Path)
    args = parser.parse_args()
    plot_baselines(args.artifact_root)
    plot_training(args.artifact_root)
