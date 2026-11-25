"""Plot the development selection and prespecified external full-panel comparison."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main():
    report = Path("docs/metabolic-v6-results")
    settings = json.loads((report / "selection.json").read_text())
    primary, baseline = settings["primary_model"], settings["primary_baseline"]
    frame = pd.read_csv(report / "confirmation.csv")
    dev = frame[frame.seed.eq("ensemble")].groupby(["mode", "epoch"]).full.mean()
    scores = pd.read_csv(report / "study_scores.csv")
    intervals = pd.read_csv(report / "intervals.csv")
    studies = ["COAD", "HCC", "HurthleCC", "OV", "PDAC", "ccRCC1", "GBM"]
    teal, gray, blue = "#096961", "#797575", "#416892"
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelcolor": "#263431", "svg.fonttype": "none", "svg.hashsalt": "metacompass-v6"})
    fig, (a,b,c) = plt.subplots(1, 3, figsize=(12.8, 3.8), layout="constrained",
                                 gridspec_kw={"width_ratios": [1.05, 1.18, 1]})
    for mode, group in dev.groupby(level=0):
        label = {"joint-gem":"Joint model", "pre-joint-gem":"Pretrained joint model"}.get(mode, mode)
        a.plot(group.index.get_level_values("epoch"), group, "o-", color=teal if mode==primary else blue,
               markersize=3, label=label)
    a.axhline(settings["primary_baseline_development"], color=gray, linestyle="--", label="Transcriptome Ridge")
    a.set(xlabel="Paired-training epoch", ylabel="Mean study-median Spearman")
    a.legend(frameon=False, fontsize=8, loc="lower right")
    a.set_title("A    Development · four studies", loc="left", fontsize=11, fontweight="bold")
    for y, study in enumerate(studies):
        rows = scores[(scores.study==study) & (scores.panel=="full")].set_index("model")
        values = rows.loc[[primary, baseline], "spearman"].to_numpy()
        b.plot(values, [y,y], color="#b9c4c1")
        b.scatter(values[0], y, color=teal, s=30, zorder=3, label="Standalone" if y==0 else None)
        b.scatter(values[1], y, marker="D", color=gray, s=21, zorder=3, label="Transcriptome Ridge" if y==0 else None)
    b.axhline(5.5, color="#c2c9c7", lw=.8)
    b.set_yticks(range(len(studies)), [s if s!="GBM" else "GBM (primary)" for s in studies])
    b.invert_yaxis()
    b.set(xlabel="Median metabolite Spearman")
    b.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(.5,-.16), ncol=2)
    b.set_title("B    Held-study forecasts", loc="left", fontsize=11, fontweight="bold")
    pairs = intervals[(intervals.model==primary) & (intervals.reference==baseline) &
                      (intervals.panel=="full")].set_index("evaluation")
    for y, group in enumerate(["prospective_GBM","historical_six"]):
        row = pairs.loc[group]
        c.plot([row.lo95,row.hi95], [y,y], color=teal, lw=2)
        c.scatter(row.estimate, y, color=teal, s=31)
    c.axvline(0, ls="--", color=gray, lw=.8)
    c.set_yticks([0,1], ["GBM", "Historical six"])
    c.set(ylim=(1.55,-.55), xlabel="Standalone minus Ridge (95% CI)")
    c.set_title("C    Paired differences", loc="left", fontsize=11, fontweight="bold")
    for axis in (a,b,c):
        axis.grid(axis="x", alpha=.15)
        axis.tick_params(length=3)
    fig.savefig(report / "v6_performance.png", dpi=190, bbox_inches="tight")
    svg = report / "v6_performance.svg"
    fig.savefig(svg, dpi=190, bbox_inches="tight", metadata={"Date": None})
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
    plt.close(fig)


if __name__ == "__main__":
    main()
