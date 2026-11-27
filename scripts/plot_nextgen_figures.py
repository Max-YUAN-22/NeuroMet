"""Render the four HSCI4012 figures from checksum-locked aggregate TSVs."""

import argparse
import csv
import hashlib
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FormatStrFormatter, MaxNLocator
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "docs/nextgen-upgrade/final-tables"
OUTPUT = ROOT / "artifacts/nextgen/final-figures"
TEAL, OCHRE, GREY = "#096961", "#b76425", "#607583"
INK, MUTED, GRID, TINT = "#172a3a", "#495c63", "#e2e9e7", "#f3f7f6"
RIDGE, DEEP, RANK = "Ridge", "DeepKernel-MetaRidge v2", "RankNet (5-seed)"
ADAPTIVE, PROGRAM = "AdaptiveMetaRidge inductive", "ProgramHub Direct"
TABLE_NAMES = {
    "v12-within-fold", "renal-gaze-macro", "renal-gaze-studies",
    "cmuh-within-fold", "sydney-transfer", "sydney-age-sex",
}
MODELS = {
    RIDGE: (GREY, "s", "Ridge"),
    PROGRAM: ("#8b9aa0", "X", "ProgramHub Direct"),
    RANK: (OCHRE, "D", "RankNet (5 seeds)"),
    DEEP: (TEAL, "o", "DeepKernel-MetaRidge v2"),
    ADAPTIVE: ("#488779", "^", "AdaptiveMetaRidge inductive"),
    "MetaRidge": ("#488779", "^", "MetaRidge"),
    "UnitedMet": (OCHRE, "D", "UnitedMet"),
    "GAZE frozen": ("#8b9aa0", "X", "GAZE frozen"),
}


def read_tables(folder):
    checksums = {}
    for line in (folder / "SHA256SUMS").read_text().splitlines():
        expected, filename = line.split()
        name = Path(filename).stem
        if filename != name + ".tsv" or name in checksums:
            raise ValueError(f"Invalid table name in the checksum manifest: {filename}")
        checksums[name] = expected
    if set(checksums) != TABLE_NAMES:
        raise ValueError("The checksum manifest does not identify the six figure tables")
    tables = {}
    for name, expected in checksums.items():
        path = folder / f"{name}.tsv"
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Figure table checksum mismatch: {name}")
        with path.open(newline="") as handle:
            tables[name] = list(csv.DictReader(handle, delimiter="\t"))
    return tables


def index(rows, *fields):
    result = {tuple(row[k] for k in fields): row for row in rows}
    if len(result) != len(rows):
        raise ValueError(f"Figure rows repeat coordinates {fields}")
    return result


def canvas(size, title, subtitle):
    fig = plt.figure(figsize=size, facecolor="white")
    fig.text(.069, .951, title, ha="left", va="top", size=17, fontweight="bold", color=INK)
    fig.text(.069, .892, subtitle, ha="left", va="top", size=9.25, color=MUTED)
    return fig


def footnote(fig, text):
    fig.text(.069, .056, text, ha="left", va="bottom", size=8, color=MUTED, linespacing=1.45)


def legend(fig, methods):
    handles = [Line2D([], [], color=MODELS[m][0], marker=MODELS[m][1], linestyle="none",
                      markersize=6, label=MODELS[m][2]) for m in methods]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.063, .84),
               ncol=len(methods), frameon=False, handletextpad=.35, columnspacing=1.25)


def heading(ax, title):
    ax.set_title(title, loc="left", fontsize=10, fontweight="bold", pad=11)


def axis(ax, positions, labels, xlabel, limits):
    ax.set_axisbelow(True)
    ax.xaxis.grid(True, color=GRID, lw=.8)
    ax.set_yticks(positions, labels)
    ax.set_ylim(max(positions) + .57, min(positions) - .57)
    ax.set_xlim(*limits)
    ax.set_xlabel(xlabel)
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.tick_params(axis="y", length=0, pad=8)
    ax.tick_params(axis="x", length=3, color="#81918e")
    for spine in ("top", "left", "right"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color("#abb8b5")


def plotted_point(ax, x, y, method, lo=None, hi=None):
    color, marker, _ = MODELS[method]
    if lo is not None and hi is not None and lo != hi:
        ax.hlines(y, lo, hi, color=color, lw=1.18, alpha=.86, zorder=3)
        ax.vlines([lo, hi], y - .035, y + .035, color=color, lw=.95, zorder=3)
    ax.scatter(x, y, s=29, color=color, marker=marker, edgecolors="white", linewidths=.38, zorder=4)


def model_groups(ax, label_rows, methods, effect=False):
    for i, (_, rows) in enumerate(label_rows):
        if i % 2 == 0:
            ax.axhspan(i - .5, i + .5, color=TINT, lw=0, zorder=0)
        for offset, method in zip(np.linspace(-.27, .27, len(methods)), methods, strict=True):
            row = rows[method]
            if effect:
                plotted_point(ax, float(row["paired_delta"]), i + offset, method,
                              float(row["ci95_low"]), float(row["ci95_high"]))
            else:
                plotted_point(ax, float(row["mean_rho"]), i + offset, method)
    if effect:
        ax.axvline(0, color="#637773", lw=.9, ls=(0, (3, 2)), zorder=2)


def compare(fig, groups, methods, score_limits, delta_limits, left=.25):
    grid = fig.add_gridspec(1, 2, left=left, right=.962, bottom=.199, top=.715, wspace=.24,
                           width_ratios=(.85, 1))
    for j, (title, label, limits) in enumerate((
        ("A   Mean scores", "Mean Spearman ρ", score_limits),
        ("B   Paired differences", "Δρ against Ridge  (95% CI)", delta_limits),
    )):
        ax = fig.add_subplot(grid[0, j])
        heading(ax, title)
        model_groups(ax, groups, methods, effect=bool(j))
        axis(ax, list(range(len(groups))), [label for label, _ in groups] if j == 0 else
             [""] * len(groups), label, limits)
    legend(fig, methods)


def v12(rows):
    values = index(rows, "endpoint", "task", "method")
    methods = (RIDGE, PROGRAM, RANK, DEEP)
    groups = []
    for endpoint, task, label in (
        ("all", "metabolite", "Metabolites"), ("all", "lipid", "Lipids"),
        ("verified", "metabolite", "75 verified metabolites"),
    ):
        groups.append((label, {m: values[endpoint, task, m + (" raw" if m == DEEP else "")] for m in methods}))
    fig = canvas((10.5, 4.9), "Deep models recover from ProgramHub’s low scores",
                 "v1.2 development benchmark  •  Spearman correlations computed within each held-out donor fold")
    compare(fig, groups, methods, (-.03, .34), (-.222, .055), left=.228)
    footnote(fig, "The paired intervals for RankNet and DeepKernel v2 cross zero at all three endpoints.\n"
                  "Intervals use 2,000 donor-block bootstrap draws. Points in panel A are absolute scores.")
    return fig


def renal(macro_rows, study_rows):
    macro = index([r for r in macro_rows if r["endpoint"] == "all"], "lane", "method")
    study = index([r for r in study_rows if r["endpoint"] == "all"], "lane", "study", "method")
    renal_methods = (RIDGE, "UnitedMet", "MetaRidge", DEEP)
    gaze_methods = (RIDGE, "UnitedMet", "GAZE frozen", "MetaRidge", DEEP)
    cohorts = ("CPTAC", "CPTAC_val", "RC18", "RC20")
    scopes = ("strict_donor", "paper_specimen")
    panel_rows = [[(c.replace("_val", " validation"), {m: study["renal_" + scope, c, m] for m in renal_methods})
                   for c in cohorts] for scope in scopes]
    gaze = [(label, {m: macro[key, m] for m in gaze_methods}) for key, label in (
        ("gaze_cohort_strict_donor", "Common cohorts\nStrict donor"),
        ("gaze_cohort_paper_specimen", "Common cohorts\nPaper specimen"),
        ("gaze_cohort_plus_targets_strict_donor", "Common targets\nStrict donor"),
        ("gaze_cohort_plus_targets_paper_specimen", "Common targets\nPaper specimen"),
    )]
    renal_effects = [r[DEEP] for panel in panel_rows for _, r in panel]
    wins = sum(float(r["paired_delta"]) > 0 for r in renal_effects)
    positives = sum(float(r["ci95_low"]) > 0 for r in renal_effects)
    fig = canvas((13.8, 5.2), "DeepKernel v2 leads Ridge across the renal cohorts",
                 f"UnitedMet and GAZE comparison  •  {wins}/8 positive renal point estimates  •  "
                 f"{positives}/8 renal intervals above zero")
    grid = fig.add_gridspec(1, 3, left=.115, right=.966, top=.716, bottom=.203, wspace=.57,
                           width_ratios=(1, 1, 1.29))
    for j, (label, groups, methods, limits) in enumerate((
        ("A   Renal · strict donor", panel_rows[0], renal_methods, (-.13, .072)),
        ("B   Renal · paper specimen", panel_rows[1], renal_methods, (-.13, .072)),
        ("C   GAZE scope sensitivity", gaze, gaze_methods, (-.366, .105)),
    )):
        ax = fig.add_subplot(grid[0, j])
        heading(ax, label)
        model_groups(ax, groups, methods, effect=True)
        axis(ax, list(range(4)), [""] * 4 if j == 1 else [name for name, _ in groups],
             "Δρ against Ridge  (95% CI)", limits)
    legend(fig, gaze_methods)
    footnote(fig, "The 8/8 count compares DeepKernel v2 with Ridge over four cohorts and two renal protocols. "
                  "The GAZE common-target intervals for v2 cross zero.\n"
                  "All intervals are paired against Ridge and use 2,000 donor-block bootstrap draws. "
                  "The GAZE panel uses its own wider x-axis.")
    return fig


def cmuh(rows):
    values = index(rows, "track", "method")
    methods = (RIDGE, ADAPTIVE, RANK, DEEP)
    groups = [(label, {m: values[key, m] for m in methods}) for key, label in (
        ("A_TP", "A  Tumor only"),
        ("B_NT", "B  Adjacent only"),
        ("C_TP", "C  Joint fit · tumor"),
        ("C_NT", "C  Joint fit · adjacent"),
        ("C_pair_log1p_difference", "C  Paired log1p difference"),
        ("C_pair_log2_ratio", "C  Paired log₂(T/N)"),
    )]
    row = values["C_NT", ADAPTIVE]
    fig = canvas((11.2, 6.45), "CMUH HCC tests tissue ranking and patient-matched changes",
                 "67 donors  •  122 RNA–lipid specimens  •  55 tumor–adjacent pairs  •  Equal weighting across three donor folds")
    compare(fig, groups, methods, (.11, .299), (-.08, .085), left=.249)
    footnote(fig, f"Joint-fit adjacent tissue: AdaptiveMetaRidge Δρ = {float(row['paired_delta']):+.3f} "
                  f"[{float(row['ci95_low']):+.3f}, {float(row['ci95_high']):+.3f}]. "
                  "Both DeepKernel v2 paired-change intervals cross zero.\n"
                  "Intervals use 2,000 donor-block bootstrap draws on shared measured support.")
    return fig


def sydney(score_rows, decomp_rows):
    scores = index(score_rows, "ion", "method")
    decomposition = index(decomp_rows, "ion", "method")
    methods = (RIDGE, RANK, DEEP)
    names = {RIDGE: "Ridge", RANK: "RankNet", DEEP: "DeepKernel v2"}
    ions = ("Positive", "Negative")
    positions = [0, 1, 2, 3.75, 4.75, 5.75]
    keys = [(ion, m) for ion in ions for m in methods]
    fig = canvas((12.15, 5.4), "Washington → Sydney tests external transfer and age–sex structure",
                 "28 Washington fitting donors  •  16 Sydney test donors  •  13 positive-ion and 14 negative-ion targets")
    grid = fig.add_gridspec(1, 3, left=.183, right=.964, bottom=.204, top=.756, wspace=.27,
                           width_ratios=(.85, 1.18, 1.54))
    axs = [fig.add_subplot(grid[0, j]) for j in range(3)]
    heading(axs[0], "A   Mean scores")
    heading(axs[1], "Paired differences")
    heading(axs[2], "B   Age × sex decomposition")
    for ax in axs:
        ax.axhspan(-.52, 2.52, color=TINT, zorder=0)
    axs[1].axvline(0, color="#637773", lw=.9, ls=(0, (3, 2)), zorder=2)
    for y, key in zip(positions, keys, strict=True):
        ion, method = key
        score, part = scores[key], decomposition[key]
        total = float(score["mean_rho"])
        within, between = float(part["within"]), float(part["between"])
        if not np.isclose(within + between, total, atol=1e-12, rtol=0):
            raise ValueError("Sydney age–sex contributions do not add to the pooled score")
        plotted_point(axs[0], total, y, method)
        plotted_point(axs[1], float(score["paired_delta"]), y, method,
                      float(score["ci95_low"]), float(score["ci95_high"]))
        axs[2].barh(y, within, color=TEAL, height=.49, zorder=3)
        axs[2].barh(y, between, left=within, color="#b3c0c0", height=.49, zorder=3)
        if part["two_sided_p"] not in ("", "NA"):
            if int(part["permutations"]) != 829_440:
                raise ValueError("Unexpected Sydney primary exact-permutation universe")
            axs[2].text(.171, y, f"P = {float(part['two_sided_p']):.3f}", va="center", fontsize=8, color=MUTED)
    rank = scores["Negative", RANK]
    axs[2].legend(handles=[Patch(facecolor=TEAL, label="Within group"), Patch(facecolor="#b3c0c0", label="Between groups")],
                  frameon=False, loc="lower left", bbox_to_anchor=(-.023, 1.103), ncol=2, fontsize=8,
                  handlelength=1.05, columnspacing=1.15)
    labels = [f"{ion} · {names[m]}" for ion, m in keys]
    axis(axs[0], positions, labels, "Mean Spearman ρ", (.008, .191))
    axis(axs[1], positions, [""] * 6, "Δρ against Ridge  (95% CI)", (-.152, .184))
    axis(axs[2], positions, [""] * 6, "Contribution to pooled Spearman ρ", (0., .221))
    ratios = [float(decomposition[ion, m]["within"]) / float(decomposition[ion, RIDGE]["within"])
              for ion in ions for m in (RANK, DEEP)]
    footnote(fig, f"Negative-ion RankNet: Δρ = {float(rank['paired_delta']):+.3f} "
                  f"[{float(rank['ci95_low']):+.3f}, {float(rank['ci95_high']):+.3f}]. "
                  f"Within-group contributions are {min(ratios):.1f}–{max(ratios):.1f}× Ridge.\n"
                  "Positive-ion P values use 829,440 exact within-stratum permutations and test conditional ρ. "
                  "Negative-ion decomposition is descriptive.")
    return fig


def render(tables, out):
    data = read_tables(tables)
    out.mkdir(parents=True, exist_ok=True)
    with matplotlib.rc_context({
        "font.family": "DejaVu Sans", "font.size": 9, "text.color": INK,
        "axes.labelcolor": INK, "axes.titlecolor": INK, "xtick.color": MUTED, "ytick.color": INK,
        "pdf.fonttype": 42, "pdf.compression": 7, "savefig.facecolor": "white",
    }):
        figures = (
            ("Fig1_v12_deep_learning_rescue", v12, ("v12-within-fold",)),
            ("Fig2_renal_gaze_sweep", renal, ("renal-gaze-macro", "renal-gaze-studies")),
            ("Fig3_cmuh_hcc_multicancer", cmuh, ("cmuh-within-fold",)),
            ("Fig4_sydney_external_deconfounding", sydney, ("sydney-transfer", "sydney-age-sex")),
        )
        for name, plot, sources in figures:
            fig = plot(*(data[source] for source in sources))
            fig.savefig(out / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None, "Title": name})
            fig.savefig(out / f"{name}.png", dpi=300)
            plt.close(fig)
            print(f"Rendered {name}.pdf and .png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, default=TABLES)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    render(args.tables, args.out)


if __name__ == "__main__":
    main()
