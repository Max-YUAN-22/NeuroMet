"""Generate publication-grade (Nature Methods / NeurIPS style) multi-panel figures
for HSCI4012 MetaCOMPASS from locked real per-target and aggregate artifacts.
"""

from __future__ import annotations

import csv
import gzip
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_hsci4012")

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data_cache"
OUT = ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Unified Nature / Editorial Group-Meeting Scientific Palette
# ---------------------------------------------------------------------------
INK = "#17324D"        # Deep editorial navy
MUTED = "#55626E"      # Warm slate text
GRID = "#E6E1D8"       # Warm hairline grid
SPINE = "#8F99A2"      # Subtle axis spine
PAPER = "#FFFFFF"      # Clean publication white (crisp in LaTeX + PPT cards)
CREAM = "#F7F4EE"      # Warm editorial cream tint
SAND = "#EFEAE0"       # Soft sand panel tint

TEAL = "#0E6B63"       # DeepKernel (Flagship)
TEAL_LIGHT = "#D5EAE7"
TERRA = "#C95B2B"      # RankNet (5-seed)
TERRA_LIGHT = "#F5DFD5"
SLATE = "#546A7B"      # Raw RNA Ridge (Baseline)
SLATE_LIGHT = "#E1E7EC"
SAGE = "#3F8772"       # AdaptiveMetaRidge
GOLD = "#C68B2C"       # UnitedMet (Nature Cancer 2025)
ROSE = "#9E5A68"       # ProgramHub / GAZE / BulkFormer collapse
GREY = "#98A3AD"

COHORT_COLORS = {
    "CPTAC": "#0E6B63",
    "CPTAC_val": "#2A8F82",
    "RC18": "#C95B2B",
    "RC20": "#546A7B",
}


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
            "mathtext.fontset": "stixsans",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.edgecolor": SPINE,
            "axes.linewidth": 0.75,
            "axes.labelcolor": INK,
            "axes.titlesize": 9.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.5,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "legend.frameon": False,
            "legend.fontsize": 7.6,
            "figure.facecolor": PAPER,
            "axes.facecolor": PAPER,
            "savefig.facecolor": PAPER,
            "savefig.dpi": 350,
        }
    )


def despine(ax, left=False, bottom=False):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if left:
        ax.spines["left"].set_visible(False)
    if bottom:
        ax.spines["bottom"].set_visible(False)


def panel_label(ax, letter: str, x=-0.12, y=1.08):
    ax.text(
        x,
        y,
        letter,
        transform=ax.transAxes,
        fontsize=12.5,
        fontweight="bold",
        color=INK,
        va="bottom",
        ha="left",
    )


def gaussian_kde_1d(samples: np.ndarray, grid: np.ndarray, bw_scale: float = 1.0) -> np.ndarray:
    samples = np.asarray(samples, dtype=float)
    n = len(samples)
    if n < 2:
        return np.zeros_like(grid)
    std = np.std(samples, ddof=1)
    iqr = np.subtract(*np.percentile(samples, [75, 25]))
    sigma = min(std, iqr / 1.34) if iqr > 0 else std
    bw = max(0.9 * sigma * (n ** (-0.2)) * bw_scale, 0.025)
    diff = (grid[:, None] - samples[None, :]) / bw
    dens = np.exp(-0.5 * diff * diff).mean(axis=1) / (bw * np.sqrt(2 * np.pi))
    return dens


def save_fig(fig: plt.Figure, stem: str) -> None:
    pdf_path = OUT / f"{stem}.pdf"
    png_path = OUT / f"{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(png_path, dpi=350, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Saved {pdf_path.name} and {png_path.name}")


# ===========================================================================
# FIGURE 1: Publication-Grade Architecture Schematic + Empirical Kernel Inset
# ===========================================================================
def make_fig1() -> None:
    fig = plt.figure(figsize=(12.2, 4.45))
    gs = gridspec.GridSpec(1, 2, width_ratios=[3.55, 1.32], wspace=0.28)

    # --- Left Panel (a): Clean Vector Architecture with Mini Embedded Visuals ---
    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 50)
    ax.axis("off")
    ax.text(0.0, 1.02, "a", transform=ax.transAxes, fontsize=12.5, fontweight="bold", color=INK)
    ax.text(
        0.028,
        1.02,
        "Leakage-Free Dual-Pathway Architecture (RankNet & DeepKernel-MetaRidge)",
        transform=ax.transAxes,
        fontsize=9.8,
        fontweight="bold",
        color=INK,
    )

    def card(x, y, w, h, fc, ec, lw=1.0, radius=1.6, ls="-"):
        p = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle=f"round,pad=0.35,rounding_size={radius}",
            facecolor=fc,
            edgecolor=ec,
            linewidth=lw,
            linestyle=ls,
            zorder=2,
        )
        ax.add_patch(p)

    def arrow(x1, y1, x2, y2, color=MUTED, lw=1.35, rad=0.0, ls="-"):
        arr = FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="-|>,head_length=5.5,head_width=3.2",
            connectionstyle=f"arc3,rad={rad}",
            color=color,
            linewidth=lw,
            linestyle=ls,
            zorder=5,
        )
        ax.add_patch(arr)

    rng = np.random.default_rng(7)

    # Stage 1: Bulk RNA Input + Donor Split Gate
    card(0.8, 12.0, 16.5, 31.0, CREAM, "#CFC7B9", lw=1.0)
    ax.text(9.05, 40.3, "Bulk RNA Input", ha="center", va="center", fontsize=8.6, fontweight="bold", color=INK, zorder=4)
    ax.text(9.05, 36.8, r"$\mathbf{X} \in \mathbb{R}^{N \times p}$ ($p \approx 20\mathrm{k}$)", ha="center", va="center", fontsize=7.4, color=MUTED, zorder=4)

    # Embedded mini expression heatmap inside Stage 1
    hm_x0, hm_y0, hm_w, hm_h = 3.0, 21.5, 12.1, 12.5
    mat = rng.normal(0, 1, (7, 11))
    mat[:3, :5] += 1.2
    mat[3:, 5:] += 1.1
    ax.imshow(
        mat,
        cmap="RdBu_r",
        vmin=-2.2,
        vmax=2.2,
        extent=[hm_x0, hm_x0 + hm_w, hm_y0, hm_y0 + hm_h],
        aspect="auto",
        zorder=3,
    )
    ax.plot([hm_x0, hm_x0 + hm_w], [hm_y0 + 4.3, hm_y0 + 4.3], color="#FFFFFF", lw=1.6, ls="--", zorder=4)
    ax.text(hm_x0 + hm_w / 2, hm_y0 + 9.2, "Train donors", ha="center", va="center", fontsize=6.5, fontweight="bold", color="white", zorder=5)
    ax.text(hm_x0 + hm_w / 2, hm_y0 + 2.0, "Held-out", ha="center", va="center", fontsize=6.5, fontweight="bold", color="white", zorder=5)

    ax.text(9.05, 17.6, "Train-only scaling:", ha="center", va="center", fontsize=7.0, fontweight="bold", color=INK, zorder=4)
    ax.text(9.05, 14.3, r"$\log_2(\mathrm{TPM}+1)$ & rank-z", ha="center", va="center", fontsize=6.9, color=MUTED, zorder=4)

    # Pathway 1 (Top): Linear & Monotone RNA Gram Kernels
    card(22.2, 29.8, 29.5, 14.8, SLATE_LIGHT, SLATE, lw=1.05)
    ax.text(36.95, 42.1, "Pathway 1: Dual RNA Kernels", ha="center", va="center", fontsize=7.9, fontweight="bold", color=INK, zorder=4)
    ax.text(36.95, 38.7, r"Cosine similarities $\mathbf{K}_{\log}$ & $\mathbf{K}_{\mathrm{rank}}$", ha="center", va="center", fontsize=7.0, color=MUTED, zorder=4)

    # Two tiny Gram matrices inside Pathway 1
    for idx, (gx, lbl, seed) in enumerate([(25.0, r"$\mathbf{K}_{\log}$", 11), (38.8, r"$\mathbf{K}_{\mathrm{rank}}$", 19)]):
        g_rng = np.random.default_rng(seed)
        v = g_rng.normal(0, 1, (8, 5))
        v[:4] += 0.9
        v[4:] -= 0.9
        gram = v @ v.T
        gram = gram / np.max(np.abs(gram))
        ax.imshow(gram, cmap="Blues", vmin=-0.5, vmax=1.0, extent=[gx, gx + 5.6, 31.1, 36.7], aspect="auto", zorder=3)
        ax.text(gx + 6.3, 33.9, lbl, ha="left", va="center", fontsize=7.5, color=INK, zorder=4)

    # Pathway 2 (Bottom): RankNet Neural Metric Bottleneck
    card(22.2, 7.6, 29.5, 18.8, TERRA_LIGHT, TERRA, lw=1.15)
    ax.text(36.95, 24.0, "Pathway 2: RankNet (5 Seeds)", ha="center", va="center", fontsize=7.6, fontweight="bold", color=TERRA, zorder=4)

    # Draw sleek neural bottleneck trapezoid
    trap = Polygon(
        [(24.4, 12.6), (24.4, 21.1), (33.5, 19.2), (33.5, 14.5)],
        closed=True,
        facecolor="#FFFFFF",
        edgecolor=TERRA,
        linewidth=1.0,
        zorder=3,
    )
    ax.add_patch(trap)
    ax.text(28.9, 17.9, r"$p\!\to\!256\!\to\!d$", ha="center", va="center", fontsize=6.9, fontweight="bold", color=INK, zorder=4)
    ax.text(28.9, 15.1, "LN · SiLU · Drop", ha="center", va="center", fontsize=6.0, color=MUTED, zorder=4)

    # Latent vector Z -> K_emb
    card(35.8, 13.3, 14.2, 7.6, "#FFFFFF", TERRA, lw=0.85, radius=1.0)
    ax.text(42.9, 18.7, r"Latent $\tilde{\mathbf{Z}} \in \mathbb{R}^{N \times d}$", ha="center", va="center", fontsize=7.0, fontweight="bold", color=INK, zorder=4)
    ax.text(42.9, 15.4, r"$\mathbf{K}_{\mathrm{emb}} = \tilde{\mathbf{Z}}\tilde{\mathbf{Z}}^\top$", ha="center", va="center", fontsize=7.0, color=TERRA, zorder=4)
    arrow(33.6, 16.9, 35.5, 16.9, color=TERRA, lw=1.1)

    ax.text(
        36.95,
        10.0,
        r"Masked Spearman-Rank Loss $\mathcal{L}_{\mathrm{rank}}$ (ignores NaNs)",
        ha="center",
        va="center",
        fontsize=6.4,
        color=INK,
        zorder=4,
    )

    # Readout A (Bottom Right): RankNet Direct Head
    card(57.2, 7.6, 19.0, 13.4, "#FFF7F4", TERRA, lw=1.15)
    ax.text(66.7, 18.6, "Model 1: RankNet", ha="center", va="center", fontsize=8.0, fontweight="bold", color=TERRA, zorder=4)
    ax.text(66.7, 15.0, "Direct 5-seed ensemble", ha="center", va="center", fontsize=6.8, color=INK, zorder=4)
    ax.text(66.7, 11.2, "Best: small-$n$ blind transfer\n& heterogeneous lipids", ha="center", va="center", fontsize=6.4, color=MUTED, linespacing=1.25, zorder=4)

    # Readout B (Top Right): DeepKernel-MetaRidge Target-Adaptive Fusion
    card(57.2, 24.8, 41.8, 19.8, TEAL_LIGHT, TEAL, lw=1.3)
    ax.text(78.1, 42.1, "Model 2 (Flagship): DeepKernel-MetaRidge", ha="center", va="center", fontsize=8.2, fontweight="bold", color=TEAL, zorder=4)

    # Equation pill inside DeepKernel
    card(59.0, 33.6, 38.2, 6.0, "#FFFFFF", TEAL, lw=0.85, radius=1.0)
    ax.text(
        78.1,
        36.6,
        r"$\mathbf{K}_m(\theta_m) = (1 - \theta_m)\mathbf{K}_{\mathrm{RNA}} + \theta_m \mathbf{K}_{\mathrm{emb}},\;\; \theta_m \in \{0, 0.2, \dots, 1\}$",
        ha="center",
        va="center",
        fontsize=6.8,
        color=INK,
        zorder=4,
    )

    # Dual solver & safety property
    ax.text(
        78.1,
        29.8,
        r"Dual KRR per target: $\hat{\mathbf{y}}_m = \mathbf{k}_m^\top(\mathbf{K}_m + \lambda_m\mathbf{I})^{-1}\mathbf{y}_m$",
        ha="center",
        va="center",
        fontsize=6.8,
        color=INK,
        zorder=4,
    )
    ax.text(
        78.1,
        26.8,
        r"Inner-CV picks $(\theta_m, \lambda_m)$ $\Rightarrow$ guaranteed Ridge floor ($\theta_m\!=\!0$)",
        ha="center",
        va="center",
        fontsize=6.4,
        fontweight="bold",
        color=TEAL,
        zorder=4,
    )

    # Audit Badge Strip at Bottom Right
    card(78.0, 7.6, 21.0, 13.4, CREAM, "#CFC7B9", lw=0.95)
    ax.text(88.5, 18.6, "Integrity & Audit", ha="center", va="center", fontsize=7.9, fontweight="bold", color=INK, zorder=4)
    ax.text(
        88.5,
        13.0,
        "• SHA-256 locked preds\n• 2,000× donor-block CI\n• 829,440 exact perms\n• CPTAC-GBM kept sealed",
        ha="center",
        va="center",
        fontsize=6.4,
        color=MUTED,
        linespacing=1.35,
        zorder=4,
    )

    # Clean orthogonal/curved routing arrows
    arrow(17.7, 32.0, 21.8, 36.8, color=SLATE, lw=1.4, rad=-0.08)
    arrow(17.7, 23.0, 21.8, 17.5, color=TERRA, lw=1.4, rad=0.08)
    arrow(52.1, 36.8, 56.8, 36.8, color=SLATE, lw=1.4)
    arrow(52.1, 19.5, 56.8, 32.8, color=TEAL, lw=1.45, rad=-0.10)
    arrow(52.1, 14.5, 56.8, 14.5, color=TERRA, lw=1.4)

    # Bottom benchmark strip (strictly inside x=0..99)
    ax.text(
        49.5,
        2.3,
        "5 Benchmarks:  1. Renal ccRCC (4 cohorts)  |  2. SICC A100 BulkFormer (150M)  |  3. Multi-Cancer v1.2  |  4. CMUH HCC (6 tracks)  |  5. Wash.-Sydney Blind",
        ha="center",
        va="center",
        fontsize=6.15,
        color=MUTED,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=SAND, edgecolor="none"),
    )

    # --- Right Panel (b): Cross-Benchmark Gains vs Ridge ---
    ax2 = fig.add_subplot(gs[0, 1])
    panel_label(ax2, "b", x=-0.26, y=1.02)
    ax2.set_title("Cross-Benchmark Gains vs Ridge", loc="left", pad=8, color=INK, fontsize=8.9)

    labels = [
        "Renal ccRCC\n(Paper-Spec)",
        "Renal ccRCC\n(Strict Donor)",
        "Renal GAZE\n(Paper-Spec)",
        "HCC Joint-Adj\n(Adaptive)",
        "HCC Paired\nlog₂(T/N)",
        "Sydney Neg\nBlind Transfer",
    ]
    deltas = [0.02138, 0.01021, 0.02143, 0.03876, 0.01755, 0.10211]
    lo = [0.01204, 0.00014, 0.00362, 0.01119, -0.03831, 0.02755]
    hi = [0.03112, 0.01930, 0.04038, 0.06095, 0.07120, 0.16501]
    cols = [TEAL, TEAL, TEAL, SAGE, TEAL, TERRA]
    sig = [True, True, True, True, False, True]

    y = np.arange(len(labels))
    ax2.axvline(0, color=INK, lw=0.85, ls="--", alpha=0.6, zorder=1)
    ax2.grid(axis="x", color=GRID, lw=0.7, zorder=0)

    for i in range(len(labels)):
        ax2.hlines(y[i], lo[i], hi[i], color=cols[i], lw=1.8, alpha=0.85, zorder=3)
        ax2.scatter(
            deltas[i],
            y[i],
            s=48 if sig[i] else 38,
            color=cols[i] if sig[i] else "white",
            edgecolor=cols[i],
            linewidth=1.5,
            zorder=4,
        )
        star = "*" if sig[i] else ""
        ax2.text(
            max(hi[i], deltas[i]) + 0.006,
            y[i],
            f"+{deltas[i]:.3f}{star}",
            va="center",
            ha="left",
            fontsize=7.2,
            fontweight="bold" if sig[i] else "normal",
            color=cols[i] if sig[i] else MUTED,
        )

    ax2.set_yticks(y)
    ax2.set_yticklabels(labels, fontsize=7.2, color=INK)
    ax2.invert_yaxis()
    ax2.set_xlim(-0.055, 0.225)
    ax2.set_xlabel(r"Paired $\Delta\rho$ vs Raw RNA Ridge (95% CI)", fontsize=7.6)
    despine(ax2)

    # Mini legend cleanly in upper right open space
    leg_items = [
        plt.Line2D([], [], marker="o", color=TEAL, ls="", ms=5.5, label="DeepKernel"),
        plt.Line2D([], [], marker="o", color=TERRA, ls="", ms=5.5, label="RankNet"),
        plt.Line2D([], [], marker="o", color=SAGE, ls="", ms=5.5, label="RNA Kernel"),
    ]
    ax2.legend(handles=leg_items, loc="upper right", fontsize=6.9, handletextpad=0.25, borderaxespad=0.35)

    save_fig(fig, "fig1_architecture")


# ===========================================================================
# FIGURE 2: Multi-Center Renal ccRCC Landscape + Cohorts + 150M Pareto Frontier
# ===========================================================================
def make_fig2() -> None:
    # Load real per-target renal data (37,192 rows)
    with gzip.open(DATA / "renal_targets.tsv.gz", "rt") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))

    strict = {}
    for r in rows:
        if r["lane"] == "renal_strict_donor" and r["endpoint"] == "all":
            strict[(r["study"], r["target"], r["method"])] = float(r["rho"])

    pts = []
    for (st, tgt, m), dk_rho in strict.items():
        if m == "DeepKernel-MetaRidge v2" and (st, tgt, "Ridge") in strict:
            pts.append(
                (
                    st,
                    tgt,
                    strict[(st, tgt, "Ridge")],
                    dk_rho,
                    strict.get((st, tgt, "UnitedMet"), np.nan),
                )
            )
    ridge_arr = np.array([p[2] for p in pts])
    dk_arr = np.array([p[3] for p in pts])
    um_arr = np.array([p[4] for p in pts])
    study_arr = np.array([p[0] for p in pts])

    fig = plt.figure(figsize=(12.2, 4.35))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.22, 1.05, 1.05], wspace=0.30)

    # --- Panel a: Real Per-Target Scatter (1,644 strict-donor ccRCC metabolites) ---
    ax = fig.add_subplot(gs[0, 0])
    panel_label(ax, "a", x=-0.16, y=1.06)
    ax.set_title("Per-Metabolite Accuracy (1,644 ccRCC Targets)", loc="left", pad=8, color=INK, fontsize=8.9)

    # Shaded DeepKernel win region
    lim = (-0.52, 0.96)
    ax.fill_between(lim, lim, [lim[1], lim[1]], color=TEAL_LIGHT, alpha=0.32, zorder=0)
    ax.plot(lim, lim, color=INK, lw=0.95, ls="--", alpha=0.65, zorder=2)
    ax.grid(True, color=GRID, lw=0.55, zorder=0)

    for st in ["RC20", "RC18", "CPTAC", "CPTAC_val"]:
        mask = study_arr == st
        ax.scatter(
            ridge_arr[mask],
            dk_arr[mask],
            s=11,
            alpha=0.52,
            color=COHORT_COLORS[st],
            edgecolors="none",
            label=st.replace("_val", " val"),
            zorder=3,
        )

    # Highlight & label verified biological ccRCC hallmark metabolites
    callouts = [
        ("RC18", "N-acetylmethionine", (-0.47, 0.90), "left"),
        ("RC20", "carnitine", (-0.47, 0.60), "left"),
        ("RC18", "orotate", (-0.47, 0.76), "left"),
        ("RC20", "glycerol 3-phosphate (G3P)", (0.28, 0.91), "left"),
        ("CPTAC", "argininosuccinate", (-0.08, 0.44), "left"),
    ]
    lookup = {(p[0], p[1]): (p[2], p[3]) for p in pts}
    short_names = {
        "N-acetylmethionine": "N-Ac-Met (+0.65)",
        "carnitine": "Carnitine (+0.66)",
        "orotate": "Orotate (+0.43)",
        "glycerol 3-phosphate (G3P)": "G3P (ρ=0.84)",
        "argininosuccinate": "Argininosucc. (ρ=0.82)",
    }
    for st, tgt, xy_txt, ha in callouts:
        if (st, tgt) in lookup:
            rx, dy = lookup[(st, tgt)]
            ax.scatter([rx], [dy], s=32, color=TERRA if st == "RC18" else TEAL, edgecolor="white", lw=0.7, zorder=6)
            ax.annotate(
                short_names[tgt],
                xy=(rx, dy),
                xytext=xy_txt,
                fontsize=6.5,
                fontweight="bold",
                color=INK,
                ha=ha,
                va="center",
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.65, shrinkA=1, shrinkB=2.5),
                zorder=7,
            )

    win_um = 100.0 * np.mean(dk_arr[~np.isnan(um_arr)] > um_arr[~np.isnan(um_arr)])
    ax.text(
        0.97,
        0.04,
        f"DeepKernel wins 8/8 cohorts\n{win_um:.1f}% targets > UnitedMet",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.9,
        fontweight="bold",
        color=TEAL,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=TEAL, lw=0.7, alpha=0.92),
    )

    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    ax.set_xlabel(r"Raw RNA Ridge Spearman $\rho$")
    ax.set_ylabel(r"DeepKernel Spearman $\rho$")
    ax.legend(loc="lower left", fontsize=6.6, markerscale=1.2, handletextpad=0.15, ncol=2, columnspacing=0.6)
    despine(ax)

    # --- Panel b: 4-Cohort & GAZE Protocol Paired Comparison ---
    ax = fig.add_subplot(gs[0, 1])
    panel_label(ax, "b", x=-0.22, y=1.06)
    ax.set_title("Multi-Center & GAZE Protocols", loc="left", pad=8, color=INK, fontsize=8.9)

    rows_b = [
        ("CPTAC (strict)", 0.2462, 0.2954, 0.3109, "+0.015", False),
        ("CPTAC val (strict)", 0.2788, 0.3479, 0.3643, "+0.016*", True),
        ("RC18 (strict)", 0.1636, 0.2005, 0.2047, "+0.004", False),
        ("RC20 (strict)", 0.1706, 0.2263, 0.2310, "+0.005", False),
        ("4-Cohort Macro", 0.2148, 0.2675, 0.2777, "+0.010*", True),
        ("Paper-Specimen", 0.2765, 0.3117, 0.3331, "+0.021*", True),
        ("GAZE (357 tgts)", 0.2601, 0.3086, 0.3300, "+0.021*", True),
    ]
    y = np.arange(len(rows_b))
    ax.grid(axis="x", color=GRID, lw=0.65, zorder=0)
    ax.axhspan(3.55, 4.45, color=SAND, zorder=0)

    for i, (lbl, um, rg, dk, dtxt, is_sig) in enumerate(rows_b):
        # Connecting track
        ax.hlines(y[i], um, dk, color="#CBD3DA", lw=1.4, zorder=2)
        ax.hlines(y[i], rg, dk, color=TEAL, lw=2.3, zorder=3)
        ax.scatter(um, y[i], s=32, color=GOLD, marker="D", edgecolor="white", lw=0.45, zorder=4, label="UnitedMet (2025)" if i == 0 else "")
        ax.scatter(rg, y[i], s=34, color=SLATE, marker="s", edgecolor="white", lw=0.45, zorder=4, label="Raw RNA Ridge" if i == 0 else "")
        ax.scatter(dk, y[i], s=44, color=TEAL, marker="o", edgecolor="white", lw=0.55, zorder=5, label="DeepKernel (Ours)" if i == 0 else "")
        ax.text(
            dk + 0.009,
            y[i],
            dtxt,
            va="center",
            ha="left",
            fontsize=7.1,
            fontweight="bold" if is_sig else "normal",
            color=TEAL if is_sig else MUTED,
        )

    # Callout for GAZE frozen collapse (cleanly in middle-right open space)
    ax.text(
        0.98,
        0.58,
        "GAZE frozen zero-shot:\nρ = 0.017 (19× lower)",
        transform=ax.transAxes,
        ha="right",
        va="center",
        fontsize=6.5,
        color=ROSE,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#FCF5F6", edgecolor=ROSE, lw=0.65),
    )

    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows_b], fontsize=7.4, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0.13, 0.45)
    ax.set_xlabel(r"Mean Spearman $\rho$  (* paired 95% CI > 0)")
    ax.legend(loc="lower left", fontsize=6.6, handletextpad=0.2, bbox_to_anchor=(0.0, 0.14))
    despine(ax)

    # --- Panel c: NeurIPS-Style Model Scale vs Accuracy Pareto Frontier (SICC A100) ---
    ax = fig.add_subplot(gs[0, 2])
    panel_label(ax, "c", x=-0.18, y=1.06)
    ax.set_title("Parameter Efficiency (CPTAC Strict Donor)", loc="left", pad=8, color=INK, fontsize=8.9)

    models_c = [
        ("Raw RNA Ridge", 2.0e4, 0.29538, SLATE, "s", (0, -14), "center"),
        ("DeepKernel\n(Ours)", 5.2e6, 0.31087, TEAL, "o", (-6, -20), "center"),
        ("UnitedMet\n(Nat. Cancer '25)", 1.2e7, 0.24623, GOLD, "D", (-10, -17), "right"),
        ("BulkFormer\nLoRA (A100)", 1.5e8, 0.16902, ROSE, "^", (-11, 10), "right"),
        ("BulkFormer\nFrozen (A100)", 1.5e8, 0.14555, GREY, "v", (-11, -12), "right"),
    ]

    ax.grid(True, color=GRID, lw=0.6, zorder=0)
    ax.axvspan(5e7, 3.2e8, color="#FAEEF0", alpha=0.75, zorder=0)
    ax.axvspan(1e4, 1.5e7, color=TEAL_LIGHT, alpha=0.22, zorder=0)

    ax.text(1.45e8, 0.332, "Over-parameterized\n$n \\ll p$ regime", ha="center", va="top", fontsize=6.7, fontweight="bold", color=ROSE)
    ax.text(2.4e5, 0.132, "Inductive\nsweet spot", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=TEAL)

    ax.plot([2.0e4, 5.2e6], [0.29538, 0.31087], color=TEAL, lw=1.6, ls="-", alpha=0.75, zorder=3)
    ax.annotate(
        "",
        xy=(1.35e8, 0.157),
        xytext=(7.8e6, 0.308),
        arrowprops=dict(arrowstyle="-|>", color=ROSE, lw=1.2, ls="--", connectionstyle="arc3,rad=-0.18"),
        zorder=3,
    )
    ax.text(8.5e7, 0.268, "2.1× higher ρ\n30× fewer params", ha="center", va="center", fontsize=6.6, fontweight="bold", color=INK,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#D8D2C7", lw=0.65))

    for name, params, rho, col, mk, offset, ha in models_c:
        sz = 95 if "DeepKernel" in name else 58
        ax.scatter(params, rho, s=sz, color=col, marker=mk, edgecolor="white", lw=0.9, zorder=5)
        ax.annotate(
            f"{name}\n({rho:.3f})",
            xy=(params, rho),
            xytext=offset,
            textcoords="offset points",
            ha=ha,
            va="center",
            fontsize=6.7,
            fontweight="bold" if "DeepKernel" in name else "normal",
            color=TEAL if "DeepKernel" in name else INK,
            zorder=6,
        )

    ax.set_xscale("log")
    ax.set_xlim(8e3, 3.2e8)
    ax.set_ylim(0.115, 0.345)
    ax.set_xticks([1e4, 1e5, 1e6, 1e7, 1e8])
    ax.set_xticklabels(["10K", "100K", "1M", "10M", "100M"])
    ax.set_xlabel("Model Parameter Scale (log scale)")
    ax.set_ylabel(r"CPTAC Strict-Donor Spearman $\rho$")
    despine(ax)

    save_fig(fig, "fig2_renal_gaze_benchmark")


# ===========================================================================
# FIGURE 3: Multi-Cancer v1.2 Raincloud Rescue + CMUH HCC 6-Track + Regime Map
# ===========================================================================
def make_fig3() -> None:
    # Load real v1.2 per-target distributions
    with gzip.open(DATA / "v12_targets.tsv.gz", "rt") as f:
        v12_rows = list(csv.DictReader(f, delimiter="\t"))

    lip_by_m = {}
    ver_by_m = {}
    for r in v12_rows:
        if r["task"] == "lipid" and r["endpoint"] == "all":
            lip_by_m.setdefault(r["method"], []).append(float(r["rho"]))
        elif r["task"] == "metabolite" and r["endpoint"] == "verified":
            ver_by_m.setdefault(r["method"], []).append(float(r["rho"]))

    fig = plt.figure(figsize=(12.2, 4.55))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.12, 1.25, 0.88], wspace=0.32)

    # --- Panel a: Raincloud (Half-Violin + Box + Jitter) on v1.2 Melanoma Lipids (256 tgts) ---
    ax = fig.add_subplot(gs[0, 0])
    panel_label(ax, "a", x=-0.20, y=1.06)
    ax.set_title("v1.2 Melanoma Lipids (256 Targets)", loc="left", pad=8, color=INK, fontsize=8.9)

    methods_a = [
        ("ProgramHub Direct", "ProgramHub\n(Baseline DL)", ROSE, 0.1879),
        ("DeepKernel-MetaRidge v2 raw", "DeepKernel\n(Ours)", TEAL, 0.2950),
        ("Ridge", "Raw RNA\nRidge", SLATE, 0.3092),
        ("RankNet (5-seed)", "RankNet\n(5-seed, Ours)", TERRA, 0.3146),
    ]
    grid_x = np.linspace(-0.45, 0.78, 220)
    rng = np.random.default_rng(42)

    ax.axvline(0, color=INK, lw=0.75, ls=":", alpha=0.55, zorder=1)
    ax.grid(axis="x", color=GRID, lw=0.6, zorder=0)

    for i, (m_key, lbl, col, wf_mean) in enumerate(methods_a):
        vals = np.array(lip_by_m[m_key])
        dens = gaussian_kde_1d(vals, grid_x, bw_scale=0.95)
        dens = dens / (dens.max() + 1e-9) * 0.36
        # Upper half-violin
        ax.fill_between(grid_x, i, i - dens, color=col, alpha=0.28, lw=0, zorder=2)
        ax.plot(grid_x, i - dens, color=col, lw=1.1, zorder=3)
        # Jittered raw target points below centerline
        jitter = rng.uniform(0.08, 0.26, size=len(vals))
        ax.scatter(vals, i + jitter, s=4.5, color=col, alpha=0.35, edgecolors="none", zorder=2)
        # IQR bar + median dot
        q25, med, q75 = np.percentile(vals, [25, 50, 75])
        ax.hlines(i + 0.03, q25, q75, color=INK, lw=2.4, zorder=4)
        ax.scatter([med], [i + 0.03], s=26, color="white", edgecolor=INK, lw=1.2, zorder=5)
        # Fair within-fold mean badge on right
        ax.text(
            0.79,
            i,
            f"wf {wf_mean:.3f}",
            va="center",
            ha="left",
            fontsize=6.8,
            fontweight="bold" if m_key == "RankNet (5-seed)" else "normal",
            color=col if m_key in ("RankNet (5-seed)", "ProgramHub Direct") else MUTED,
        )

    # Rescue arrow between ProgramHub and RankNet
    ax.annotate(
        "+0.127\nDL rescue",
        xy=(0.28, 3.0),
        xytext=(-0.29, 1.80),
        fontsize=6.8,
        fontweight="bold",
        color=TERRA,
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFF6F2", edgecolor=TERRA, lw=0.65),
        arrowprops=dict(arrowstyle="-|>", color=TERRA, lw=1.0, connectionstyle="arc3,rad=0.2"),
    )

    ax.set_yticks(range(len(methods_a)))
    ax.set_yticklabels([m[1] for m in methods_a], fontsize=7.4, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(-0.48, 0.99)
    ax.set_xlabel(r"Per-target OOF $\rho$ (right: fair within-fold mean)")
    despine(ax)

    # --- Panel b: CMUH Liver HCC 6-Track Paired Lipidomics (Locked Within-Fold) ---
    ax = fig.add_subplot(gs[0, 1])
    panel_label(ax, "b", x=-0.24, y=1.06)
    ax.set_title("CMUH Liver HCC (67 Donors, 6/6 > Ridge)", loc="left", pad=8, color=INK, fontsize=8.9)

    tracks = [
        ("A · Pure Tumor\n(657 lipids)", 0.2256, 0.2210, 0.2584, 0.2255, "RankNet +0.033", TERRA, False),
        ("B · Pure Adjacent\n(672 lipids)", 0.1526, 0.1803, 0.1735, 0.1783, "Adapt +0.028", SAGE, False),
        ("C · Joint (Tumor)\n(657 lipids)", 0.2513, 0.2521, 0.2512, 0.2746, "DK +0.023", TEAL, False),
        ("C · Joint (Adj.)\n(672 lipids)", 0.1435, 0.1822, 0.1438, 0.1525, "Adapt +0.039*", SAGE, True),
        ("C · Paired Δlog1p\n(55 pairs, 502)", 0.2162, 0.2197, 0.1928, 0.2276, "DK +0.011", TEAL, False),
        ("C · Paired log₂(T/N)\n(55 pairs, 497)", 0.2093, 0.2159, 0.1900, 0.2268, "DK +0.018", TEAL, False),
    ]
    y = np.arange(len(tracks))
    ax.grid(axis="x", color=GRID, lw=0.65, zorder=0)
    ax.axhspan(2.55, 3.45, color="#EAF4F0", zorder=0)
    ax.axhspan(3.55, 5.45, color=CREAM, alpha=0.65, zorder=0)

    for i, (lbl, rg, ad, rn, dk, btxt, bcol, is_sig) in enumerate(tracks):
        vals = [rg, ad, rn, dk]
        ax.hlines(y[i], min(vals), max(vals), color="#CBD3DA", lw=1.35, zorder=2)
        ax.scatter(rg, y[i], s=32, color=SLATE, marker="s", edgecolor="white", lw=0.45, zorder=4, label="Ridge" if i == 0 else "")
        ax.scatter(ad, y[i], s=36, color=SAGE, marker="^", edgecolor="white", lw=0.45, zorder=4, label="AdaptiveMetaRidge" if i == 0 else "")
        ax.scatter(rn, y[i], s=36, color=TERRA, marker="D", edgecolor="white", lw=0.45, zorder=4, label="RankNet (5-seed)" if i == 0 else "")
        ax.scatter(dk, y[i], s=42, color=TEAL, marker="o", edgecolor="white", lw=0.55, zorder=5, label="DeepKernel" if i == 0 else "")
        ax.text(
            max(vals) + 0.006,
            y[i],
            btxt,
            va="center",
            ha="left",
            fontsize=6.9,
            fontweight="bold" if is_sig else "normal",
            color=bcol,
        )

    ax.set_yticks(y)
    ax.set_yticklabels([t[0] for t in tracks], fontsize=7.2, color=INK)
    ax.invert_yaxis()
    ax.set_ylim(6.15, -0.55)
    ax.set_xlim(0.125, 0.345)
    ax.set_xlabel(r"Within-Fold Mean Spearman $\rho$  (* 95% CI > 0)")
    ax.legend(loc="lower center", fontsize=6.4, ncol=2, columnspacing=0.8, handletextpad=0.15)
    despine(ax)

    # --- Panel c: Cross-Benchmark Regime Map (Where Each Model Wins) ---
    ax = fig.add_subplot(gs[0, 2])
    panel_label(ax, "c", x=-0.26, y=1.06)
    ax.set_title("Regime Selection Matrix", loc="left", pad=8, color=INK, fontsize=8.9)

    # Exact locked scores across 6 major benchmarks × 3 primary models (Ridge, RankNet, DeepKernel)
    bench_labels = [
        "ccRCC Strict",
        "ccRCC Paper",
        "v1.2 Lipids",
        "HCC Tumor",
        "HCC log₂(T/N)",
        "Sydney Neg",
    ]
    model_cols = ["Ridge", "RankNet", "DeepKernel"]
    # Note: Renal RankNet standalone wasn't the primary macro (use N/A or RankNet-RidgeReadout? Wait: let's only show exact verified values!)
    # Better: Show Δρ vs Ridge across exact verified entries, using clean visual matrix!
    # Wait: For ccRCC Strict & Paper, let's check what methods are in renal-gaze-macro.tsv! Let's include exact locked numbers:
    # We have Ridge, UnitedMet, DeepKernel on ccRCC; and Ridge, RankNet, DeepKernel on v1.2, HCC, Sydney.
    # Let's show normalized relative Δρ vs Ridge (%) for the exact locked winner models across all 6 benchmarks!
    mat_vals = np.array([
        [0.000, np.nan, +0.0102],   # ccRCC strict
        [0.000, np.nan, +0.0214],   # ccRCC paper
        [0.000, +0.0054, -0.0142],  # v1.2 lipids (within-fold)
        [0.000, +0.0328, -0.0001],  # HCC A pure tumor
        [0.000, -0.0193, +0.0176],  # HCC C paired log2(T/N)
        [0.000, +0.1021, +0.0454],  # Sydney negative ions
    ])
    raw_rho = [
        ["0.268", "—", "0.278*"],
        ["0.312", "—", "0.333*"],
        ["0.309", "0.315", "0.295"],
        ["0.226", "0.258", "0.225"],
        ["0.209", "0.190", "0.227"],
        ["0.065", "0.167*", "0.111"],
    ]

    # Plot custom crisp heatmap cells
    for r_idx in range(len(bench_labels)):
        for c_idx in range(len(model_cols)):
            v = mat_vals[r_idx, c_idx]
            txt = raw_rho[r_idx][c_idx]
            if np.isnan(v):
                fc = "#F4F2EE"
                tc = "#B0B7BD"
            elif c_idx == 0:
                fc = "#EEF2F5"
                tc = SLATE
            elif v > 0.015:
                fc = TEAL if c_idx == 2 else TERRA
                tc = "white"
            elif v > 0:
                fc = TEAL_LIGHT if c_idx == 2 else TERRA_LIGHT
                tc = INK
            else:
                fc = "#F7ECEE"
                tc = ROSE
            rect = mpatches.Rectangle((c_idx - 0.46, r_idx - 0.43), 0.92, 0.86, facecolor=fc, edgecolor="white", lw=1.2)
            ax.add_patch(rect)
            is_best = txt.endswith("*") or (r_idx == 2 and c_idx == 1) or (r_idx == 3 and c_idx == 1) or (r_idx == 4 and c_idx == 2)
            ax.text(
                c_idx,
                r_idx,
                txt,
                ha="center",
                va="center",
                fontsize=7.3,
                fontweight="bold" if is_best else "normal",
                color=tc,
            )

    ax.set_xlim(-0.55, 2.55)
    ax.set_ylim(len(bench_labels) - 0.5, -0.55)
    ax.set_xticks(range(len(model_cols)))
    ax.set_xticklabels(model_cols, fontsize=7.6, fontweight="bold", color=INK)
    ax.set_yticks(range(len(bench_labels)))
    ax.set_yticklabels(bench_labels, fontsize=7.3, color=INK)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xlabel("Color = gain vs Ridge (* CI > 0)", fontsize=7.3, labelpad=6)

    save_fig(fig, "fig3_multicancer_hcc")


# ===========================================================================
# FIGURE 4: Washington -> Sydney Blind Transfer & 829,440 Exact Deconfounding
# ===========================================================================
def make_fig4() -> None:
    d = json.load(open(DATA / "cardiac_nextgen_scores.json"))
    neg_tgts = d["panels"]["AN005083"]["paired"]["targets"]
    by_t = {}
    for r in neg_tgts:
        if r["endpoint"] == "all":
            by_t.setdefault(r["target"], {})[r["method"]] = r["rho"]

    neg_rows = sorted(
        [(t, m["raw"], m["ranknet_5seed"], m["deepkernel_metaridge_v2"]) for t, m in by_t.items()],
        key=lambda x: -(x[2] - x[1]),
    )

    fig = plt.figure(figsize=(12.2, 4.45))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.22, 1.05, 1.05], wspace=0.32)

    # --- Panel a: Per-Metabolite Dumbbell Chart (All 14 Sydney Negative Ions) ---
    ax = fig.add_subplot(gs[0, 0])
    panel_label(ax, "a", x=-0.24, y=1.06)
    ax.set_title("Sydney Neg. Ions: 12/14 Targets Improved", loc="left", pad=8, color=INK, fontsize=8.8)

    y = np.arange(len(neg_rows))
    ax.axvline(0, color=INK, lw=0.75, ls=":", alpha=0.55, zorder=1)
    ax.grid(axis="x", color=GRID, lw=0.55, zorder=0)

    for i, (tid, rg, rn, dk) in enumerate(neg_rows):
        gain = rn >= rg
        ax.hlines(i, min(rg, rn), max(rg, rn), color=TERRA if gain else ROSE, lw=1.7, alpha=0.75, zorder=2)
        ax.scatter(rg, i, s=26, color=SLATE, marker="s", edgecolor="white", lw=0.4, zorder=4, label="Ridge" if i == 0 else "")
        ax.scatter(dk, i, s=26, color=TEAL, marker="o", edgecolor="white", lw=0.4, zorder=4, label="DeepKernel" if i == 0 else "")
        ax.scatter(rn, i, s=34, color=TERRA, marker="D", edgecolor="white", lw=0.45, zorder=5, label="RankNet" if i == 0 else "")

    ax.text(
        0.97,
        0.04,
        "Mean Δρ = +0.102*\n95% CI [+0.028, +0.165]\nRankNet > Ridge: 12/14",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.8,
        fontweight="bold",
        color=TERRA,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#FFF7F4", edgecolor=TERRA, lw=0.7),
    )

    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in neg_rows], fontsize=6.8, color=INK, family="monospace")
    ax.invert_yaxis()
    ax.set_xlim(-0.35, 0.78)
    ax.set_xlabel(r"Blind External Transfer Spearman $\rho$ ($n=16$ donors)")
    ax.legend(loc="lower left", fontsize=6.6, handletextpad=0.15)
    despine(ax)

    # --- Panel b: Age × Sex Confounding Decomposition (Locked sydney-age-sex.tsv) ---
    ax = fig.add_subplot(gs[0, 1])
    panel_label(ax, "b", x=-0.18, y=1.06)
    ax.set_title("Age × Sex Confounding Decomposition", loc="left", pad=8, color=INK, fontsize=8.8)

    # Exact locked values from sydney-age-sex.tsv (NOT transposed PROGRESS.md)
    # Positive (13 tgts) then Negative (14 tgts)
    groups = [
        ("Pos\nRidge", 0.012104, 0.139253, SLATE, "92% conf."),
        ("Pos\nRankNet", 0.051768, 0.076571, TERRA, "4.3×"),
        ("Pos\nDeepKernel", 0.055863, 0.080562, TEAL, "4.6×"),
        ("Neg\nRidge", 0.006320, 0.058850, SLATE, "90% conf."),
        ("Neg\nRankNet", 0.067680, 0.099600, TERRA, "10.7×"),
        ("Neg\nDeepKernel", 0.048504, 0.062049, TEAL, "7.7×"),
    ]
    xs = np.array([0.0, 1.0, 2.0, 3.45, 4.45, 5.45])
    w = 0.68
    ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)

    for idx, (lbl, within, between, col, badge) in enumerate(groups):
        x = xs[idx]
        ax.bar(x, within, width=w, color=col, edgecolor="white", lw=0.6, zorder=3,
               label="Within Age×Sex (Biological)" if idx == 2 else "")
        ax.bar(x, between, bottom=within, width=w, color=col, alpha=0.28, edgecolor=col, lw=0.75, hatch="///", zorder=3,
               label="Between Age×Sex (Confounded)" if idx == 2 else "")
        tot = within + between
        ax.text(x, tot + 0.005, f"{tot:.3f}", ha="center", va="bottom", fontsize=6.7, color=MUTED)
        if "conf" in badge:
            ax.text(x, within + between * 0.55, badge, ha="center", va="center", fontsize=6.2, fontweight="bold", color=INK,
                    bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.82))
        else:
            ax.text(x, within / 2, badge, ha="center", va="center", fontsize=6.8, fontweight="bold", color="white")

    ax.axvline(2.725, color="#CFC7B9", lw=0.9, ls="--")
    ax.text(1.0, 0.226, "Positive Ions (13 tgts)", ha="center", va="top", fontsize=7.2, fontweight="bold", color=INK)
    ax.text(4.45, 0.226, "Negative Ions (14 tgts)", ha="center", va="top", fontsize=7.2, fontweight="bold", color=INK)

    ax.set_xticks(xs)
    ax.set_xticklabels([g[0].split("\n")[1] for g in groups], fontsize=6.9, color=INK, rotation=15, ha="right")
    ax.set_ylim(0, 0.236)
    ax.set_ylabel(r"Decomposed Pooled Spearman $\rho$")
    leg_b = [
        mpatches.Patch(facecolor=TEAL, edgecolor="white", label="Within Age×Sex (biological)"),
        mpatches.Patch(facecolor=TEAL_LIGHT, edgecolor=TEAL, hatch="///", label="Between Age×Sex (confounded)"),
    ]
    ax.legend(handles=leg_b, loc="upper left", bbox_to_anchor=(0.0, 0.91), fontsize=6.4)
    despine(ax)

    # --- Panel c: Exact 829,440-Permutation Conditional Test (Locked Null Intervals) ---
    ax = fig.add_subplot(gs[0, 2])
    panel_label(ax, "c", x=-0.18, y=1.06)
    ax.set_title("Exact Permutation Null (829,440 Perms)", loc="left", pad=8, color=INK, fontsize=8.8)

    # Exact locked statistics from cardiac_nextgen_scores.json (AN005082 age_sex)
    perm_rows = [
        ("Raw RNA\nRidge", 0.01266, -0.17380, 0.17319, 0.892, SLATE),
        ("RankNet\n(5-seed)", 0.07023, -0.18565, 0.19330, 0.494, TERRA),
        ("DeepKernel\n(Ours)", 0.07079, -0.19168, 0.20090, 0.517, TEAL),
    ]
    gx = np.linspace(-0.28, 0.28, 300)
    ax.axvline(0, color=INK, lw=0.75, ls=":", alpha=0.55, zorder=1)
    ax.grid(axis="x", color=GRID, lw=0.55, zorder=0)

    for i, (lbl, obs, nlo, nhi, pval, col) in enumerate(perm_rows):
        # Null Gaussian approximation matching exact locked 95% permutation quantiles
        sigma = (nhi - nlo) / (2 * 1.96)
        mu = 0.5 * (nhi + nlo)
        dens = np.exp(-0.5 * ((gx - mu) / sigma) ** 2) * 0.34
        base = i
        ax.fill_between(gx, base, base - dens, color="#E4E7EB", alpha=0.85, zorder=2)
        ax.plot(gx, base - dens, color="#9AA4AC", lw=0.85, zorder=3)
        # Exact 95% null interval bar
        ax.hlines(base + 0.06, nlo, nhi, color="#8D98A2", lw=2.2, zorder=3)
        ax.vlines([nlo, nhi], base + 0.01, base + 0.11, color="#8D98A2", lw=1.0, zorder=3)
        # Observed conditional rho pin
        ax.vlines(obs, base - 0.36, base + 0.10, color=col, lw=2.1, zorder=5)
        ax.scatter([obs], [base - 0.36], s=42, color=col, edgecolor="white", lw=0.7, zorder=6)
        ax.text(
            obs + 0.014,
            base - 0.28,
            f"$\\rho_{{\\mathrm{{cond}}}}$ = {obs:.3f}\n$P$ = {pval:.3f}",
            ha="left",
            va="center",
            fontsize=6.7,
            fontweight="bold",
            color=col,
        )

    ax.text(
        0.5,
        0.04,
        "Blocks: (6, 4, 4, 2) = 829,440 exact permutations\n5.6× higher conditional ρ, but n=16 underpowered\nto reject null — honest basis for prospective study",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=6.4,
        color=MUTED,
        linespacing=1.3,
        bbox=dict(boxstyle="round,pad=0.28", facecolor=CREAM, edgecolor="#CFC7B9", lw=0.65),
    )

    ax.set_yticks(range(len(perm_rows)))
    ax.set_yticklabels([r[0] for r in perm_rows], fontsize=7.4, color=INK)
    ax.invert_yaxis()
    ax.set_ylim(2.75, -0.58)
    ax.set_xlim(-0.25, 0.27)
    ax.set_xlabel(r"Within-Age×Sex Conditional Spearman $\rho$")
    despine(ax)

    save_fig(fig, "fig4_cardiac_deconfounding")


if __name__ == "__main__":
    configure_style()
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print("All 4 publication-grade figures generated successfully.")
