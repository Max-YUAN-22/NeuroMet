"""Run the NeuroMet CosMx pilot on downloaded GEO tables and images.

Dependencies: numpy, pandas, scipy, matplotlib. Keep GEO data outside Git.
"""
import argparse
import gzip
import json
from pathlib import Path
import tarfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.spatial import cKDTree


CELL_MARKERS = {
    "Microglia": ["P2ry12", "Tmem119", "Cx3cr1", "Csf1r", "C1qb", "C1qc"],
    "Astrocytes": ["Aldh1l1", "Aldoc", "Aqp4", "Slc1a2", "Slc1a3", "Glul"],
    "Oligodendrocytes": ["Mag", "Mog", "Mobp", "Olig2"],
    "Neurons": ["Rbfox3", "Syt1", "Slc17a7", "Gad1", "Gad2"],
    "Vascular": ["Pecam1", "Cldn5", "Kdr", "Rgs5", "Pdgfrb"],
    "OPCs": ["Pdgfra", "Vcan", "Sox6", "Olig2"],
}
CELL_TYPES = ("Microglia", "Astrocytes")
ENDPOINTS = ("Complement", "Glial lipid state", "Hexb")
COLORS = {"WT": "#6b82a0", "App": "#b54d40"}
KEYS = ["fov", "cell_ID"]


def read_csv(path):
    # Early GEO deposit uses compressed tar members despite the .csv.gz suffix.
    with gzip.open(path, "rb") as stream:
        prefix = stream.read(520)
    if prefix[257:262] == b"ustar":
        with tarfile.open(path, "r:gz") as archive:
            files = [member for member in archive.getmembers() if member.isfile()]
            if len(files) != 1:
                raise ValueError(f"Expected one CSV in {path}, got {len(files)}")
            return pd.read_csv(archive.extractfile(files[0]))
    return pd.read_csv(path)


def path_for(root, accession, suffix):
    matches = sorted(root.glob(f"{accession}*{suffix}"))
    if len(matches) != 1:
        raise ValueError(f"Expected one {suffix} for {accession}, got {matches}")
    return matches[0]


def dataset_samples(soft):
    samples = {}
    for line in gzip.open(soft, "rt"):
        key, _, value = line.rstrip().partition(" = ")
        if key == "^SAMPLE":
            sample = samples.setdefault(value, {})
        elif key == "!Sample_title":
            sample["title"] = value
        elif key == "!Sample_characteristics_ch1":
            name, _, field = value.partition(": ")
            sample[name.strip().lower()] = field
    return samples


def section_labels(positions, accession):
    points = positions[["x_global_px", "y_global_px"]].to_numpy()
    tree = linkage(points, method="single")
    labels = cut_tree(tree, n_clusters=2).ravel()
    # The largest linkage separates two disconnected tissue sections in each capture.
    gap_ratio = tree[-1, 2] / tree[-2, 2]
    if gap_ratio < 1.45 or min(np.bincount(labels)) < 4:
        raise ValueError(f"{accession}: cannot separate two tissue groups ({gap_ratio:.2f})")
    if positions.loc[labels == 0, "fov"].min() > positions.loc[labels == 1, "fov"].min():
        labels = 1 - labels
    mapping = dict(zip(positions.fov, [f"{accession}-{chr(65 + value)}" for value in labels]))
    return mapping, gap_ratio


def load_capture(root, accession, panel, cell_markers):
    expression = read_csv(path_for(root, accession, "exprMat_file.csv.gz"))
    metadata = read_csv(path_for(root, accession, "metadata_file.csv.gz"))
    positions = read_csv(path_for(root, accession, "fov_positions_file.csv.gz"))
    label, gap = section_labels(positions, accession)
    panel_counts = expression.drop(columns=KEYS)
    probe_cols = [gene for gene in panel_counts if gene.startswith("NegPrb")]
    counts = panel_counts.drop(columns=probe_cols)
    libraries = counts.sum(axis=1).to_numpy()
    negative = panel_counts[probe_cols].sum(axis=1).to_numpy()
    markers = sorted(set(sum(cell_markers.values(), [])))
    normalized = np.log1p(1000 * counts[markers].to_numpy() / np.maximum(libraries[:, None], 1))
    marker_matrix = pd.DataFrame(normalized, columns=markers)
    scores = np.column_stack([marker_matrix[genes].mean(axis=1) for genes in cell_markers.values()])
    detected = np.column_stack([(counts[genes] > 0).sum(axis=1) for genes in cell_markers.values()])
    ranked = scores.argsort(axis=1)
    best = ranked[:, -1]
    idx = np.arange(len(libraries))
    confident = (detected[idx, best] >= 2) & (scores[idx, best] - scores[idx, ranked[:, -2]] >= 0.10)
    cells = expression[KEYS].copy()
    cells["Cell type"] = np.where(confident, np.array(list(cell_markers))[best], "Unassigned")
    cells["total"] = libraries
    cells["neg"] = negative
    endpoints = dict(panel, **{"Negative probes": probe_cols})
    to_keep = sorted(set(sum(endpoints.values(), [])))
    cells[to_keep] = panel_counts[to_keep]
    cells = cells[cells.cell_ID > 0].merge(metadata, on=KEYS, validate="one_to_one")
    cells["Mouse"] = cells.fov.map(label)
    upper_area = 5 * np.exp(np.log(cells.Area[cells.Area > 0]).mean())
    passes = (cells.total >= 20) & (cells.Area > 0) & (cells.Area <= upper_area)
    cells = cells[passes].copy()
    audit = {"capture": accession, "qc_cells": len(cells), "split_gap_ratio": float(gap),
             "fovs_by_section": {mouse: sorted(k for k, v in label.items() if v == mouse)
                                 for mouse in sorted(set(label.values()))},
             "cell_types": cells["Cell type"].value_counts().to_dict()}
    return cells, audit, endpoints


def summarize(cells, endpoints):
    target_genes = sorted(set(sum(endpoints.values(), [])))
    summed = cells[target_genes].sum(axis=0)
    scaled = np.log2(1 + 1e6 * summed / cells.total.sum())
    return {endpoint: float(scaled[genes].mean()) for endpoint, genes in endpoints.items()}


def load_author_annotations(path):
    columns = ["Run_Tissue_name", "fov", "cell_ID", "brain_ID", "cell_types_rc", "genotype", "age"]
    if path.suffix.lower() == ".rds":
        # Read the original Seurat metadata without converting expression or image slots.
        import rdata

        entry = rdata.parser.parse_file(path).object.attributes
        while entry is not None and entry.value is not None:
            tag = entry.tag.referenced_object or entry.tag
            value, entry = entry.value
            if tag.value.value == b"meta.data":
                author = rdata.conversion.convert(value)[columns].copy()
                break
        else:
            raise ValueError(f"No meta.data slot in {path}")
    else:
        author = pd.read_csv(path, usecols=columns)
    ids = author.cell_ID.str.extract(r"^c_\d+_(\d+)_(\d+)$").astype(int)
    if not ids[0].eq(author.fov).all():
        raise ValueError("Author cell IDs disagree with the FOV column")
    author["cell_ID"] = ids[1]
    return author


def join_author_capture(cells, author, capture, genotype, age):
    subset = author[author.Run_Tissue_name == capture]
    expected_genotype = "WT" if genotype == "WT" else "AD"
    expected_age = {"3-4": "4m", "6-8": "8m"}[age]
    if set(subset.genotype) != {expected_genotype} or set(subset.age) != {expected_age}:
        raise ValueError(f"GEO and author stage or genotype disagree for {capture}")
    joined = cells.merge(subset[[*KEYS, "brain_ID", "cell_types_rc"]],
                         on=KEYS, validate="one_to_one")
    if (len(joined) / len(subset) < .98 or joined.brain_ID.nunique() != 2
            or not joined.groupby("Mouse").brain_ID.nunique().eq(1).all()
            or not joined.groupby("brain_ID").Mouse.nunique().eq(1).all()):
        raise ValueError(f"Author cell and animal annotations failed to align for {capture}")
    joined["Mouse"] = joined.brain_ID
    joined["Cell type"] = joined.cell_types_rc.map({"MGL": "Microglia", "ASTRO": "Astrocytes"})
    return joined


def early_tables(root, soft, panel, cell_markers, author=None):
    rows, audit = [], []
    for accession, info in dataset_samples(soft).items():
        cells, cell_audit, endpoints = load_capture(root, accession, panel, cell_markers)
        genotype = "WT" if info["genotype"] == "WT" else "App"
        age = info["age"].split()[0]
        cell_audit.update(age=age, genotype=genotype, title=info["title"])
        if author is not None:
            filename = path_for(root, accession, "metadata_file.csv.gz").name
            capture = filename.split("_", 1)[1].removesuffix("_metadata_file.csv.gz")
            cells = join_author_capture(cells, author, capture, genotype, age)
            cell_audit.update(author_matched_cells=len(cells), author_mice=sorted(cells.Mouse.unique()))
            endpoints.update({f"gene:{gene}": [gene] for gene in sorted(set(sum(panel.values(), [])))})
        audit.append(cell_audit)
        for (mouse, cell_type), group in cells.groupby(["Mouse", "Cell type"]):
            if cell_type not in CELL_TYPES or len(group) < 20:
                continue
            rows.append({"Mouse": mouse, "Capture": accession, "Cell type": cell_type,
                         "Genotype": genotype, "Age": age, "Cells": len(group),
                         **summarize(group, endpoints)})
    return pd.DataFrame(rows), audit


def late_distances(cells, cutoff):
    """Distance to spatially clustered, high-MOAB-2 cell centroids in the same field."""
    xy = cells[["CenterX_local_px", "CenterY_local_px"]].to_numpy() * 510 / 4256
    high = cells["Mean.BetaAmyloid"].to_numpy() >= cutoff
    if high.sum() < 4:
        return np.full(len(xy), np.inf), high, 0
    seeds = xy[high]
    cluster = cKDTree(seeds).query(seeds, k=4)[0][:, -1] <= 32
    if not cluster.any():
        return np.full(len(xy), np.inf), high, 0
    return cKDTree(seeds[cluster]).query(xy)[0], high, int(cluster.sum())


def late_tables(root, soft, panel, cell_markers, quantile, near, far, trim_negative):
    rows, audit, rate_rows = [], [], []
    for accession, info in dataset_samples(soft).items():
        cells, cell_audit, endpoints = load_capture(root, accession, panel, cell_markers)
        all_genes = sorted(set(sum(endpoints.values(), [])))
        fields = []
        for fov, group in cells.groupby("fov"):
            group = group.copy()
            cutoff = max(group["Mean.BetaAmyloid"].quantile(quantile),
                         cells["Mean.BetaAmyloid"].quantile(.8))
            d, high, n_seeds = late_distances(group, cutoff)
            fields.append({"fov": int(fov), "clustered_high_Aβ_cells": n_seeds})
            if n_seeds == 0:
                continue
            group["Amyloid zone"] = np.select(
                [(d > 2) & (d <= near) & ~high, (d >= far) & (d <= 120) & ~high],
                ["Near", "Far"], default="Omit")
            if trim_negative:
                probe_rate = group.neg / group.total
                group = group[probe_rate <= probe_rate.quantile(.9)]
            for cell_type in CELL_TYPES:
                selected = group[group["Cell type"] == cell_type]
                near_cells = selected[selected["Amyloid zone"] == "Near"]
                far_cells = selected[selected["Amyloid zone"] == "Far"]
                if min(len(near_cells), len(far_cells)) < 2:
                    continue
                a = summarize(near_cells, endpoints)
                b = summarize(far_cells, endpoints)
                rows.append({"Mouse": selected.Mouse.iloc[0], "Capture": accession,
                             "Cell type": cell_type, "Field": fov, "Near n": len(near_cells),
                             "Far n": len(far_cells), "Aβ anchors": n_seeds,
                             **{key: a[key] - b[key] for key in endpoints}})
                lib_a, lib_b = near_cells.total.sum(), far_cells.total.sum()
                # Matched stratum counts on the same effective transcript exposure.
                rate_rows.append({
                    "Mouse": selected.Mouse.iloc[0], "Cell type": cell_type,
                    "Field": fov, "Near n": len(near_cells), "Far n": len(far_cells),
                    "a": near_cells[all_genes].sum() * lib_b / (lib_a + lib_b),
                    "b": far_cells[all_genes].sum() * lib_a / (lib_a + lib_b),
                })
        cell_audit.update(title=info["title"], marker_fields=fields,
                          marker_quantile=quantile, near_um=near, far_um=far,
                          trim_negative=trim_negative)
        audit.append(cell_audit)
    effects = []
    if not rate_rows:
        return pd.DataFrame(rows), pd.DataFrame(effects), audit
    for (mouse, cell_type), matches in pd.DataFrame(rate_rows).groupby(["Mouse", "Cell type"]):
        if len(matches) < 3 or min(matches["Near n"].sum(), matches["Far n"].sum()) < 12:
            continue
        a = pd.DataFrame(matches["a"].tolist()).sum()
        b = pd.DataFrame(matches["b"].tolist()).sum()
        score = np.log2((a + .5) / (b + .5))
        effects.append({"Mouse": mouse, "Cell type": cell_type,
                        "Fields": len(matches), "Near cells": matches["Near n"].sum(),
                        "Far cells": matches["Far n"].sum(),
                        **{key: float(score[v].mean()) for key, v in endpoints.items()},
                        **{f"gene:{gene}": float(score[gene]) for gene in sorted(set(sum(panel.values(), [])))}})
    return pd.DataFrame(rows), pd.DataFrame(effects), audit


def style_axis(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e2e6eb", alpha=.7, zorder=0)
    ax.set_axisbelow(True)


def plot_early(early, out, author_labels=False):
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.5), sharex=True)
    for i, cell_type in enumerate(CELL_TYPES):
        for j, endpoint in enumerate(ENDPOINTS):
            ax = axes[i, j]
            for k, genotype in enumerate(("WT", "App")):
                for a, age in enumerate(("3-4", "6-8")):
                    subset = early[(early["Cell type"] == cell_type) &
                                   (early.Genotype == genotype) & (early.Age == age)]
                    center = a + (-.16 if k == 0 else .16)
                    offsets = np.linspace(-.07, .07, len(subset))
                    color = COLORS[genotype]
                    ax.scatter(center + offsets, subset[endpoint], color=color, s=33,
                               zorder=3, linewidths=.7, edgecolor="white")
                    if len(subset):
                        ax.hlines(subset[endpoint].mean(), center-.115, center+.115,
                                  color=color, lw=2, zorder=3)
            ax.set_xticks([0, 1], ["3–4 mo", "6–8 mo"])
            ax.set_title(f"{cell_type} · {endpoint}", fontsize=11, loc="left")
            style_axis(ax)
            if not j:
                ax.set_ylabel("Pseudobulk mean log₂(CPM + 1)")
    fig.suptitle("Early glial RNA in AppNL-G-F posterior cortex", x=.075, ha="left",
                 fontsize=20, fontweight="bold")
    unit = "author-identified mouse" if author_labels else "inferred mouse section"
    fig.text(.075, .92, f"GSE318590 · WT (blue) and AppNL-G-F (red) · one point per {unit}",
             fontsize=11, color="#425068")
    annotation = "Author cell classes." if author_labels else "Marker-defined cell classes."
    fig.text(.075, .02, f"{annotation} Capture/run and genotype are confounded. "
             "Horizontal marks are group means.", fontsize=9, color="#425068")
    fig.subplots_adjust(left=.075, right=.975, top=.865, bottom=.10, wspace=.30, hspace=.30)
    fig.savefig(out, dpi=215, bbox_inches="tight")
    plt.close(fig)


def plot_late(per_mouse, out, near, far):
    endpoints = (*ENDPOINTS, "Negative probes")
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.8), sharey=True)
    palette = ["#35627b", "#6c947f", "#ad614c", "#7c6193"]
    mice = sorted(per_mouse.Mouse.unique())
    for ax, cell_type in zip(axes, CELL_TYPES):
        data = per_mouse[per_mouse["Cell type"] == cell_type].set_index("Mouse")
        for i, mouse in enumerate(mice):
            if mouse not in data.index:
                continue
            offset = (i - (len(mice)-1)/2) * .102
            ax.scatter(np.arange(len(endpoints))+offset, data.loc[mouse,list(endpoints)],
                       color=palette[i], s=43 if i % 2 == 0 else 37, edgecolor="white",
                       marker="o" if i % 2 == 0 else "D", linewidths=.65, label=mouse, zorder=4)
        ax.axhline(0, color="#758293", lw=.9)
        ax.set_xticks(range(len(endpoints)), ["Complement", "Glial lipid\nstate", "Hexb", "Negative\nprobes"])
        ax.set_title(f"{cell_type}  ·  n = {len(data)} mice", loc="left", fontsize=13)
        style_axis(ax)
    axes[0].set_ylabel("Near vs far stratified log₂ rate ratio")
    handles = [Line2D([], [], linestyle="none", marker="o" if i % 2 == 0 else "D",
                      color=palette[i], markersize=6, label=mouse)
               for i, mouse in enumerate(mice)]
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(.53, .067),
               frameon=False, fontsize=9)
    fig.suptitle("Glial RNA near high-amyloid staining at 18 months", x=.075, ha="left",
                 fontsize=20, fontweight="bold")
    fig.text(.075, .89, "GSE263791 · field-matched comparisons · each point is one inferred mouse",
             fontsize=10, color="#425068")
    fig.text(.075, .028, f"Near: 2–{near:g} µm. Far: {far:g}–120 µm. Distance is measured to clustered high-MOAB-2 cell centroids.",
             fontsize=9, color="#425068")
    fig.subplots_adjust(left=.08, right=.975, top=.79, bottom=.25, wspace=.15)
    fig.savefig(out, dpi=215, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--soft-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--author-annotations", type=Path,
                        help="GSE318590 Seurat .rds (requires rdata) or its exported metadata CSV")
    parser.add_argument("--part", choices=("early", "late", "both"), default="both")
    parser.add_argument("--quantile", type=float, default=.90)
    parser.add_argument("--trim-negative", action="store_true")
    parser.add_argument("--omit-complement-markers", action="store_true")
    parser.add_argument("--near", type=float, default=35)
    parser.add_argument("--far", type=float, default=55)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if not (0.8 <= args.quantile < 1 and 2 < args.near < args.far < 120):
        parser.error("Require .8 ≤ quantile < 1 and 2 < near < far < 120 µm")
    original = json.loads((Path(__file__).parents[1] / "configs/neuromet/stage_gene_panel.json").read_text())["programs"]
    series = "GSE318590" if args.part == "early" else "GSE263791"
    accession = next(iter(dataset_samples(args.soft_dir / f"{series}_family.soft.gz")))
    example = path_for(args.data, accession, "exprMat_file.csv.gz")
    columns = set(read_csv(example).columns)
    genes = lambda program: [gene for gene in original[program] if gene in columns]
    panel = {"Complement": genes("complement"), "Glial lipid state": genes("glial_lipid_state"),
             "Hexb": ["Hexb"]}
    cell_markers = CELL_MARKERS.copy()
    if args.omit_complement_markers:
        cell_markers["Microglia"] = [g for g in cell_markers["Microglia"] if g not in {"C1qb", "C1qc"}]
    audit = {}
    if args.part in ("early", "both"):
        author = load_author_annotations(args.author_annotations) if args.author_annotations else None
        early, audit["early"] = early_tables(args.data, args.soft_dir / "GSE318590_family.soft.gz",
                                            panel, cell_markers, author)
        version = "author-annotated" if author is not None else "pilot"
        early.to_csv(args.output / f"gse318590-{version}-mouse-scores.csv", index=False)
        plot_early(early, args.output / "gse318590-early-glial-rna.png", author_labels=author is not None)
        means = early.groupby(["Age", "Cell type", "Genotype"])[list(ENDPOINTS)].mean()
        print("Early App minus WT\n", (means.xs("App",level="Genotype")-means.xs("WT",level="Genotype")).round(3))
    if args.part in ("late", "both"):
        fields, per_mouse, audit["late"] = late_tables(args.data, args.soft_dir / "GSE263791_family.soft.gz",
                                            panel, cell_markers, args.quantile, args.near, args.far,
                                            args.trim_negative)
        fields.to_csv(args.output / "gse263791-pilot-field-contrasts.csv", index=False)
        if not per_mouse.empty:
            plot_late(per_mouse, args.output / "gse263791-plaque-proximity.png", args.near, args.far)
            per_mouse.to_csv(args.output / "gse263791-pilot-mouse-contrasts.csv", index=False)
            print("Late mouse effects\n", per_mouse.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    pd.json_normalize(audit.get("early", []) + audit.get("late", [])).to_json(
        args.output / f"cosmx-{args.part}-capture-audit.json", orient="records", indent=2)
    (args.output / "cosmx-panel.json").write_text(json.dumps(
        {"panel": panel, "cell_markers": cell_markers}, indent=2) + "\n")


if __name__ == "__main__":
    main()
