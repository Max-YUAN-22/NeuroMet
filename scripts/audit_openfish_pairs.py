"""Verify paired OpenFISH RNA rows and spatial MALDI ion intensities."""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from audit_gse152506 import ROOT, sha256


ARCHIVE = "https://zenodo.org/records/17659890"
STAGE_PANEL = ROOT / "configs/neuromet/stage_gene_panel.json"


def read_labels(group):
    return group[group.attrs["_index"]].asstr()[:]


def summarize_pair(source_dir: Path, group: str, stage_genes: set) -> tuple:
    stem = f"9AA_20_6_{group}"
    paths = {
        "rna": source_dir / f"{stem}_transferFISH.h5ad",
        "maldi": source_dir / f"{stem}_transferMALDI.h5ad",
    }
    with h5py.File(paths["rna"]) as rna, h5py.File(paths["maldi"]) as maldi:
        rows = read_labels(rna["obs"])
        if len(set(rows)) != len(rows) or not np.array_equal(rows, read_labels(maldi["obs"])):
            raise ValueError(f"Row IDs do not pair uniquely in {stem}")
        coords = rna["obsm/spatial"][:]
        if not np.isfinite(coords).all() or not np.array_equal(coords, maldi["obsm/spatial"][:]):
            raise ValueError(f"Spatial coordinates do not pair in {stem}")
        genes = set(read_labels(rna["var"]))
        ions = set(read_labels(maldi["var"]))
        rna_matrix = rna["X"]
        rna_shape = tuple(rna_matrix.attrs["shape"]) if isinstance(rna_matrix, h5py.Group) else rna_matrix.shape
        areas = maldi["obs/total_sampling_area"][:]
        if (rna_shape != (len(rows), len(genes)) or maldi["X"].shape != (len(rows), len(ions))
                or len(areas) != len(rows)):
            raise ValueError(f"Expression or intensity matrix does not match its axes in {stem}")
        sample = rna["obs/Sample"]
        if isinstance(sample, h5py.Group):
            codes = sample["codes"][:]
            if np.any(codes < 0):
                raise ValueError(f"Missing RNA sample label in {stem}")
            sample_labels = set(sample["categories"].asstr()[:][codes])
        else:
            sample_labels = set(sample.asstr()[:])
    return {
        "source_files": {p.name: sha256(p) for p in paths.values()},
        "sample_labels": sorted(sample_labels),
        "paired_spatial_rows": len(rows),
        "rna_gene_count": len(genes),
        "stage_panel_genes_present": sorted(genes & stage_genes),
        "maldi_ion_features": len(ions),
        "mz_range": [min(map(float, ions)), max(map(float, ions))],
    }, genes, ions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    programs = json.loads(STAGE_PANEL.read_text(encoding="utf-8"))["programs"]
    stage_genes = {gene for genes in programs.values() for gene in genes}
    ad, ad_genes, ad_ions = summarize_pair(args.source_dir, "5xFAD", stage_genes)
    control, control_genes, control_ions = summarize_pair(args.source_dir, "Control", stage_genes)
    report = {
        "source": ARCHIVE,
        "source_archive": "processed.zip",
        "status": "paired_rows_verified",
        "stage_panel_gene_count": len(stage_genes),
        "5xFAD": ad,
        "Control": control,
        "common_rna_genes": len(ad_genes & control_genes),
        "identical_mz_label_count": len(ad_ions & control_ions),
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Verified {ad['paired_spatial_rows']} 5xFAD and "
          f"{control['paired_spatial_rows']} control RNA/MALDI row pairs.")


if __name__ == "__main__":
    main()
