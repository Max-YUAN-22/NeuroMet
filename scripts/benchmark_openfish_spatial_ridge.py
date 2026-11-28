"""Compare coordinate and targeted RNA Ridge models on held spatial blocks."""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from audit_openfish_pairs import read_labels


ALPHA = 100.0
BUFFER_FRACTION = 0.04


def read_inputs(source, group):
    stem = f"9AA_20_6_{group}"
    with h5py.File(source / f"{stem}_transferFISH.h5ad") as fish, h5py.File(
        source / f"{stem}_transferMALDI.h5ad"
    ) as maldi:
        coords = fish["obsm/spatial"][:]
        if (not np.array_equal(read_labels(fish["obs"]), read_labels(maldi["obs"]))
                or not np.array_equal(coords, maldi["obsm/spatial"][:])):
            raise ValueError(f"RNA and MALDI axes disagree for {group}")
        csr = fish["X"]
        rna = np.zeros(tuple(csr.attrs["shape"]), dtype=float)
        row = np.repeat(np.arange(len(coords)), np.diff(csr["indptr"][:]))
        np.add.at(rna, (row, csr["indices"][:]), csr["data"][:])
        area = maldi["obs/total_sampling_area"][:]
        y = maldi["X"][:]
        if (not all(np.isfinite(values).all() for values in (rna, coords, area, y))
                or np.any(area <= 0) or np.any(y < 0)):
            raise ValueError(f"Invalid expression, coordinates, sampling area or ion intensity for {group}")
        y /= area[:, None]
        np.log1p(y, out=y)
    return rna, coords, y


def ridge_predict(features, y, train, test):
    x_train = features[train]
    center = x_train.mean(axis=0)
    scale = x_train.std(axis=0)
    scale[scale == 0] = 1
    x_train = (x_train - center) / scale
    x_test = (features[test] - center) / scale
    y_train = y[train]
    y_mean = y_train.mean(axis=0)
    gram = np.einsum("ji,jk->ik", x_train, x_train)
    gram.flat[::len(center) + 1] += ALPHA
    rhs = np.einsum("ji,jk->ik", x_train, y_train - y_mean)
    weights = np.linalg.solve(gram, rhs)
    return np.einsum("ij,jk->ik", x_test, weights) + y_mean


def benchmark(source, group, buffer_fraction):
    rna, coords, y = read_inputs(source, group)
    center = np.median(coords, axis=0)
    width = np.ptp(coords, axis=0)
    x, z = ((coords - center) / width).T
    coordinate_features = np.column_stack((x, z, x * x, x * z, z * z))
    features = {
        "coordinates": coordinate_features,
        "rna": rna,
        "rna_plus_coordinates": np.column_stack((rna, coordinate_features)),
    }
    sse = {name: np.zeros(y.shape[1]) for name in ("train_mean", *features)}
    folds = []
    quadrant_x = np.where(x >= 0, 1, -1)
    quadrant_z = np.where(z >= 0, 1, -1)
    for sign_x, sign_z in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
        test = (quadrant_x == sign_x) & (quadrant_z == sign_z)
        train = ~test & ((sign_x * x < -buffer_fraction) | (sign_z * z < -buffer_fraction))
        if not train.any() or not test.any():
            raise ValueError(f"Empty train or test block for {group}")
        expected = y[test]
        sse["train_mean"] += np.square(expected - y[train].mean(axis=0)).sum(axis=0)
        for name, data in features.items():
            sse[name] += np.square(expected - ridge_predict(data, y, train, test)).sum(axis=0)
        folds.append({"quadrant_signs": [sign_x, sign_z], "test_rows": int(test.sum()),
                      "train_rows": int(train.sum()), "buffer_rows": int((~test & ~train).sum())})
    valid = sse["train_mean"] > 0
    return {
        "spatial_rows": len(coords),
        "valid_mz_features": int(valid.sum()),
        "folds": folds,
        "median_relative_mse_reduction_vs_train_mean": {
            name: round(float(np.median(1 - errors[valid] / sse["train_mean"][valid])), 6)
            for name, errors in sse.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--buffer-fraction", type=float, default=BUFFER_FRACTION)
    args = parser.parse_args()
    if not 0 <= args.buffer_fraction < 0.5:
        parser.error("--buffer-fraction must fall in [0, 0.5)")
    report = {
        "status": "within_section_technical_benchmark",
        "alpha": ALPHA,
        "buffer_fraction": args.buffer_fraction,
        "target": "natural log1p of MALDI feature intensity divided by sampling area",
        "source": "https://zenodo.org/records/17659890",
        "sections": {
            label: benchmark(args.source_dir, label, args.buffer_fraction) for label in ("5xFAD", "Control")
        },
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["sections"], indent=2))


if __name__ == "__main__":
    main()
