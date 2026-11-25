"""Source-specific raw-RNA Ridge on the exact v7.1 development folds."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from data_pipeline.download import file_digest
from metacompass.v6_baselines import STRENGTHS, features, kernel_predict, kernels
from metacompass.v71_data import json_write
from metacompass.v71_train import Dataset, correlation


def run(data, x):
    results = {}
    for name, panel in data.panels.items():
        if panel.task not in {"abundance", "dependency"}:
            continue
        y = panel.targets if panel.task == "abundance" else panel.targets[:, data.task_indices["dependency"]]
        donors = data.donors[panel.row]
        f, q = panel.fit, panel.query
        division = np.array([hashlib.sha256(f"v71-ridge/{d}".encode()).digest()[0] < 51 for d in donors[f]])
        inner_fit, inner_select = f[~division], f[division]
        selected = np.isfinite(y[inner_fit]).sum(0) >= 8
        scored = []
        for view in ("rank", "log"):
            train, query, _ = features(x[panel.row[inner_fit]], x[panel.row[inner_select]], view)
            gram, cross = kernels(train, query, "linear")
            path = kernel_predict(gram, cross, y[inner_fit], np.repeat(name, len(inner_fit)),
                                  donors[inner_fit], selected, STRENGTHS, minimum=8)
            for penalty, prediction in path.items():
                score = correlation(y[inner_select], prediction, minimum=4)["rho"]
                if score is not None:
                    scored.append((score, penalty, view))
        if not scored:
            raise ValueError(f"No Ridge validation targets in {name}")
        score, penalty, view = max(scored)
        train, query, good_genes = features(x[panel.row[f]], x[panel.row[q]], view)
        gram, cross = kernels(train, query, "linear")
        support = np.isfinite(y[f]).sum(0) >= 8
        final = kernel_predict(gram, cross, y[f], np.repeat(name, len(f)), donors[f], support, (penalty,), minimum=8)
        outcome = final[penalty]
        entry = {"validation": score, "selected_view": view, "penalty": penalty, "features": len(good_genes),
                 "overall": correlation(y[q], outcome), "fit_donors": len(set(donors[f]))}
        if panel.task == "abundance":
            entry.update({status: correlation(y[q], outcome, data.status == status)
                          for status in ("mapped", "unmapped", "ambiguous")})
        else:
            means = np.divide(np.nansum(y[f], 0), np.isfinite(y[f]).sum(0).clip(1))
            entry["per_gene_mean"] = correlation(y[q], np.broadcast_to(means, (len(q), len(means))))
        results[name] = entry
        print(name, entry["overall"], flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    data = Dataset(args.prepared, None, raw_only=True)
    bulk = args.prepared / "bulk.npy"
    if file_digest(bulk) != data.receipt["sha256"][bulk.name]:
        raise ValueError("RNA checksum mismatch")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(args.threads):
        result = {
            "bulk_aligned": run(data, np.load(bulk, mmap_mode="r")),
            "GEM_only": run(data, data.x),
            "prepared_sha256": data.digest,
        }
    json_write(args.out, result)


if __name__ == "__main__":
    main()
