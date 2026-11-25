"""Reconstruct common query Ridge for legacy capacity arms without refitting heads."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from data_pipeline.download import file_digest
from metacompass.metabolic_formal_baselines import load_panels
from metacompass.metabolic_formal_residual import choose_ridge, linear_paths
from metacompass.metabolic_program_data import nested_partition, target_scale
from metacompass.v71_data import json_write
from metacompass.v8_optimization import internal_donor_mask


def ridge_query(p, query):
    train = ~query
    x, y, d = p.x_fit[train], p.y_fit[train], p.fit_donors[train]
    view, penalty = choose_ridge(x, y, d, p.inherited_transform)[0]
    center, spread = target_scale(y, p.inherited_transform)
    y = (y - center) / spread
    truth = p.y_fit[query]
    if p.inherited_transform:
        y = np.clip(y, -8, 8)
        truth = np.clip(truth, center - 8 * spread, center + 8 * spread)
    pred = linear_paths(x, p.x_fit[query], y, d, view, (penalty,))[penalty]
    return p.fit_rows[query], truth, pred * spread + center


def rebase(arrays, axes, truth, anchor):
    if not np.array_equal(arrays["rows"], axes):
        raise ValueError("Capacity query rows do not match the frozen fold")
    prior = arrays["ridge"]
    staged = {k: arrays[k] for k in ("rows", "donor", "targets", "identity", "absolute")}
    staged.update(truth=truth, ridge=anchor)
    for key in arrays.files:
        if key.startswith(("pairwise_", "listwise_", "huber_")):
            staged[key] = anchor + (arrays[key] - prior)
    return staged


def run(release, scope, runs, source, destination):
    contract = json.loads((scope / "contract.json").read_text())
    strata = json.loads((scope / "target_strata.json").read_text())
    records = defaultdict(list)
    for path in sorted((runs / source).glob("*/*/residual/residual.json")):
        receipt = json.loads(path.read_text())
        records[int(receipt["encoder"]["nested"][0])].append((path, receipt))
    if not records:
        raise ValueError("No completed capacity arms")
    panels = list(load_panels(release, contract, strata, contract["evaluation_seed"], contract["evaluation_targets"]))
    with np.load(release / "prepared" / "split.npz", allow_pickle=False) as frozen:
        donors, held = frozen["donor"], frozen["held"]
    parent = ~(held | internal_donor_mask(donors, held))
    for outer, sources in records.items():
        query_mask = nested_partition(donors, parent, outer, 2, 0, 3019)[1]
        references = {p.name: ridge_query(p, query_mask[p.fit_rows]) for p, _ in panels
                      if query_mask[p.fit_rows].any() and any((src.parent / f"{p.name}.npz").exists()
                                                            for src, _ in sources)}
        for src, receipt in sources:
            dest = runs / destination / src.relative_to(runs / source).parent
            dest.mkdir(parents=True, exist_ok=True)
            for p, _ in panels:
                path = src.parent / f"{p.name}.npz"
                if path.is_file():
                    with np.load(path, allow_pickle=False) as values:
                        if not np.array_equal(values["targets"], p.targets):
                            raise ValueError(f"Capacity target axis changed for {p.name}")
                        np.savez_compressed(dest / path.name, **rebase(values, *references[p.name]))
            receipt["common_anchor_replay"] = {"source_receipt_sha256": file_digest(src),
                "calibration_correction": "original frozen head in assay units",
                "ridge_support": "all outer-training donors", "source_sha256": file_digest(Path(__file__))}
            json_write(dest / src.name, receipt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("release", "scope", "runs"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--source", default="capacity")
    parser.add_argument("--destination", default="capacity-rebased")
    opts = parser.parse_args()
    os.umask(0o077)
    with threadpool_limits(4):
        run(opts.release, opts.scope, opts.runs, opts.source, opts.destination)
