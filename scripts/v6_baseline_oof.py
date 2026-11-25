"""Replay the selected baseline's held-study development predictions for blending."""

import argparse
import json
from pathlib import Path

import numpy as np

from metacompass.v5_data import CAMP_DEVELOPMENT
from metacompass.v5_experiment import _assemble, _support
from metacompass.v6_baselines import (
    data_for_run, donor_hash, expert_predict, run_fold, stable_correlations, training_hash, wide_inputs,
)


def run(args):
    data, cohorts, keys = data_for_run(args)
    record = json.loads((args.output / "selection.json").read_text())
    if record["fixed_training_hashes"] != {c.name: training_hash(c) for c in cohorts}:
        raise ValueError("Fitting data differ from the selected development run")
    if donor_hash(keys) != record["key_sha256"]:
        raise ValueError("Target axis differs from development")
    selection = record["selection"]
    primary = max(selection, key=lambda name: selection[name]["development_full"])
    choice = selection[primary]
    wide = {c.name: c for c in wide_inputs(data, cohorts)}
    if record["wide_training_hashes"] != {name: training_hash(c) for name, c in wide.items()}:
        raise ValueError("Full-transcriptome matrices differ from development")
    arrays = {"keys": np.asarray(keys), "model": np.asarray(primary)}
    scores = []
    for held in CAMP_DEVELOPMENT:
        query = next(c for c in cohorts if c.name == held)
        train = [c for c in cohorts if c.name != held]
        if primary in {"source_ridge", "transcriptome_source_ridge"}:
            fit = _assemble(train, keys)
            support = _support(fit["y"], fit["source"])[0]
            experts = [wide[c.name] for c in train] if primary.startswith("transcriptome_") else train
            queries = [wide[held]] if primary.startswith("transcriptome_") else [query]
            result, _ = expert_predict(experts, queries, keys, choice["view"], support, [choice["strength"]])
            prediction = result[choice["strength"]]
        else:
            forecasts, _, support = run_fold(train, [query], keys, wide, selection)
            prediction = forecasts[(primary, choice["view"], choice["strength"])]
        arrays[held] = prediction
        arrays[f"ids__{held}"] = np.asarray(query.sample_ids, dtype=str)
        arrays[f"support__{held}"] = support
        corr = stable_correlations(_assemble([query], keys)["y"], prediction)
        scores.append(float(np.nanmedian(corr[support])))
    np.testing.assert_allclose(np.mean(scores), choice["development_full"], atol=1e-7)
    np.savez_compressed(args.output / "dev_forecasts.npz", **arrays)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/v3"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/metabolic-v6/baselines"))
    parser.add_argument("--existing-only", action="store_true")
    run(parser.parse_args())
