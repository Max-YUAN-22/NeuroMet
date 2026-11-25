"""Run the pinned upstream UnitedMet benchmark on the Zenodo inputs."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

AUTHOR_REVISION = "a9a5a5c3d8980eab90843d47d3e7d32948e319fc"
STUDIES = ("CPTAC", "CPTAC_val", "RC18", "RC20")
MET_FILES = (
    "matched_Harmonized_Met_CPTAC.csv",
    "matched_Harmonized_Met_CPTAC_val.csv",
    "matched_Harmonized_RawData_RC18.csv",
    "matched_Harmonized_RawData_RC20.csv",
)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def author_code(repo):
    result = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    modified = subprocess.check_output(
        ["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"], text=True,
    )
    if result != AUTHOR_REVISION or modified:
        raise ValueError("Expected a clean checkout of the pinned UnitedMet revision")
    sys.path.insert(0, str(repo.resolve()))
    from Performance_Benchmarking.scripts import data_processing, pyro_model, testing, utils
    return data_processing, pyro_model, testing, utils


def run(args):
    import pyro
    import torch

    processing, model, testing, utils = author_code(args.author)
    prep = args.output / "author_inputs"
    rna_dir, met_dir = prep / "rna", prep / "met"
    rna_dir.mkdir(parents=True, exist_ok=False)
    met_dir.mkdir()
    manifest = {}
    for study, file in zip(STUDIES, MET_FILES, strict=True):
        for directory, name in ((rna_dir, f"matched_tpm_{study}.csv"), (met_dir, file)):
            path = (args.data / name).resolve(strict=True)
            (directory / name).symlink_to(path)
            manifest[name] = sha256(path)
    mapping_path = args.author / "data/MasterMapping_ccRCC.csv"
    mapping = pd.read_csv(mapping_path, index_col="MetabID")
    proportions = [int(s == args.target) for s in STUDIES]
    target = STUDIES.index(args.target) + 1
    met, mm, sm, met_group = processing.load_met_data(str(met_dir))
    rna, group, gm, sr, _, batch_sizes, start, stop, _, n_batch = processing.load_rna_data(
        str(rna_dir), proportions, False,
    )
    expected_met = [m for s in STUDIES for m in mapping.index[mapping.sub_dir == s]]
    expected_rna = [m for s in STUDIES for m in mapping.loc[mapping.sub_dir == s, "RNAID"]]
    if list(sm) != expected_met or list(sr) != expected_rna:
        raise ValueError("Original notebook sample order differs from the paired author mapping")
    joint, met, _, _, _, names, genes, _, _ = processing.data_normalization_cleaning(
        met, rna, met_group, mm, gm, sr, False, group, n_batch, start, stop,
    )
    n, j, k, observed, order, rank, censored = model.generate_pyro_data(joint, args.dimensions, n_batch, group)
    original_observed = observed.copy()
    np.random.seed(42)
    actual, _, observed, test_ids, features, _ = utils.test_train_split_met_rna(
        met, start, stop, target, observed, rank, 1,
    )
    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    target_only = [names[i] for i in range(len(names)) if observed[target - 1, i] > 0]
    print(f"UnitedMet author protocol {args.target}, {n} samples, {len(genes)} genes, "
          f"{len(features)} scored columns, {len(target_only)} target-only columns visible", flush=True)
    begin = perf_counter()
    if args.weighted:
        fitted = model.run_pyro_svi_weighted(n, j, k, n_batch, start, stop, observed, order, len(names), len(genes),
                                            args.steps, .001)
    else:
        fitted = model.run_pyro_svi(n, j, k, n_batch, start, stop, observed, order, args.steps, .001)
    w_loc, w_scale, h_loc, h_scale, losses = fitted
    train_seconds = perf_counter() - begin
    pd.DataFrame({"step": np.arange(1, len(losses) + 1), "elbo_loss": losses}).to_csv(
        args.output / "learning.csv", index=False,
    )
    if not np.isfinite(losses).all():
        raise ValueError("Nonfinite variational loss")
    # The upstream posterior implementation and score convention are preserved.
    _, average, deviation = model.pyro_posterior(
        w_loc, w_scale, h_loc, h_scale, n_batch, start, stop, False, names, str(args.output), 42,
        num_samples=args.draws,
    )
    records = testing.testing_function_met_rna(
        actual, average, deviation, test_ids, features, original_observed, names, censored, 1, target, 1,
    )
    by_iter, _, per_met = testing.results_analysis(records, batch_sizes, target, num_samples=args.draws)
    per_met.to_csv(args.output / "per_metabolite.csv", index=False)
    by_iter.reset_index().to_csv(args.output / "per_iteration.csv", index=False)
    records.to_csv(args.output / "author_scores.local.csv", index=False)
    state = {
        "protocol": "upstream_author_target_feature_mask_transductive",
        "target": args.target, "author_revision": AUTHOR_REVISION, "gene_count": len(genes),
        "sample_count": n, "target_sample_count": len(test_ids), "target_only_metabolites_visible": target_only,
        "scored_feature_count": len(features), "scored_nonconstant": len(per_met),
        "median_spearman": float(per_met["median_rho"].median()),
        "weighted": args.weighted, "steps_requested": args.steps, "steps_completed": len(losses),
        "dimensions": k, "draws": args.draws, "threads": args.threads, "seed": 42,
        "python_hash_seed": os.getenv("PYTHONHASHSEED"), "train_seconds": train_seconds,
        "torch": str(torch.__version__), "pyro": pyro.__version__,
        "source_sha256": manifest | {"MasterMapping_ccRCC.csv": sha256(mapping_path)},
    }
    (args.output / "run.json").write_text(json.dumps(state, indent=2) + "\n")
    print(json.dumps({k: state[k] for k in ("target", "median_spearman", "scored_nonconstant")}), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("author", "data", "output"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--target", choices=STUDIES, default="RC18")
    cli.add_argument("--steps", type=int, default=100)
    cli.add_argument("--dimensions", type=int, default=30)
    cli.add_argument("--draws", type=int, default=1000)
    cli.add_argument("--threads", type=int, default=4)
    cli.add_argument("--weighted", action="store_true")
    run(cli.parse_args())
