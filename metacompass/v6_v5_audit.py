"""Replay v5 development sampling, feature selection, and residual prediction."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from data_pipeline.v3_network import compile_graph
from metacompass.v5_data import CAMP_DEVELOPMENT, V5Data, rank_expression
from metacompass.v5_experiment import (
    _assemble, _dev_cohorts, _evaluate_epoch, _load_parameters, _make_model,
    _ridge_predict, _ridge_view, _support, correlations,
)


def replay(cohorts, seed, epochs, config):
    exposures = {c.name: np.zeros(len(c.x), dtype=int) for c in cohorts}
    for epoch in range(1, epochs + 1):
        rng = np.random.default_rng(seed * 1009 + epoch)
        for c in cohorts:
            for _ in range(config["updates_per_source"]):
                pool = np.arange(len(c.x))
                if c.name == "CCLE":
                    pool = np.flatnonzero(c.lineage == rng.choice(sorted(np.unique(c.lineage))))
                batch = config["development_batch_size"]
                positions = rng.choice(pool, min(batch, len(pool)), replace=len(pool) < batch)
                np.add.at(exposures[c.name], positions, 1)
    return exposures


def run(args):
    data = V5Data(args.data)
    cohorts = _dev_cohorts(data)
    config = json.loads(Path("configs/metabolic_v5.json").read_text())
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    samples, features, residual = [], [], []
    compiled = compile_graph(data.network, [], data.axis, "real", config["seeds"][0], cap=None)
    graph = dict(compiled, axis=data.axis)
    for held in (*CAMP_DEVELOPMENT, "full_refit"):
        train = [c for c in cohorts if c.name != held]
        for seed in config["seeds"]:
            for epochs in (8, 24):
                for source, counts in replay(train, seed, epochs, config).items():
                    samples.append(dict(held=held, seed=seed, epochs=epochs, source=source,
                                        optimizer_updates=len(train)*config["updates_per_source"]*epochs,
                                        eligible=len(counts), unique_donors=int((counts > 0).sum()),
                                        instances=int(counts.sum()), max_repeats=int(counts.max())))
        keys = sorted({k for c in train for k in c.target_keys})
        fit = _assemble(train, keys)
        present = fit["observed"]
        legacy = fit["expression"]
        restored = np.where(present, legacy, np.nan)
        old_x, _, selected = _ridge_view(legacy, legacy[:1], config["ridge_genes"])
        _, _, corrected = _ridge_view(restored, restored[:1], config["ridge_genes"])
        coverage = present.mean(0)
        features.append(dict(held=held, axis=len(coverage),
                             absent_in_every_donor=int((coverage == 0).sum()),
                             below_60pct_measured=int((coverage < .6).sum()),
                             v5_eligible=int((legacy.var(0)>1e-7).sum()),
                             corrected_eligible=int(((coverage >=.6) & (np.nanvar(restored,axis=0)>1e-7)).sum()),
                             v5_selected=len(selected), selected_below_60pct=int((coverage[selected] < .6).sum()),
                             min_selected_coverage=float(coverage[selected].min()),
                             selected_differing=len(set(selected)-set(corrected))))
        if held == "full_refit":
            continue
        query = next(c for c in cohorts if c.name == held)
        qa = _assemble([query], keys)
        _, qx, _ = _ridge_view(legacy, qa["expression"], config["ridge_genes"])
        base = _ridge_predict(old_x, fit["y"], fit["source"], fit["group"], qx, 256)
        supported, _, _ = _support(fit["y"], fit["source"])
        for seed in config["seeds"]:
            ck = torch.load(args.checkpoints/f"{held}-real-{seed}.pt", weights_only=True)
            assert keys == ck["target_keys"] and ck["epochs"] == 8
            model = _make_model("real", graph, keys, data.graph_mapping(), seed, config,
                                args.pretraining/f"rank-rna-{seed}.pt")
            _load_parameters(model, ck["parameters"])
            pred, _ = _evaluate_epoch(model, "real", fit, qa, base, supported, supported)
            scored = supported & np.isfinite(correlations(qa["y"], base))
            b, p = base[:, scored], pred[:, scored]
            delta = p-b
            residual.append(dict(held=held, seed=seed, scored_targets=int(scored.sum()),
                                 hybrid_ridge_median_spearman=float(np.nanmedian(correlations(b,p))),
                                 residual_to_ridge_sd_median=float(np.nanmedian(delta.std(0)/b.std(0))),
                                 median_ridge=float(np.nanmedian(correlations(qa["y"][:,scored],b))),
                                 median_residual=float(np.nanmedian(correlations(qa["y"][:,scored],delta))),
                                 median_hybrid=float(np.nanmedian(correlations(qa["y"][:,scored],p)))))
    for name, records in (("sampler",samples), ("genes",features), ("anchor",residual)):
        pd.DataFrame(records).to_csv(out/f"v5_{name}_audit.csv",index=False)
    with np.load(data.corpus/"corpus.local.npz") as corpus:
        # Deterministic every eighth fit row to describe input distributions.
        raw = corpus["rna"][corpus["fit"][::8]]
        seen = np.isfinite(raw)
        scores = np.clip((np.log2(1+raw)-corpus["center"])/corpus["scale"],-8,8)
        ranked, _ = rank_expression(raw)
        rec = []
        for transformation, v in (("v4_gene_standardized_log2", scores), ("v5_sample_rank",ranked)):
            a = v[seen]
            rec.append(dict(transformation=transformation, n_samples=len(raw), n_observed=len(a),
                            q01=float(np.quantile(a,.01)), median=float(np.median(a)),
                            q99=float(np.quantile(a,.99)), negative_fraction=float((a<0).mean()),
                            mean=float(a.mean()), sd=float(a.std())))
        pd.DataFrame(rec).to_csv(out/"v5_initialization_audit.csv",index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data/v3"))
    p.add_argument("--pretraining", type=Path, default=Path("docs/metabolic-v5-results/pretraining-8"))
    p.add_argument("--checkpoints", type=Path, default=Path("artifacts/metabolic-v5/development-confirmatory/checkpoints"))
    p.add_argument("--output", type=Path, default=Path("docs/metabolic-v6-results"))
    run(p.parse_args())
