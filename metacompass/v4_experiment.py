"""Retrospective UnitedMet study selection, forecast lock, and independent scoring."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from data_pipeline.download import file_digest
from data_pipeline.metabolic_v3 import json_file
from metacompass.metabolite_benchmark import Data, STUDIES, rank_skill, scored
from metacompass.v4_kernels import Fold, MODES, ReactionBank, predict


def inputs(path):
    return {p.name: file_digest(p) for p in sorted(path.iterdir()) if p.is_file()}


def median(y, p, support):
    return float(np.nanmedian(rank_skill(y[:, support], p[:, support])))


def candidates(cfg):
    return [
        (alpha, view, nonlinear, balance)
        for alpha in cfg["alphas"]
        for view in ("log", "rank")
        for nonlinear in (False, True)
        for balance in (True, False)
    ]


def read_json(path):
    return json.loads(path.read_text())


def write_forecast(path, forecasts, supported):
    if not all(np.isfinite(v).all() and v.shape[1] == len(supported) for v in forecasts.values()):
        raise ValueError("Invalid forecast")
    np.savez_compressed(path, support=supported, **forecasts)


def lock(args, cfg, data):
    args.output.mkdir(parents=True, exist_ok=False)
    graph = ReactionBank(
        data, read_json(data.path/"network_registry.json"),
        read_json(data.path/"metabolite_registry.json"),
        pd.read_csv(data.path/"gene_registry.csv"), cfg["seeds"],
    )
    fits = {}
    records, choices, files = [], {}, {}
    for held in STUDIES:
        reference = [s for s in STUDIES if s != held]
        globals_, locals_, ridge_ = [], [], []
        for valid in reference:
            train = tuple(s for s in reference if s != valid)
            key = (train, valid)
            if key not in fits:
                fits[key] = Fold(data, train, [valid])
            fold = fits[key]
            y = data.measured(valid)
            globals_.append([median(y, predict(fold, *p), fold.support) for p in candidates(cfg)])
            ridge_.append([median(y, fold.anchor(a), fold.support) for a in cfg["alphas"]])
            records.extend(dict(held=held, valid=valid, family="global", candidate=str(p), median_spearman=v)
                           for p, v in zip(candidates(cfg), globals_[-1], strict=True))
            records.extend(dict(held=held, valid=valid, family="ridge", candidate=str(p), median_spearman=v)
                           for p, v in zip(cfg["alphas"], ridge_[-1], strict=True))
        p = candidates(cfg)[np.argmax(np.mean(globals_, axis=0))]
        alpha = cfg["alphas"][np.argmax(np.mean(ridge_, axis=0))]
        for valid in reference:
            train = tuple(s for s in reference if s != valid)
            fold = fits[train, valid]
            y = data.measured(valid)
            weights = cfg["local_weights"]
            by_mode = []
            for mode in MODES:
                by_weight = []
                for weight in weights:
                    pred = np.mean([
                        predict(fold, *p, local=graph.get(mode, seed), blend=weight)
                        for seed in cfg["seeds"]
                    ], axis=0)
                    score = median(y, pred, fold.support)
                    records.append(dict(held=held, valid=valid, family=mode,
                                        candidate=str(weight), median_spearman=score))
                    by_weight.append(score)
                by_mode.append(by_weight)
            locals_.append(by_mode)
        # Select one common graph strength by averaging all three counterpart scores.
        weight = cfg["local_weights"][np.argmax(np.mean(locals_, axis=(0, 1)))]
        choices[held] = dict(global_settings=p, ridge_strength=alpha, local_weight=weight)
        fold = Fold(data, reference, [held])
        forecasts = {"rna_ridge": fold.anchor(alpha), "study_kernel": predict(fold, *p)}
        for mode in MODES:
            per_seed = {}
            for seed in cfg["seeds"]:
                per_seed[f"{mode}_{seed}"] = predict(
                    fold, *p, local=graph.get(mode, seed), blend=weight,
                )
            forecasts[mode] = np.mean(list(per_seed.values()), axis=0)
            forecasts.update(per_seed)
        path = args.output/f"{held}.local.npz"
        write_forecast(path, forecasts, fold.support)
        files[held] = file_digest(path)
        print(f"locked {held}: {choices[held]}", flush=True)
    pd.DataFrame(records).to_csv(args.output/"development.csv", index=False)
    json_file(args.output/"lock.json", dict(
        benchmark="UnitedMet retrospective", config_sha256=file_digest(args.config),
        inputs=inputs(data.path), choices=choices, forecasts=files,
        development_sha256=file_digest(args.output/"development.csv"),
    ))


def load_forecasts(output, data, args):
    proof = read_json(output/"lock.json")
    if proof["config_sha256"] != file_digest(args.config) or proof["inputs"] != inputs(data.path):
        raise ValueError("The locked data or configuration changed")
    if set(proof["forecasts"]) != set(STUDIES):
        raise ValueError("Every retrospective fold must be locked")
    predictions = {}
    for study in STUDIES:
        path = output/f"{study}.local.npz"
        if file_digest(path) != proof["forecasts"][study]:
            raise ValueError(f"Forecast changed for {study}")
        with np.load(path) as f:
            predictions[study] = {name: f[name] for name in f.files}
    return predictions


def score(args, cfg, data):
    forecasts = load_forecasts(args.output, data, args)
    results, uncertainty = [], []
    rng = np.random.default_rng(cfg["seeds"][0])
    contrasts = (("real", "rna_ridge"), ("real", "study_kernel"), ("real", "generic"),
                 ("real", "randomized"), ("study_kernel", "rna_ridge"),
                 ("real", "rna_only"), ("rna_only", "untrained"), ("rna_only", "rna_ridge"),
                 ("paired_encoder", "shuffled_encoder"), ("paired_encoder", "rna_only"),
                 ("paired_encoder", "rna_ridge"))
    bootstrap = {pair: [] for pair in contrasts if set(pair) <= forecasts[STUDIES[0]].keys()}
    for study, predictions in forecasts.items():
        truth = data.measured(study)
        support = predictions.pop("support")
        results.extend(scored(truth, pred, support, data, study, name, "retrospective")
                       for name, pred in predictions.items())
        if not bootstrap:
            continue
        selected = sorted({m for pair in bootstrap for m in pair})
        y = truth[:, support]
        ix = rng.integers(0, len(y), (cfg["bootstrap_replicates"], len(y)))
        scores = {name: np.array([
            np.nanmedian(rank_skill(y[idx], predictions[name][idx][:, support])) for idx in ix
        ]) for name in selected}
        for pair in bootstrap:
            a, b = pair
            bootstrap[pair].append(scores[a] - scores[b])
    for (a, b), scores in bootstrap.items():
        for study, delta in zip((*STUDIES, "macro"), (*scores, np.mean(scores, axis=0)), strict=True):
            lo, hi = np.quantile(delta, [.025, .975])
            uncertainty.append(dict(study=study, model=a, comparator=b, ci_lo=lo, ci_hi=hi))
    results = pd.concat(results, ignore_index=True)
    results.to_csv(args.output/"per_metabolite.csv.gz", index=False, compression={"method":"gzip","mtime":0})
    valid = results[results.status == "scored"]
    by_study = valid.groupby(["model", "held_study"]).spearman.agg(["median", "count"]).reset_index()
    by_study.to_csv(args.output/"study_summary.csv", index=False)
    by_study.groupby("model")["median"].mean().rename("mean_study_median_spearman").sort_values(
        ascending=False
    ).to_csv(args.output/"macro.csv")
    if uncertainty:
        pd.DataFrame(uncertainty).to_csv(args.output/"paired.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("lock", "score"))
    parser.add_argument("--data", type=Path, default=Path("data/v3/processed"))
    parser.add_argument("--config", type=Path, default=Path("configs/metabolic_v4.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/metabolic-v4/kernels"))
    args = parser.parse_args()
    torch.set_num_threads(3)
    cfg = read_json(args.config)
    data = Data(args.data)
    {"lock": lock, "score": score}[args.phase](args, cfg, data)


if __name__ == "__main__":
    main()
