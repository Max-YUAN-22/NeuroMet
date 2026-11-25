"""Development on CCLE non-lung lineages and one donor-isolated Lung evaluation."""
import argparse
import csv
import hashlib
from copy import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from data_pipeline.download import file_digest
from data_pipeline.metabolic_v3 import json_file
from metacompass.metabolite_benchmark import rank_skill, percentiles, scored
from metacompass.v4_adaptation import (
    add_residual, crossfit, embeddings, fit_head, local_channels,
)
from metacompass.v4_experiment import inputs, median, read_json, write_forecast
from metacompass.v4_kernels import Fold, MODES, ReactionBank
from models.compass_adapter import resolve_device


HELD = "Lung"
LANE = "CCLE donor-isolated lung"


def rows_in_role(samples):
    """Reserve every Lung donor before selecting one RNA profile per donor."""
    if samples.case.isna().any() or samples.sample_id.duplicated().any():
        raise ValueError("Missing CCLE donor identity or duplicate model")
    held = samples.lineage.eq(HELD)
    collisions = samples.case.isin(samples.loc[held, "case"]) & ~held
    selected = samples.loc[~collisions].sort_values("depmap_id")
    selected = selected.drop_duplicates("case")
    # Quarantine exact RNA duplicates across donors. Reserve-side priority keeps held labels closed.
    selected = selected.assign(held=selected.lineage.eq(HELD)).sort_values(
        ["held", "depmap_id"], ascending=[False, True]
    ).drop_duplicates("profile").sort_index()
    return selected.index, int(collisions.sum())


def profile(x):
    return hashlib.sha256(np.asarray(x.round(5), dtype="<f4").tobytes()).hexdigest()


class CCLE:
    def __init__(self, root):
        self.path = root/"converted_extensions/ccle"
        self.raw_labels = root/"source/ccle/CCLE_metabolomics_20190502.csv"
        samples = pd.read_csv(self.path/"sample_registry.local.csv")
        if set(samples.rna_unit) != {"log2_TPM_plus_1"}:
            raise ValueError("Unexpected CCLE expression unit")
        self.gene_registry = pd.read_csv(self.path/"gene_registry.csv")
        good = ~self.gene_registry.symbol.duplicated(keep=False) & self.gene_registry.symbol.notna()
        self.gene_registry = self.gene_registry[good].reset_index(drop=True)
        self.gene_registry["gene_index"] = np.arange(len(self.gene_registry))
        self.genes = self.gene_registry.symbol.tolist()
        with np.load(self.path/"rna.local.npz") as assay:
            rna = assay["value"][:, good]
        if np.nanmin(rna) < 0:
            raise ValueError("Expected nonnegative log2 TPM")
        samples["profile"] = [profile(row) for row in rna]
        samples["study"] = samples.lineage
        take, crossed = rows_in_role(samples)
        self.samples = samples.loc[take].reset_index(drop=True)
        self.x = np.expm1(rna[take] * np.log(2)).astype(np.float32)
        self.compounds = read_json(self.path/"metabolite_registry.json")
        self.names = [r["feature"] for r in self.compounds]
        self.met_ids = [r["id"] for r in self.compounds]
        self.studies = sorted(set(self.samples.study) - {HELD})
        self.dev = self.load_outcomes(self.studies)
        self.audit = dict(
            all_rows=len(samples), chosen_rows=len(take), removed_cross_lineage_donors=crossed,
            removed_remaining_donor_or_profile_repeats=len(samples)-len(take)-crossed,
            counts=self.samples.study.value_counts().to_dict(),
            held_donors=int(self.samples.study.eq(HELD).sum()),
            unresolved_identity="DepMap PatientID and exact aligned RNA profiles are observable; undocumented donor aliases are unknown.",
        )

    def indices(self, studies):
        return np.flatnonzero(self.samples.study.isin(studies).to_numpy())

    def load_outcomes(self, studies):
        order = self.samples.iloc[self.indices(studies)].depmap_id.tolist()
        measured = {}
        with self.raw_labels.open(newline="") as handle:
            reader = csv.DictReader(handle)
            keys = set(order)
            for row in reader:
                sample = row["DepMap_ID"]
                if sample not in keys:
                    continue
                if sample in measured:
                    raise ValueError("Duplicated paired metabolomics source row")
                measured[sample] = [float(row[k]) if row[k] else np.nan for k in self.names]
        if set(measured) != set(order):
            raise ValueError("A selected CCLE assay row is missing")
        return np.asarray([measured[key] for key in order], dtype=np.float32)

    def measured(self, study):
        if study == HELD:
            raise ValueError("Lung outcomes require the locked scoring command")
        return self.dev[self.samples[self.samples.study.ne(HELD)].study.eq(study).to_numpy()]

    def training(self, studies):
        obs = self.samples[self.samples.study.ne(HELD)].study
        keep = obs.isin(studies).to_numpy()
        groups = obs[keep].to_numpy()
        result = np.full_like(self.dev[keep], np.nan)
        counts = []
        for study in studies:
            pick = groups == study
            result[pick] = percentiles(self.dev[keep][pick])
            counts.append(np.isfinite(result[pick]).sum(0))
        counts = np.asarray(counts)
        support = (counts.sum(0) >= 8) & ((counts >= 3).sum(0) >= 2)
        return result, support, counts

    def provenance(self):
        files = ("sample_registry.local.csv", "rna.local.npz", "gene_registry.csv", "metabolite_registry.json")
        return {**{name: file_digest(self.path/name) for name in files},
                self.raw_labels.name: file_digest(self.raw_labels)}


def shuffled(fold, seed):
    rng = np.random.default_rng(seed)
    control = copy(fold)
    control.y = fold.y.copy()
    for study in fold.train_studies:
        rows = np.flatnonzero(fold.group == study)
        control.y[rows] = fold.y[rng.permutation(rows)]
    return control


def audit_camp(root, processed, corpus):
    """Audit reserved metadata without loading a metabolite matrix."""
    from data_pipeline.v3_foundation_data import normalization_id

    camp = root/"converted_extensions/camp_atlas"
    studies = {p.parent.name: pd.read_csv(p, dtype=str) for p in camp.glob("*/sample_registry.local.csv")}
    gbm = studies.pop("GBM")
    other = pd.concat(studies.values(), ignore_index=True)
    um = pd.read_csv(processed/"sample_registry.local.csv", dtype=str)
    corp = pd.read_csv(corpus/"rna_split.local.csv", dtype=str)
    shared = {}
    for key in ("CommonID", "RNAID", "MetabID"):
        a = set(gbm[key].dropna())
        shared[f"camp_{key}"] = len(a & set(other[key].dropna()))
        if key in um.columns:
            shared[f"unitedmet_{key}"] = len(a & set(um[key].dropna()))
    aliases = set().union(*(set(gbm[k].dropna().map(normalization_id))
                            for k in ("CommonID", "RNAID", "ITHID", "MetabID")))
    return dict(
        registry_rows=len(gbm), tumor_rows=int(gbm.tissue.eq("Tumor").sum()),
        shared_exact_ids=shared, matching_corpus_aliases=len(aliases & set(corp.case)),
        available_namespaces=["CommonID", "RNAID", "MetabID", "ITHID"],
        status="closed_without_donor_crosswalk",
    )


def lock(args, cfg):
    args.output.mkdir(parents=True, exist_ok=False)
    heads = args.output/"heads"
    heads.mkdir()
    data = CCLE(args.root)
    device = resolve_device(args.device)
    graph = ReactionBank(data, read_json(args.processed/"network_registry.json"),
                         data.compounds, data.gene_registry, cfg["seeds"])
    latent, pretraining = embeddings(args, cfg, data, device)
    # Pick three development lineages by sample count, before reading outcomes for model selection.
    valid_studies = data.samples.loc[data.samples.study.ne(HELD), "study"].value_counts().head(3).index
    alpha_grid = [*cfg["alphas"], 256., 1024.]
    epochs = (20, 40)
    dev_rows, baselines = [], []
    for val in valid_studies:
        fold = Fold(data, [s for s in data.studies if s != val], [val])
        y = data.measured(val)
        scores = [median(y, fold.anchor(alpha), fold.support) for alpha in alpha_grid]
        baselines.append(scores)
        dev_rows.extend(dict(study=val, model="rna_ridge", alpha=a, median_spearman=s)
                        for a, s in zip(alpha_grid, scores, strict=True))
    alpha = alpha_grid[np.argmax(np.mean(baselines, axis=0))]
    for val in valid_studies:
        fold = Fold(data, [s for s in data.studies if s != val], [val])
        y, anchor = data.measured(val), fold.anchor(alpha)
        offset = crossfit(fold, alpha)
        for mode in (*MODES, "rna_only", "untrained"):
            for seed in cfg["seeds"]:
                z = latent[seed, mode != "untrained"]
                local = local_channels(fold, graph, mode, seed)
                fits = fit_head(fold, z, local, seed, device, "huber_rank", max(epochs), offset, epochs)
                for epoch, (pred, obj) in fits.items():
                    for weight in cfg["residual_weights"]:
                        dev_rows.append(dict(study=val, model=mode, seed=seed, epoch=epoch, weight=weight,
                                             training_loss=obj, median_spearman=median(
                                                 y, add_residual(fold, anchor, pred, weight), fold.support)))
    development = pd.DataFrame(dev_rows)
    settings = development.dropna(subset=["seed"]).groupby(["epoch", "weight"]).median_spearman.mean()
    epoch, weight = settings.idxmax()
    epoch, weight = int(epoch), float(weight)
    # Protocol and choices are written before the reserved outcome reader can run.
    protocol = dict(
        lane=LANE, development_studies=list(valid_studies), held=HELD,
        alpha=alpha, epochs=epoch, residual_weight=weight, loss="huber_rank", audit=data.audit,
        inputs=data.provenance(), config_sha256=file_digest(args.config), pretraining=pretraining,
        camp=audit_camp(args.root, args.processed, args.corpus), device=str(device),
    )
    fold = Fold(data, data.studies, [HELD])
    anchor, offset = fold.anchor(alpha), crossfit(fold, alpha)
    forecasts = {"rna_ridge": anchor}
    final_curves = []
    for mode in (*MODES, "rna_only", "untrained", "direct_real", "shuffled_real"):
        predictions = []
        for seed in cfg["seeds"]:
            direct = mode in {"direct_real", "shuffled_real"}
            local = local_channels(fold, graph, "real" if direct else mode, seed)
            z = latent[seed, mode != "untrained"]
            fit = shuffled(fold, seed) if mode == "shuffled_real" else fold
            base = np.full_like(offset, .5) if direct else offset
            key = f"{mode}_{seed}"
            checked_epochs = tuple(sorted({min(20, epoch), epoch}))
            runs = fit_head(fit, z, local, seed, device, "huber_rank", epoch, base, checked_epochs, heads/f"{key}.pt")
            final_curves.extend(dict(model=mode, seed=seed, epoch=e, training_loss=obj)
                                for e, (_, obj) in runs.items())
            result = add_residual(fold, fold.base if direct else anchor, runs[epoch][0], 1. if direct else weight)
            forecasts[key] = result
            predictions.append(result)
        forecasts[mode] = np.mean(predictions, axis=0)
    path = args.output/"Lung.local.npz"
    write_forecast(path, forecasts, fold.support)
    development.to_csv(args.output/"development.csv", index=False)
    pd.DataFrame(final_curves).to_csv(args.output/"refit_curves.csv", index=False)
    json_file(args.output/"lock.json", dict(
        **protocol, forecasts_sha256=file_digest(path), heads=inputs(heads),
        development_sha256=file_digest(args.output/"development.csv"),
    ))
    print(f"locked CCLE Lung forecasts for {data.audit['held_donors']} donors", flush=True)


def score(args, cfg):
    data = CCLE(args.root)
    proof = read_json(args.output/"lock.json")
    path = args.output/"Lung.local.npz"
    if (
        proof["inputs"] != data.provenance() or proof["audit"] != data.audit
        or proof["forecasts_sha256"] != file_digest(path)
        or proof["config_sha256"] != file_digest(args.config)
        or proof["heads"] != inputs(args.output/"heads")
    ):
        raise ValueError("CCLE scoring requires the original locked model and forecasts")
    with np.load(path) as archive:
        support = archive["support"]
        forecasts = {key: archive[key] for key in archive.files if key != "support"}
    truth = data.load_outcomes([HELD])
    metrics = pd.concat([scored(truth, p, support, data, HELD, name, LANE) for name, p in forecasts.items()])
    metrics.to_csv(args.output/"per_metabolite.csv.gz", index=False, compression={"method":"gzip","mtime":0})
    valid = metrics[metrics.status == "scored"]
    valid.groupby("model").spearman.agg(["median", "count"]).sort_values(
        "median", ascending=False
    ).to_csv(args.output/"study_summary.csv")
    targets = [("real", "rna_ridge"), ("real", "randomized"), ("real", "generic"),
               ("real", "rna_only"), ("rna_only", "untrained"), ("direct_real", "shuffled_real")]
    rng = np.random.default_rng(cfg["seeds"][0])
    resamples = rng.integers(0, len(truth), (cfg["bootstrap_replicates"], len(truth)))
    bootstrap = {name: np.asarray([np.nanmedian(rank_skill(truth[i][:, support], forecasts[name][i][:, support]))
                                   for i in resamples]) for name in sorted({m for pair in targets for m in pair})}
    rows = []
    for a, b in targets:
        lo, hi = np.quantile(bootstrap[a] - bootstrap[b], [.025, .975])
        rows.append(dict(model=a, comparator=b, ci_lo=lo, ci_hi=hi))
    pd.DataFrame(rows).to_csv(args.output/"paired.csv", index=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("lock", "score"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--root", type=Path, default=Path("data/v3"))
    p.add_argument("--processed", type=Path, default=Path("data/v3/processed"))
    p.add_argument("--config", type=Path, default=Path("configs/metabolic_v4.json"))
    p.add_argument("--output", type=Path, default=Path("artifacts/metabolic-v4/ccle"))
    p.add_argument("--pretrained", type=Path, default=Path("artifacts/metabolic-v4/rna"))
    p.add_argument("--corpus", type=Path, default=Path("artifacts/metabolic-v3-training/corpus"))
    args = p.parse_args()
    torch.set_num_threads(3)
    {"lock": lock, "score": score}[args.phase](args, read_json(args.config))


if __name__ == "__main__":
    main()
