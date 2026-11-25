"""Matched multi-seed frozen transfer, local readout and loss ablations."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from data_pipeline.download import file_digest
from data_pipeline.metabolic_v3 import json_file
from metacompass.foundation import inputs as normalize_rna
from metacompass.metabolite_benchmark import Data, STUDIES, ridge, standardize
from metacompass.protein import seed_everything
from metacompass.training_runtime import atomic_save
from metacompass.v4_experiment import inputs, median, read_json, score, write_forecast
from metacompass.v4_kernels import MODES, Fold, ReactionBank, local_view
from models.compass_adapter import resolve_device
from models.metabolic_v4 import AssayReadout, RNAEncoder


MODES_WITH_CONTROLS = (*MODES, "rna_only", "untrained")
LOSSES = ("huber", "huber_rank")


def local_channels(fold, bank, mode, seed):
    n = int(fold.support.sum())
    a = np.zeros((len(fold.fit), n, 4), dtype=np.float32)
    b = np.zeros((len(fold.query), n, 4), dtype=np.float32)
    if mode not in MODES:
        return a, b
    local = bank.get(mode, seed)
    for j, assay in enumerate(np.flatnonzero(fold.support)):
        if fields := local_view(fold, *local, assay):
            for i, u, v in fields:
                a[:, j, 2*i] = u.sum(1)
                b[:, j, 2*i] = v.sum(1)
                a[:, j, 2*i+1] = np.linalg.norm(u, axis=1)
                b[:, j, 2*i+1] = np.linalg.norm(v, axis=1)
    a, b = standardize(a, b)
    return a.clip(-5, 5), b.clip(-5, 5)


def crossfit(fold, alpha):
    x, _ = fold.rna
    y = fold.y[:, fold.support]
    result = np.full_like(y, .5)
    for study in fold.train_studies:
        valid = fold.group == study
        eligible = np.isfinite(y[~valid]).sum(0) >= 8
        result[np.ix_(valid, eligible)] = ridge(x[~valid], x[valid], y[np.ix_(~valid, eligible)], alpha)
    return result


def loss_terms(p, y, observed, rank):
    # Each measured assay and reference study contributes comparable mass.
    denom = observed.sum(1)
    terms = F.smooth_l1_loss(p, y, beta=.15, reduction="none")
    error = (terms * observed).sum(1) / denom.clamp_min(1)
    loss = error[denom > 0].mean()
    if rank:
        # Pearson on percentile targets provides a smooth, masked rank surrogate.
        def center(z):
            return (z - (z * observed).sum(1, keepdim=True) / denom[:, None].clamp_min(1)) * observed

        a, b = center(p), center(y)
        scale = ((a.square().sum(1) + 1e-4) * (b.square().sum(1) + 1e-4)).sqrt()
        corr = (a*b).sum(1) / scale
        valid = denom >= 8
        loss -= .04 * (corr * valid).sum() / valid.sum().clamp_min(1)
    return loss


def study_indices(groups, studies, device):
    # Pack unequal study sizes into a common axis without introducing synthetic observations.
    members = [np.flatnonzero(groups == study) for study in studies]
    size = max(map(len, members))
    indices = np.zeros((len(members), size), dtype=int)
    keep = np.zeros_like(indices, dtype=bool)
    for row, group in enumerate(members):
        indices[row, :len(group)] = group
        keep[row, :len(group)] = True
    return torch.as_tensor(indices, device=device), torch.as_tensor(keep, device=device)


def fit_head(fold, embedding, channels, seed, device, loss, epochs, offset, evaluate, save=None):
    seed_everything(seed, 3)
    a, b = standardize(embedding[fold.fit], embedding[fold.query])
    x, q, local, future = (torch.as_tensor(v, device=device) for v in (a, b, *channels))
    target = fold.y[:, fold.support]
    obs = torch.as_tensor(np.isfinite(target), device=device)
    y = torch.as_tensor(np.nan_to_num(target, nan=.5), device=device)
    base = torch.as_tensor(offset, device=device)
    indices, keep = study_indices(fold.group, fold.train_studies, device)
    observed = obs[indices] & keep[:, :, None]
    model = AssayReadout(x.shape[1], target.shape[1]).to(device)
    torch.nn.init.zeros_(model.global_effect[1].weight)
    torch.nn.init.zeros_(model.global_effect[1].bias)
    opt = torch.optim.AdamW(model.parameters(), lr=.008, weight_decay=.09)
    recorded = {}
    for epoch in range(1, epochs + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        prediction = base + .25 * model(x, local)
        objective = loss_terms(prediction[indices], y[indices], observed, loss == "huber_rank")
        objective.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        if epoch in evaluate or epoch == epochs:
            model.eval()
            with torch.inference_mode():
                correction = (.25 * model(q, future)).cpu().numpy()
            if not np.isfinite(correction).all():
                raise ValueError(f"Non-finite correction in epoch {epoch}")
            recorded[epoch] = (correction, float(objective.detach()))
    if save is not None:
        atomic_save(dict(state=model.state_dict(), epoch=epochs, seed=seed, objective=loss,
                         latent_center=embedding[fold.fit].mean(0).tolist()), save)
    return recorded


def embeddings(args, cfg, data, device):
    proof = read_json(args.pretrained/"pretraining.json")
    if (
        proof["corpus_sha256"] != file_digest(args.corpus/"corpus.local.npz")
        or proof["axis_sha256"] != file_digest(args.corpus/"rna_axis.json")
        or proof["config_sha256"] != file_digest(args.config)
    ):
        raise ValueError("RNA pretraining inputs changed")
    genes = read_json(args.corpus/"rna_axis.json")["genes"]
    mapping = {gene: col for col, gene in enumerate(data.genes)}
    rna = np.full((len(data.x), len(genes)), np.nan, dtype=np.float32)
    for col, gene in enumerate(genes):
        if gene in mapping:
            rna[:, col] = data.x[:, mapping[gene]]
    with np.load(args.corpus/"corpus.local.npz") as pp:
        x, seen = normalize_rna(rna, torch.from_numpy(pp["center"]), torch.from_numpy(pp["scale"]))
    x, seen = x.clamp(-8, 8).to(device), seen.to(device)
    latent = {}
    for seed in cfg["seeds"]:
        path = args.pretrained/f"rna-{seed}.pt"
        if file_digest(path) != proof["checkpoints"][str(seed)]["sha256"]:
            raise ValueError("RNA checkpoint changed")
        seed_everything(seed, 3)
        model = RNAEncoder(len(genes), cfg["width"]).to(device).eval()
        model.observed.weight.data.zero_()
        with torch.inference_mode():
            latent[seed, False] = model.encode(x, seen).cpu().numpy()
            model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["state"])
            latent[seed, True] = model.encode(x, seen).cpu().numpy()
    return latent, proof


def add_residual(fold, anchor, residual, weight):
    result = anchor.copy()
    result[:, fold.support] += weight * residual
    return result


def lock(args, cfg, data):
    device = resolve_device(args.device)
    prior = read_json(args.kernel_lock/"lock.json")
    if prior["inputs"] != inputs(data.path) or prior["config_sha256"] != file_digest(args.config):
        raise ValueError("Kernel development lock uses different inputs")
    args.output.mkdir(parents=True, exist_ok=False)
    heads = args.output/"heads"
    heads.mkdir()
    graph = ReactionBank(
        data, read_json(data.path/"network_registry.json"),
        read_json(data.path/"metabolite_registry.json"),
        pd.read_csv(data.path/"gene_registry.csv"), cfg["seeds"],
    )
    latent, pretraining = embeddings(args, cfg, data, device)
    records, choices, files, refit, direct_records = [], {}, {}, [], []
    epochs = cfg["adapt_epochs"]
    endpoints = tuple(range(epochs//3, epochs+1, epochs//3))
    fit_cache = {}
    for held in STUDIES:
        alpha = prior["choices"][held]["ridge_strength"]
        reference = [s for s in STUDIES if s != held]
        for valid in reference:
            train = tuple(s for s in reference if s != valid)
            cache_key = (alpha, train, valid)
            if cache_key not in fit_cache:
                fold = Fold(data, train, [valid])
                truth, offset, anchor = data.measured(valid), crossfit(fold, alpha), fold.anchor(alpha)
                trial = []
                # Save every scored seed to expose variance before taking the common selection.
                for mode in MODES_WITH_CONTROLS:
                    for seed in cfg["seeds"]:
                        features = local_channels(fold, graph, mode, seed)
                        z = latent[seed, mode != "untrained"]
                        for loss in LOSSES:
                            fits = fit_head(fold, z, features, seed, device, loss, epochs, offset, endpoints)
                            for epoch, (residual, training_loss) in fits.items():
                                for weight in cfg["residual_weights"]:
                                    pred = add_residual(fold, anchor, residual, weight)
                                    trial.append(dict(valid=valid, mode=mode, seed=seed, loss=loss, epoch=epoch,
                                                      weight=weight, training_loss=training_loss,
                                                      median_spearman=median(truth, pred, fold.support)))
                fit_cache[cache_key] = trial
            records.extend(dict(row, held=held) for row in fit_cache[cache_key])
        trials = pd.DataFrame([r for r in records if r["held"] == held])
        settings = trials.groupby(["loss", "epoch", "weight"]).median_spearman.mean()
        loss, chosen_epochs, weight = settings.idxmax()
        chosen_epochs, weight = int(chosen_epochs), float(weight)
        choices[held] = dict(ridge_strength=alpha, loss=loss, epochs=chosen_epochs, weight=weight)
        fold = Fold(data, reference, [held])
        offset, anchor = crossfit(fold, alpha), fold.anchor(alpha)
        forecasts = {"rna_ridge": anchor}
        for mode in MODES_WITH_CONTROLS:
            values = []
            for seed in cfg["seeds"]:
                features = local_channels(fold, graph, mode, seed)
                z = latent[seed, mode != "untrained"]
                key = f"{mode}_{seed}"
                fits = fit_head(fold, z, features, seed, device, loss, chosen_epochs, offset, (20, 40, 60),
                                heads/f"{held}-{key}.pt")
                for epoch, (_, obj) in fits.items():
                    refit.append(dict(held=held, mode=mode, seed=seed, epoch=epoch, training_loss=obj))
                forecast = add_residual(fold, anchor, fits[chosen_epochs][0], weight)
                forecasts[key] = forecast
                values.append(forecast)
                if mode == "real":
                    direct = fit_head(
                        fold, z, features, seed, device, loss, epochs, np.full_like(offset, .5),
                        (20, 40, 60), heads/f"{held}-direct-{seed}.pt",
                    )
                    for epoch, (_, obj) in direct.items():
                        direct_records.append(dict(held=held, mode="direct_real", seed=seed,
                                                   epoch=epoch, training_loss=obj))
                    forecasts[f"direct_real_{seed}"] = add_residual(fold, fold.base, direct[epochs][0], 1.)
            forecasts[mode] = np.mean(values, axis=0)
        forecasts["direct_real"] = np.mean([forecasts[f"direct_real_{s}"] for s in cfg["seeds"]], axis=0)
        path = args.output/f"{held}.local.npz"
        write_forecast(path, forecasts, fold.support)
        files[held] = file_digest(path)
        pd.DataFrame(records).to_csv(args.output/"development.csv", index=False)
        print(f"locked {held}: {choices[held]}", flush=True)
    pd.DataFrame(refit+direct_records).to_csv(args.output/"refit_curves.csv", index=False)
    json_file(args.output/"lock.json", dict(
        benchmark="UnitedMet retrospective", config_sha256=file_digest(args.config),
        inputs=inputs(data.path), choices=choices, forecasts=files, heads=inputs(heads),
        development_sha256=file_digest(args.output/"development.csv"),
        kernel_lock_sha256=file_digest(args.kernel_lock/"lock.json"), pretraining=pretraining,
        device=str(device), torch_version=str(torch.__version__),
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("lock", "score"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--data", type=Path, default=Path("data/v3/processed"))
    parser.add_argument("--config", type=Path, default=Path("configs/metabolic_v4.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/metabolic-v4/adaptation"))
    parser.add_argument("--kernel-lock", type=Path, default=Path("artifacts/metabolic-v4/kernels-locked"))
    parser.add_argument("--pretrained", type=Path, default=Path("artifacts/metabolic-v4/rna"))
    parser.add_argument("--corpus", type=Path, default=Path("artifacts/metabolic-v3-training/corpus"))
    args = parser.parse_args()
    torch.set_num_threads(3)
    cfg, data = read_json(args.config), Data(args.data)
    {"lock": lock, "score": score}[args.phase](args, cfg, data)


if __name__ == "__main__":
    main()
