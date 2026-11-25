"""Transfer a paired-metabolite latent adapter from CCLE development into UnitedMet."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch import nn

from data_pipeline.download import file_digest
from data_pipeline.metabolic_v3 import json_file
from metacompass.metabolite_benchmark import Data, STUDIES
from metacompass.protein import seed_everything
from metacompass.training_runtime import atomic_save
from metacompass.v4_adaptation import (
    add_residual, crossfit, embeddings, fit_head, local_channels, loss_terms, study_indices,
)
from metacompass.v4_ccle import CCLE, shuffled
from metacompass.v4_experiment import inputs, read_json, score, write_forecast
from metacompass.v4_kernels import Fold
from models.compass_adapter import resolve_device


SOURCE_EPOCHS = 30


class PairedAdapter(nn.Module):
    def __init__(self, width, assays):
        super().__init__()
        self.delta = nn.Sequential(nn.Linear(width, 16), nn.GELU(), nn.Linear(16, width))
        nn.init.zeros_(self.delta[-1].weight)
        nn.init.zeros_(self.delta[-1].bias)
        self.output = nn.Linear(width, assays)

    def encode(self, x):
        return x + self.delta(x)

    def forward(self, x):
        return .5 + .25 * self.output(self.encode(x))


def train_source(args, cfg, target, device):
    ccle = CCLE(args.root)
    rows = ccle.indices(ccle.studies)
    source = SimpleNamespace(x=ccle.x[rows], genes=ccle.genes)
    source_repr, proof = embeddings(args, cfg, source, device)
    target_repr, _ = embeddings(args, cfg, target, device)
    outcomes, support, _ = ccle.training(ccle.studies)
    groups = ccle.samples.iloc[rows].study.to_numpy()
    controls = SimpleNamespace(y=outcomes[:, support], group=groups, train_studies=ccle.studies)
    indices, keep = study_indices(groups, ccle.studies, device)
    features, curves = {}, []
    for seed in cfg["seeds"]:
        a, b = source_repr[seed, True], target_repr[seed, True]
        center, scale = a.mean(0), a.std(0).clip(1e-5)
        x = torch.as_tensor((a - center) / scale, device=device)
        q = torch.as_tensor((b - center) / scale, device=device)
        features["rna_only", seed] = b
        for name, fit in (("paired_encoder", controls), ("shuffled_encoder", shuffled(controls, seed))):
            seed_everything(seed, 3)
            model = PairedAdapter(a.shape[1], int(support.sum())).to(device)
            y = torch.as_tensor(np.nan_to_num(fit.y, nan=.5), device=device)[indices]
            observed = torch.as_tensor(np.isfinite(fit.y), device=device)[indices] & keep[:, :, None]
            opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.05)
            for epoch in range(1, SOURCE_EPOCHS + 1):
                model.train()
                opt.zero_grad(set_to_none=True)
                prediction = model(x)[indices]
                obj = loss_terms(prediction, y, observed, rank=True)
                obj.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                opt.step()
                curves.append(dict(seed=seed, model=name, epoch=epoch, source_loss=float(obj.detach())))
            model.eval()
            with torch.inference_mode():
                features[name, seed] = model.encode(q).cpu().numpy()
            atomic_save(dict(
                state=model.state_dict(), epoch=SOURCE_EPOCHS, seed=seed,
                source_center=torch.from_numpy(center), source_scale=torch.from_numpy(scale),
                metabolite_ids=[ccle.met_ids[j] for j in np.flatnonzero(support)],
            ), args.output/"heads"/f"{name}-{seed}.pt")
    return features, curves, proof, ccle, int(support.sum())


def lock(args, cfg, data):
    device = resolve_device(args.device)
    prior = read_json(args.readout_lock/"lock.json")
    if prior["inputs"] != inputs(data.path) or prior["config_sha256"] != file_digest(args.config):
        raise ValueError("Readout settings were locked on different inputs")
    args.output.mkdir(parents=True, exist_ok=False)
    heads = args.output/"heads"
    heads.mkdir()
    features, curves, proof, source, source_assays = train_source(args, cfg, data, device)
    hashes = {}
    for held in STUDIES:
        opts = prior["choices"][held]
        fold = Fold(data, [s for s in STUDIES if s != held], [held])
        anchor = fold.anchor(opts["ridge_strength"])
        offset = crossfit(fold, opts["ridge_strength"])
        forecasts = {"rna_ridge": anchor}
        for name in ("rna_only", "paired_encoder", "shuffled_encoder"):
            per_seed = []
            for seed in cfg["seeds"]:
                key = f"{name}_{seed}"
                z = features[name, seed]
                local = local_channels(fold, None, "rna_only", seed)
                fits = fit_head(fold, z, local, seed, device, opts["loss"], opts["epochs"], offset, (),
                                heads/f"{held}-{key}.pt")
                residual = fits[opts["epochs"]][0]
                forecasts[key] = add_residual(fold, anchor, residual, opts["weight"])
                per_seed.append(forecasts[key])
            forecasts[name] = np.mean(per_seed, axis=0)
        path = args.output/f"{held}.local.npz"
        write_forecast(path, forecasts, fold.support)
        hashes[held] = file_digest(path)
    pd.DataFrame(curves).to_csv(args.output/"refit_curves.csv", index=False)
    json_file(args.output/"lock.json", dict(
        benchmark="UnitedMet retrospective", source="CCLE non-Lung development donors",
        source_inputs=source.provenance(), source_audit=source.audit, source_assays=source_assays,
        source_epochs=SOURCE_EPOCHS, config_sha256=file_digest(args.config), inputs=inputs(data.path),
        prior_readout_lock_sha256=file_digest(args.readout_lock/"lock.json"),
        readout_settings=prior["choices"], pretraining=proof, forecasts=hashes, heads=inputs(heads),
        device=str(device),
    ))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("lock", "score"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--data", type=Path, default=Path("data/v3/processed"))
    p.add_argument("--root", type=Path, default=Path("data/v3"))
    p.add_argument("--config", type=Path, default=Path("configs/metabolic_v4.json"))
    p.add_argument("--output", type=Path, default=Path("artifacts/metabolic-v4/paired-transfer"))
    p.add_argument("--pretrained", type=Path, default=Path("artifacts/metabolic-v4/rna"))
    p.add_argument("--corpus", type=Path, default=Path("artifacts/metabolic-v3-training/corpus"))
    p.add_argument("--readout-lock", type=Path, default=Path("artifacts/metabolic-v4/adaptation"))
    args = p.parse_args()
    torch.set_num_threads(3)
    {"lock": lock, "score": score}[args.phase](args, read_json(args.config), Data(args.data))


if __name__ == "__main__":
    main()
