"""Pathway-masked pretraining of an inductive human bulk RNA encoder."""
import argparse
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from data_pipeline.download import file_digest
from data_pipeline.metabolic_v3 import json_file
from metacompass.training_runtime import atomic_save


TRANSFORM = "log-expression/sample-median-MAD-1.4826-floor0.25-clip6/v1"


def transform(raw):
    """Transform already log-scaled RNA, using only measured genes in each specimen."""
    raw = np.asarray(raw, dtype=np.float32)
    if raw.ndim != 2:
        raise ValueError("Expected samples by genes")
    seen = np.isfinite(raw)
    if not seen.any(axis=1).all():
        raise ValueError("Sample without measured genes")
    output = np.empty_like(raw)
    for start in range(0, len(raw), 256):
        rows = slice(start, start + 256)
        block = np.where(seen[rows], raw[rows], np.nan)
        residual = block - np.nanmedian(block, axis=1, keepdims=True)
        mad = np.nanmedian(np.abs(residual), axis=1, keepdims=True)
        z = np.clip(residual / np.maximum(1.4826 * mad, 0.25), -6, 6)
        output[rows] = np.where(seen[rows], z, 0.0)
    return output, seen


class MetabolicEncoder(nn.Module):
    def __init__(self, genes, width=256, hidden=768):
        super().__init__()
        self.width = width
        self.missing = nn.Parameter(torch.zeros(genes))
        self.stem = nn.Sequential(nn.Linear(genes, hidden), nn.LayerNorm(hidden), nn.GELU(),
                                  nn.Linear(hidden, width))
        self.block = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, hidden), nn.GELU(),
                                   nn.Linear(hidden, width))
        self.norm = nn.LayerNorm(width)

    def encode(self, x, mask):
        z = self.stem(torch.where(mask, x, self.missing))
        return self.norm(z + self.block(z))

    def forward(self, x, mask):
        return self.encode(x, mask)


def load_encoder(path, axis=None):
    bundle = torch.load(path, weights_only=True, map_location="cpu")
    if bundle["transform"] != TRANSFORM or (axis is not None and axis != bundle["axis"]):
        raise ValueError("Pretrained RNA transform or gene registry mismatch")
    model = MetabolicEncoder(**bundle["architecture"])
    model.load_state_dict(bundle["encoder"])
    return model


class PathwayDenoiser(nn.Module):
    def __init__(self, architecture):
        super().__init__()
        self.encoder = MetabolicEncoder(**architecture)
        self.decoder = nn.Sequential(nn.Linear(architecture["width"], architecture["hidden"]), nn.GELU(),
                                     nn.Linear(architecture["hidden"], architecture["genes"]))

    def forward(self, x, observed):
        return self.decoder(self.encoder.encode(x, observed))


def objective(model, x, seen, membership, rng, fraction):
    # An entire curated subsystem is held out along with random observed genes.
    subsystem = torch.randint(len(membership), (len(x),), generator=rng)
    pathway = membership[subsystem].to(x.device) & seen
    random = (torch.rand(x.shape, generator=rng) < fraction).to(x.device) & seen
    withheld = pathway | random
    error = F.smooth_l1_loss(model(x, seen & ~withheld), x, reduction="none")
    def per_sample(mask):
        count = mask.sum(1)
        return ((error * mask).sum(1) / count.clamp_min(1)).sum() / (count > 0).sum().clamp_min(1)
    return 0.5 * (per_sample(random) + per_sample(pathway))


def train(args):
    folder = args.output
    folder.mkdir(parents=True, exist_ok=args.resume)
    config = json.loads(args.config.read_text())
    corpus = json.loads((args.data / "pretrain_corpus.json").read_text())
    axis = json.loads((args.data / "axis.json").read_text())
    source_hash = file_digest(args.data / "pretrain_corpus.json")
    config_hash = file_digest(args.config)
    for name, expected in corpus["prepared_sha256"].items():
        if file_digest(args.data / name) != expected:
            raise ValueError(f"Prepared corpus changed: {name}")
    torch.set_num_threads(args.threads)
    torch.manual_seed(config["seed"])
    rng = torch.Generator().manual_seed(config["seed"])
    x = torch.from_numpy(np.load(args.data / "x.npy")).to(args.device)
    seen = torch.from_numpy(np.load(args.data / "seen.npy")).to(args.device)
    membership = torch.from_numpy(np.load(args.data / "membership.npy"))
    samples = pd.read_csv(args.data / "split.local.tsv", sep="\t")
    fit = torch.from_numpy(np.flatnonzero(samples.subset.eq("train")))
    validation = {name: torch.from_numpy(np.flatnonzero(samples.subset.eq("validation") & samples.source.eq(name)))
                  for name in samples.source.unique()}
    validation = {name: rows for name, rows in validation.items() if len(rows)}
    architecture = dict(genes=x.shape[1], width=config["width"], hidden=config["hidden"])
    model = PathwayDenoiser(architecture).to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=config["epochs"], eta_min=config["lr"] / 12)
    best = float("inf")
    curve = []
    batch = config["batch_size"]
    if args.resume:
        state = torch.load(folder / "resume.pt", map_location="cpu", weights_only=True)
        if (state["corpus_sha256"], state["config_sha256"]) != (source_hash, config_hash):
            raise ValueError("Resume requires the original corpus and config")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["scheduler"])
        rng.set_state(state["rng"])
        curve, best = state["curve"], state["best"]
    peak_mps = 0
    for epoch in range(len(curve) + 1, config["epochs"] + 1):
        start = time.perf_counter()
        order = fit[torch.randperm(len(fit), generator=rng)]
        model.train()
        total = torch.zeros((), device=args.device)
        for rows in order.split(batch):
            rows = rows.to(args.device)
            opt.zero_grad(set_to_none=True)
            loss = objective(model, x[rows], seen[rows], membership, rng, config["mask_fraction"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            total += loss.detach() * len(rows)
        loss = float(total.cpu()) / len(fit)
        if not np.isfinite(loss):
            raise FloatingPointError("Nonfinite training loss")
        model.eval()
        val = {}
        with torch.inference_mode():
            for name, indices in validation.items():
                vrng = torch.Generator().manual_seed(config["validation_seed"])
                scores = []
                for rows in indices.split(batch):
                    rows = rows.to(args.device)
                    value = objective(model, x[rows], seen[rows], membership, vrng, config["mask_fraction"])
                    scores.append(float(value.cpu()) * len(rows))
                val[name] = sum(scores) / len(indices)
        metric = float(np.mean(list(val.values())))
        seconds = time.perf_counter() - start
        record = dict(epoch=epoch, train=loss, valid_macro=metric, **val, seconds=seconds,
                      training_rows=len(fit), unique_fit_donors=samples.loc[order.numpy(), "donor"].nunique(),
                      updates=int(np.ceil(len(fit) / batch)), learning_rate=opt.param_groups[0]["lr"],
                      train_examples_per_epoch_second=len(fit) / seconds)
        curve.append(record)
        if metric < best:
            best = metric
            atomic_save(dict(encoder={k: v.cpu() for k, v in model.encoder.state_dict().items()},
                             axis=axis, architecture=architecture, transform=TRANSFORM, epoch=epoch,
                             validation=metric, corpus_sha256=source_hash, config_sha256=config_hash),
                        folder / "encoder.pt")
        schedule.step()
        atomic_save(dict(model=model.state_dict(), optimizer=opt.state_dict(), scheduler=schedule.state_dict(),
                         rng=rng.get_state(), curve=curve, best=best, corpus_sha256=source_hash,
                         config_sha256=config_hash), folder / "resume.pt")
        pd.DataFrame(curve).to_csv(folder / "pretrain_curve.csv", index=False)
        if args.device == "mps":
            peak_mps = max(peak_mps, torch.mps.driver_allocated_memory())
        print(json.dumps(record), flush=True)
    # The validation baseline sees the same fixed masks and held-out donors.
    # Its gene-wise mean uses observed fitting specimens only.
    gene_sum = torch.zeros(x.shape[1], device=args.device)
    gene_count = torch.zeros_like(gene_sum)
    for rows in fit.split(batch):
        rows = rows.to(args.device)
        gene_sum += (x[rows] * seen[rows]).sum(0)
        gene_count += seen[rows].sum(0)
    gene_mean = gene_sum / gene_count.clamp_min(1)
    def constant(values, observed):
        return gene_mean.expand_as(values)
    null_errors = {}
    with torch.inference_mode():
        for name, indices in validation.items():
            fixed = torch.Generator().manual_seed(config["validation_seed"])
            weighted = []
            for rows in indices.split(batch):
                rows = rows.to(args.device)
                baseline = objective(constant, x[rows], seen[rows], membership, fixed, config["mask_fraction"])
                weighted.append(float(baseline.cpu()) * len(rows))
            null_errors[name] = sum(weighted) / len(indices)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    json_file(folder / "pretrain_run.json", dict(
        config=config, corpus_sha256=source_hash, config_sha256=config_hash, device=args.device,
        torch_version=str(torch.__version__), parameters=sum(p.numel() for p in model.parameters()),
        encoder_parameters=sum(p.numel() for p in model.encoder.parameters()), architecture=architecture,
        epochs=len(curve), optimizer_updates=sum(row["updates"] for row in curve),
        sample_instances=len(curve) * len(fit), encoder_sha256=file_digest(folder / "encoder.pt"),
        resume_sha256=file_digest(folder / "resume.pt"), best_validation=best, process_peak_rss_bytes=rss,
        mps_driver_bytes_at_epoch_boundaries_max=peak_mps, transform=TRANSFORM,
        training_gene_mean_validation_loss=null_errors,
        coverage_by_source=samples.groupby(["source", "subset"]).size().unstack(fill_value=0).to_dict("index"),
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/v6/pretrain"))
    parser.add_argument("--config", type=Path, default=Path("configs/metabolic_v6_pretrain.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/metabolic-v6/pretraining"))
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    train(parser.parse_args())
