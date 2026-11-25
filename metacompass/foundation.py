"""Train masked metabolic RNA reconstruction and export inference checkpoints."""

import json
import subprocess
from time import perf_counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from data_pipeline.download import file_digest
from data_pipeline.research import assemble_rna, registry_at, study_eligible
from metacompass.protein import seed_everything, statistics, write_json
from metacompass.training_runtime import atomic_save, memory_sample, scheduler_for, snapshot, synchronize
from models.compass_adapter import resolve_device
from models.research import HierarchicalMetabolicTower


def git_revision(root):
    info = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True)
    return info.stdout.strip() or None


def fit_rna(x):
    location, scale, _ = statistics(np.log2(1 + x))
    return torch.as_tensor(location, dtype=torch.float32), torch.as_tensor(scale, dtype=torch.float32)


def inputs(x, location, scale):
    raw = torch.as_tensor(x, dtype=torch.float32)
    observed = torch.isfinite(raw)
    transformed = (torch.log2(1 + raw) - location) / scale
    return torch.where(observed, transformed, 0), observed


def partitions(domains, fraction, seed):
    rng = np.random.default_rng(seed)
    train, validation = [], []
    for domain in sorted(set(domains)):
        seq = rng.permutation(np.flatnonzero(domains == domain))
        n_val = max(1, round(len(seq) * fraction)) if len(seq) > 1 else 0
        validation.extend(seq[:n_val])
        train.extend(seq[n_val:])
    if not train or not validation:
        raise ValueError("Both metabolic pretraining partitions must be nonempty")
    return np.array(train), np.array(validation)


def random_mask(observed, probability, rng):
    return (torch.rand(observed.shape, generator=rng) < probability) & observed


def masked_reconstruction(prediction, target, masked):
    return torch.where(masked, F.smooth_l1_loss(prediction, target, reduction="none"), 0).sum() / masked.sum().clamp_min(1)


def reconstruction(model, x, observed, prob, rng):
    masked = random_mask(observed.cpu(), prob, rng).to(x.device)
    prediction, _ = model(x, observed, masked)
    return masked_reconstruction(prediction, x, masked)


def load_foundation(checkpoint, registry, registry_hash, device):
    if checkpoint["schema"] != "metabolic-foundation-v1" or checkpoint["registry_sha256"] != registry_hash:
        raise ValueError("Metabolic checkpoint and registry differ")
    model = HierarchicalMetabolicTower(registry, **checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["encoder"])
    return model


def train_foundation(args, root):
    cfg = json.loads((args.config or root / "configs" / "foundation.json").read_text())
    output = args.output or root / "artifacts" / "research" / "foundation"
    output.mkdir(parents=True, exist_ok=True)
    registry, digest = registry_at(root)
    source = args.rna or (args.cache / "tcga_RSEM_gene_tpm.gz")
    if not source.is_file():
        if not cfg.get("allow_cptac_only"):
            raise ValueError("Provide the public Xena TCGA matrix via --rna or the configured cache")
        source = None
    x, ids, domains, report = assemble_rna(args.cache, study_eligible(root, args.cache), registry, source,
                                          cfg["withhold_cptac_studies"])
    train, validation = partitions(domains, cfg["validation_fraction"], cfg["seed"])
    limit = cfg.get("training_limit")
    if limit:
        train = np.random.default_rng(cfg["seed"]).permutation(train)[:limit]
    device = resolve_device(args.device)
    seed_everything(cfg["seed"], cfg["threads"])
    location, scale = fit_rna(x[train])
    values, observed = inputs(x, location, scale)
    tower = HierarchicalMetabolicTower(registry, **cfg["model"]).to(device)
    generator = torch.Generator().manual_seed(cfg["seed"])
    optimizer = torch.optim.AdamW(tower.parameters(), lr=cfg["lr"])
    scheduler = scheduler_for(optimizer, cfg)
    rows, baselines = [], []
    best = float("inf")
    best_epoch, updates = 0, 0
    checkpoint = output / "metabolic_foundation.pt"
    private_split = {key: [{"patient": ids[i], "source": domains[i]} for i in ix]
                     for key, ix in (("train", train), ("validation", validation))}
    split = output / "split.local.json"
    write_json(split, private_split)
    payload = {"schema": "metabolic-foundation-v1", "model_config": cfg["model"],
               "rna_location": location, "rna_scale": scale, "registry_sha256": digest,
               "withhold_cptac_studies": cfg["withhold_cptac_studies"],
               "exposed_patient_ids": ids[np.concatenate((train, validation))].tolist(),
               "sources": report, "config": cfg}
    if cfg.get("diagnostics"):
        from metacompass.foundation_diagnostics import simple_baselines

        baselines = simple_baselines(tower, values, observed, train, validation, cfg, device)
        pd.DataFrame(baselines).to_csv(output / "reconstruction_baselines.csv", index=False)
    for epoch in range(cfg["epochs"]):
        synchronize(device)
        started = perf_counter()
        totals, gradients, memory = {}, [], {}
        order = np.random.default_rng(cfg["seed"] + epoch).permutation(train)
        lr = optimizer.param_groups[0]["lr"]
        for training, indices in ((True, order), (False, validation)):
            tower.train(training)
            rng = generator if training else torch.Generator().manual_seed(cfg["seed"] + 1)
            losses = []
            for start in range(0, len(indices), cfg["batch_size"]):
                group = indices[start:start + cfg["batch_size"]]
                cpu_mask = random_mask(observed[group], cfg["mask_fraction"], rng)
                n_masked = int(cpu_mask.sum())
                if not n_masked:
                    continue
                vals, mask, hold = [t.to(device) for t in (values[group], observed[group], cpu_mask)]
                with torch.set_grad_enabled(training):
                    out, _ = tower(vals, mask, hold)
                    loss = masked_reconstruction(out, vals, hold)
                    if training:
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        gradients.append(float(torch.nn.utils.clip_grad_norm_(tower.parameters(), 1, error_if_nonfinite=True)))
                        optimizer.step()
                        updates += 1
                losses.append((float(loss.detach()), n_masked))
                for key, number in memory_sample(device).items():
                    memory[key] = max(memory.get(key, 0), number)
            if not losses:
                raise ValueError("No observed RNA values selected for masking")
            totals["train" if training else "validation"] = sum(a * n for a, n in losses) / sum(n for _, n in losses)
        synchronize(device)
        if not np.isfinite(list(totals.values())).all():
            raise ValueError("Nonfinite masked reconstruction")
        rows.append({"epoch": epoch + 1, **totals, "seconds": perf_counter() - started, "lr": lr,
                     "updates": updates, "grad_norm_mean": float(np.mean(gradients)),
                     "grad_norm_max": max(gradients), **memory})
        print(json.dumps(rows[-1]), flush=True)
        pd.DataFrame(rows).to_csv(output / "learning_curve.csv", index=False)
        if totals["validation"] < best - cfg.get("min_delta", 0):
            best, best_epoch = totals["validation"], epoch + 1
            atomic_save({**payload, "encoder": snapshot(tower), "best_epoch": best_epoch}, checkpoint)
        if scheduler:
            scheduler.step(totals["validation"])
        if epoch + 1 >= cfg.get("min_epochs", 1) and epoch + 1 - best_epoch >= cfg.get("patience", cfg["epochs"]):
            break
    if cfg.get("diagnostics"):
        from metacompass.foundation_diagnostics import representation_probe

        trained = load_foundation(torch.load(checkpoint, map_location="cpu", weights_only=True), registry, digest, device)
        seed_everything(cfg["seed"], cfg["threads"])
        random = HierarchicalMetabolicTower(registry, **cfg["model"]).to(device)
        probe = representation_probe(trained, random, registry, values, observed, train, validation, cfg, device)
        pd.DataFrame(probe).to_csv(output / "pathway_probe.csv", index=False)
    write_json(output / "run.json", {"source_qc": report, "n_train": len(train), "n_validation": len(validation),
                "checkpoint_sha256": file_digest(checkpoint), "split_sha256": file_digest(split),
                "config_sha256": file_digest(args.config or root / "configs" / "foundation.json"),
                "registry_sha256": digest, "parameters": sum(p.numel() for p in tower.parameters()),
                "config": cfg, "device": device, "parameter_device": str(next(tower.parameters()).device),
                "git_revision": git_revision(root), "torch": str(torch.__version__),
                "epochs_completed": len(rows), "best_epoch": best_epoch, "updates": updates,
                "best_validation": best})
