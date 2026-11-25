"""Denoise within-sample RNA ranks on the inherited leakage-audited corpus."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from data_pipeline.download import file_digest
from data_pipeline.metabolic_v3 import json_file
from metacompass.protein import seed_everything
from metacompass.training_runtime import atomic_save
from metacompass.v5_data import rank_expression
from models.metabolic_v4 import RNAEncoder


def _loss(model, x, seen, masked):
    prediction = model(x.masked_fill(masked, 0), seen & ~masked)
    error = F.smooth_l1_loss(prediction, x, reduction="none")
    return (error * masked).sum() / masked.sum().clamp_min(1)


def run(args):
    config = json.loads(args.config.read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    with np.load(args.corpus / "corpus.local.npz") as archive:
        ranked, seen = rank_expression(archive["rna"])
        fit, validation = archive["fit"], archive["val"]
    x = torch.from_numpy(np.nan_to_num(ranked, nan=0.0))
    seen = torch.from_numpy(seen)
    validation_rows = torch.as_tensor(validation)
    fixed_generator = torch.Generator().manual_seed(config["pretrain_validation_seed"])
    validation_mask = (
        torch.rand((len(validation), x.shape[1]), generator=fixed_generator)
        < config["pretrain_mask_fraction"]
    ) & seen[validation_rows]
    records, proof = [], {}
    for seed in config["seeds"]:
        seed_everything(seed, config["pretrain_threads"])
        model = RNAEncoder(x.shape[1], config["width"])
        model.observed.weight.data.zero_()
        model.observed.weight.requires_grad_(False)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=config["pretrain_learning_rate"], weight_decay=config["pretrain_weight_decay"]
        )
        best_loss = float("inf")
        best_epoch = 0
        destination = args.output / f"rank-rna-{seed}.pt"
        started = perf_counter()
        generator = torch.Generator().manual_seed(seed)
        for epoch in range(1, config["pretrain_epochs"] + 1):
            model.train()
            order = torch.as_tensor(fit)[torch.randperm(len(fit), generator=generator)]
            losses = []
            for rows in order.split(config["pretrain_batch_size"]):
                mask = (
                    torch.rand((len(rows), x.shape[1]), generator=generator)
                    < config["pretrain_mask_fraction"]
                ) & seen[rows]
                optimizer.zero_grad(set_to_none=True)
                loss = _loss(model, x[rows], seen[rows], mask)
                loss.backward()
                gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
                optimizer.step()
                losses.append((float(loss.detach()), int(mask.sum()), float(gradient)))
            model.eval()
            with torch.inference_mode():
                valid = float(_loss(model, x[validation_rows], seen[validation_rows], validation_mask))
            record = {
                "seed": seed, "epoch": epoch,
                "train_loss": sum(loss * count for loss, count, _ in losses) / max(1, sum(n for _, n, _ in losses)),
                "validation_loss": valid,
                "gradient_norm_mean": float(np.mean([value for _, _, value in losses])),
                "seconds": perf_counter() - started,
            }
            records.append(record)
            print(json.dumps(record), flush=True)
            if valid < best_loss:
                best_loss, best_epoch = valid, epoch
                atomic_save({"state": model.state_dict(), "seed": seed, "epoch": epoch}, destination)
            pd.DataFrame(records).to_csv(args.output / "pretraining_curves.csv", index=False)
        proof[str(seed)] = {
            "checkpoint_sha256": file_digest(destination),
            "best_validation_loss": best_loss, "best_epoch": best_epoch,
        }
    json_file(args.output / "pretraining.json", {
        "objective": "masked within-sample rank reconstruction",
        "samples_fit": len(fit), "samples_validation": len(validation),
        "genes": int(x.shape[1]), "parameters": sum(p.numel() for p in model.parameters()),
        "corpus_sha256": file_digest(args.corpus / "corpus.local.npz"),
        "axis_sha256": file_digest(args.corpus / "rna_axis.json"),
        "config_sha256": file_digest(args.config), "torch_version": str(torch.__version__),
        "device": "cpu", "checkpoints": proof,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=Path("artifacts/metabolic-v3-training/corpus"))
    parser.add_argument("--config", type=Path, default=Path("configs/metabolic_v5_pretraining.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/metabolic-v5/pretraining"))
    run(parser.parse_args())


if __name__ == "__main__":
    main()
