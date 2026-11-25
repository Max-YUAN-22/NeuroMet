"""Real observed-only RNA denoising across the audited v3 corpus."""
import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from torch.nn import functional as F

from data_pipeline.download import file_digest
from data_pipeline.metabolic_v3 import json_file
from metacompass.protein import seed_everything
from metacompass.training_runtime import atomic_save
from metacompass.v3_pretraining import matrix
from models.compass_adapter import resolve_device
from models.metabolic_v4 import RNAEncoder


def denoise(net, x, seen, mask):
    p = net(x.masked_fill(mask, 0), seen & ~mask)
    return (F.smooth_l1_loss(p, x, reduction="none") * mask).sum() / mask.sum().clamp_min(1)


def run(args):
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    cfg = json.loads(args.config.read_text())
    device = resolve_device(args.device)
    x, seen, fit, val = matrix(args.corpus)
    x, seen = x.to(device), seen.to(device)
    val_mask = (torch.rand((len(val), x.shape[1]), generator=torch.Generator().manual_seed(42))
                .to(device) < .30) & seen[val]
    records, checkpoints = [], {}
    for seed in cfg["seeds"]:
        seed_everything(seed, 3)
        rng = torch.Generator().manual_seed(seed)
        net = RNAEncoder(x.shape[1], cfg["width"]).to(device)
        # Use observedness only for deviations from the commonly measured panel.
        net.observed.weight.data.zero_()
        opt = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.03)
        best = float("inf")
        dest = output/f"rna-{seed}.pt"
        for epoch in range(1, cfg["pretrain_epochs"] + 1):
            net.train()
            losses = []
            for batch in torch.as_tensor(fit)[torch.randperm(len(fit), generator=rng)].split(128):
                mask = (torch.rand((len(batch), x.shape[1]), generator=rng).to(device) < .30) & seen[batch]
                opt.zero_grad(set_to_none=True)
                loss = denoise(net, x[batch], seen[batch], mask)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.)
                opt.step()
                losses.append(loss.detach())
            net.eval()
            with torch.inference_mode():
                valid = float(denoise(net, x[val], seen[val], val_mask))
            if valid < best:
                best, best_epoch = valid, epoch
                atomic_save({"state": net.state_dict(), "epoch": epoch, "seed": seed}, dest)
            records.append(dict(seed=seed, epoch=epoch, train_loss=float(torch.stack(losses).mean()),
                                validation_loss=valid))
        checkpoints[str(seed)] = dict(sha256=file_digest(dest), best_loss=best, best_epoch=best_epoch)
        pd.DataFrame(records).to_csv(output/"pretraining_curves.csv", index=False)
        print(f"seed={seed} best={best:.5f} epoch={best_epoch} device={device}", flush=True)
    json_file(output/"pretraining.json", dict(
        checkpoints=checkpoints, device=str(device), torch_version=str(torch.__version__),
        parameters=sum(p.numel() for p in net.parameters()),
        config_sha256=file_digest(args.config),
        corpus_sha256=file_digest(args.corpus/"corpus.local.npz"),
        axis_sha256=file_digest(args.corpus/"rna_axis.json"),
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--corpus", type=Path, default=Path("artifacts/metabolic-v3-training/corpus"))
    parser.add_argument("--config", type=Path, default=Path("configs/metabolic_v4.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/metabolic-v4/rna"))
    run(parser.parse_args())


if __name__ == "__main__":
    main()
