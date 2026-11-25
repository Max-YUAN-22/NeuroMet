"""Train-only residual selection and clinical feature diagnostics."""

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.nn import functional as F

from metacompass.protein import seed_everything
from metacompass.training_runtime import scheduler_for, snapshot
from models.clinical_research import ClinicalResidual


def inner_split(outer_train, labels, groups, cfg):
    selected = np.zeros(len(outer_train), dtype=bool)
    if not cfg.get("validation_fraction"):
        return outer_train.copy(), selected
    for i, name in enumerate(sorted(set(groups[outer_train]))):
        ids = np.flatnonzero(outer_train & (groups == name))
        counts = np.bincount(labels[ids].astype(int), minlength=2)
        if counts.min() < 2:
            raise ValueError(f"{name} lacks both classes in sufficient numbers for inner selection")
        size = max(2, int(np.ceil(len(ids) * cfg["validation_fraction"])))
        _, subset = train_test_split(ids, test_size=size, stratify=labels[ids], random_state=cfg["seed"] + i)
        selected[subset] = True
    return outer_train & ~selected, selected


def permute_tokens(values, groups, fit, dev, outer, seed):
    rng = np.random.default_rng(seed)
    output = values.clone()
    for split in (fit, dev, outer):
        for group in sorted(set(groups[split])):
            idx = rng.permutation(np.flatnonzero(split & (groups == group)))
            output[idx] = values[np.roll(idx, 1)]
    return output


def feature_variants(values, groups, fit, dev, testing, seed):
    return (permute_tokens(values, groups, fit, dev, testing, seed),
            values[fit].mean(0, keepdim=True).expand_as(values).contiguous())


def merge_feature_channels(tokens, channels, fit):
    chosen = channels[fit]
    mean, scale = chosen.mean(0), chosen.std(0, unbiased=False).clamp_min(.01)
    return torch.cat((tokens, (channels - mean) / scale), dim=-1)


def optimize_head(base, immune, metabolic, labels, train, dev, groups, cfg, device, prior, interaction, conditional=False, testing=None):
    seed_everything(cfg["seed"], cfg["threads"])
    head = ClinicalResidual(metabolic.shape[-1], cfg["width"], cfg["heads"], interaction, prior, conditional).to(device)
    base, immune, metabolic, labels = (v.to(device) for v in (base, immune, metabolic, labels))

    def grouped(mask):
        return [(base[ix], immune[ix], metabolic[ix], labels[ix])
                for group in sorted(set(groups[mask]))
                for ix in [torch.as_tensor(np.flatnonzero(mask & (groups == group)), device=device)]]

    fixed, validation = grouped(train), grouped(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = scheduler_for(opt, cfg)
    best, best_epoch, state = float("inf"), 0, None
    names = {
        "metabolic": [head.alpha_metabolic, *head.metabolic.parameters(), *head.met_effect.parameters()],
        "interaction": [head.alpha_interaction, *head.immune.parameters(), *head.interaction_effect.parameters(),
                        *head.immune_reads_metabolic.parameters(), *head.metabolic_reads_immune.parameters()] if interaction else [],
    }

    if conditional:
        names["interaction"].extend(head.interaction_gate.parameters())

    def objective(entries, regularize):
        values = []
        for b, i, m, y in entries:
            total, met, inter = head(b, i, m)
            loss = F.binary_cross_entropy_with_logits(total, y)
            values.append(loss + cfg["residual_l2"] * (met.square() + inter.square()).mean() if regularize else loss)
        return torch.stack(values).mean()

    curve = []
    for epoch in range(1, cfg["epochs"] + 1):
        opt.zero_grad(set_to_none=True)
        loss = objective(fixed, True)
        loss.backward()
        row = {"epoch": epoch, "loss": float(loss.detach()), "lr": opt.param_groups[0]["lr"]}
        for key, params in names.items():
            norms = [p.grad.detach().norm() for p in params if p.grad is not None]
            row[f"gradient_{key}"] = float(torch.stack(norms).norm()) if norms else 0.
        torch.nn.utils.clip_grad_norm_(head.parameters(), 5, error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            row.update(alpha_metabolic=float(head.alpha_metabolic),
                       alpha_interaction=float(head.alpha_interaction) if interaction else 0.)
            if validation:
                row["validation_bce"] = float(objective(validation, False))
        curve.append(row)
        if not validation:
            best_epoch = epoch
            continue
        score = row["validation_bce"]
        if not np.isfinite(score):
            raise ValueError("Nonfinite clinical inner validation loss")
        if score < best - cfg.get("min_delta", 0.):
            best, best_epoch, state = score, epoch, snapshot(head)
        if scheduler:
            scheduler.step(score)
        if epoch >= cfg.get("min_epochs", 1) and epoch - best_epoch >= cfg.get("patience", cfg["epochs"]):
            break
    if state is not None:
        head.load_state_dict(state)
    for row in curve:
        row["is_best"] = row["epoch"] == best_epoch
    head.eval()
    with torch.no_grad():
        outputs = tuple(v.cpu() for v in head(base, immune, metabolic))
    if testing is not None:
        i = immune[testing].detach().requires_grad_(True)
        m = metabolic[testing].detach().requires_grad_(True)
        logits = head(base[testing], i, m)[0]
        gradients = torch.autograd.grad(logits.sum(), (i, m), allow_unused=True)
        for axis, grad in zip(("immune", "metabolic"), gradients, strict=True):
            norms = grad.flatten(1).norm(dim=1).detach().cpu().numpy() if grad is not None else np.zeros(len(i))
            curve[best_epoch - 1][f"heldout_input_gradient_{axis}_median"] = float(np.median(norms))
            curve[best_epoch - 1][f"heldout_input_gradient_{axis}_q95"] = float(np.quantile(norms, .95))
    return outputs, snapshot(head), curve


def logit_distribution(values):
    a = np.asarray(values)
    return {"mean": float(a.mean()), "std": float(a.std()),
            "abs_median": float(np.median(np.abs(a))), "q05": float(np.quantile(a, .05)),
            "q95": float(np.quantile(a, .95))}
