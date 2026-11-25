"""Frozen interaction transfer and matched clinical pathway-head ablations."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from scipy.stats import spearmanr
from sklearn.preprocessing import StandardScaler
from torch.nn import functional as F

from data_pipeline.clinical_research import load_clinical
from data_pipeline.compass_cohorts import binary_metrics
from data_pipeline.download import file_digest
from data_pipeline.research import registry_at
from metacompass.clinical_comparators import select_linear
from metacompass.clinical_optimization import feature_variants, inner_split, optimize_head
from metacompass.clinical_research import MetabolicFeatures, frozen_compass_features, overlap_prior, validate_cohorts
from metacompass.foundation import git_revision
from metacompass.independent_nsclc import load_nsclc
from metacompass.protein import seed_everything, write_json
from metacompass.structured_training import panels, rna_tokens
from metacompass.training_runtime import atomic_save, scheduler_for, snapshot
from models.compass_adapter import CompassAdapter, resolve_device
from models.structured_interaction import (InteractionEncoder, PathSpecificHead, StructuredStudent,
                                           count_parameters, normalized_membership)


def bootstrap_counts(y, seed, reps):
    rng = np.random.default_rng(seed)
    weights = np.zeros((reps, len(y)), dtype=np.int32)
    for label in (0, 1):
        ix = np.flatnonzero(y == label)
        picks = rng.choice(ix, size=(reps, len(ix)), replace=True)
        np.add.at(weights, (np.arange(reps)[:, None], picks), 1)
    return weights


def bootstrap_scores(y, scores, weights):
    # Collapse tied probabilities before computing both rank statistics.
    order = np.argsort(-scores)
    starts = np.r_[0, 1 + np.flatnonzero(np.diff(scores[order]))]
    totals = weights[:, order]
    tp = np.add.reduceat(totals * y[order], starts, axis=1)
    fp = np.add.reduceat(totals * (1 - y[order]), starts, axis=1)
    cum_tp = tp.cumsum(1)
    cum_all = (tp + fp).cumsum(1)
    area = (fp * (cum_tp - .5 * tp)).sum(1) / (tp.sum(1) * fp.sum(1))
    precision = np.divide(cum_tp, cum_all, where=cum_all > 0, out=np.zeros_like(cum_tp, dtype=float))
    ap = (tp * precision).sum(1) / tp.sum(1)
    return np.column_stack((area, ap))


def boot_delta(a, b):
    limits = np.quantile(a - b, [.025, .975], axis=0)
    return {key: limits[:, col].tolist() for col, key in enumerate(("auroc_delta_95ci", "auprc_delta_95ci"))}


def clinical_head(base, tokens, immune, y, fit, dev, test, groups, cfg, device, kind, direct=False, head_factory=None):
    seed_everything(cfg["seed"], cfg["threads"])
    if direct:
        center = tokens[fit].mean(0)
        scale = tokens[fit].std(0, unbiased=False).clamp_min(.05)
        tokens = (tokens - center) / scale
    base, tokens, immune = (x.to(device) for x in (base, tokens, immune))
    y = torch.as_tensor(y, dtype=torch.float32, device=device)
    model = (head_factory() if head_factory else PathSpecificHead(
        tokens.shape[-1], cfg["structured_head_width"], tokens.shape[1], kind)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = scheduler_for(opt, cfg)
    split = [[torch.as_tensor(np.flatnonzero(sel & (groups == name)), device=device)
              for name in sorted(set(groups[sel]))] for sel in (fit, dev)]

    def loss(part, regularize=False):
        scores = []
        for ix in split[part]:
            logit, contribution = model(base[ix], tokens[ix], immune[ix])
            value = F.binary_cross_entropy_with_logits(logit, y[ix])
            if regularize:
                value = value + cfg["residual_l2"] * contribution.sum(-1).square().mean()
            scores.append(value)
        return torch.stack(scores).mean()

    best, epoch_best, rows = float("inf"), 0, []
    for epoch in range(1, cfg["epochs"] + 1):
        opt.zero_grad(set_to_none=True)
        train_loss = loss(0, True)
        train_loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 3., error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            score = float(loss(1))
        rows.append({"epoch": epoch, "fit_loss": float(train_loss.detach()), "dev_bce": score,
                     "gradient": float(norm), "lr": opt.param_groups[0]["lr"]})
        if not np.isfinite(score):
            raise ValueError("Nonfinite clinical development BCE")
        if score < best - cfg["min_delta"]:
            best, epoch_best, state = score, epoch, snapshot(model)
        if scheduler:
            scheduler.step(score)
        if epoch >= cfg["min_epochs"] and epoch - epoch_best >= cfg["patience"]:
            break
    model.load_state_dict(state)
    t = tokens[test].detach().requires_grad_(True)
    i = immune[test].detach().requires_grad_(True)
    total, per_path = model(base[test], t, i)
    gt, gi = torch.autograd.grad(total.sum(), (t, i), allow_unused=True)
    diagnostics = {"selected_epoch": epoch_best, "parameters": count_parameters(model),
                   "metabolic_gradient": float(gt.flatten(1).norm(dim=1).median()),
                   "immune_gradient": float(gi.flatten(1).norm(dim=1).median()) if gi is not None else 0.,
                   "median_abs_residual": float(per_path.detach().sum(-1).abs().median())}
    saved = {"weights": state, "kind": kind}
    if direct:
        saved.update(center=center, scale=scale)
    return total.detach().cpu().numpy(), diagnostics, rows, saved, per_path.detach().abs().mean(0).cpu()


def load_pretrained(root, raw, device, foundation, checkpoint, transfer_dir, batch, output, names, joint=None):
    registry, digest = registry_at(root)
    genes, pathways, masks, ph = panels(root, registry)
    meta = torch.load(transfer_dir / "architecture.pt", map_location="cpu", weights_only=True)
    original = MetabolicFeatures(registry, digest, foundation, checkpoint, device)
    if original.hash != meta["metadata"]["foundation_sha256"] or ph != meta["metadata"]["program_sha256"] or digest != meta["metadata"]["registry_sha256"]:
        raise ValueError("Structured checkpoint provenance mismatch")
    student = StructuredStudent(original.width + 2, normalized_membership(masks[-1].T),
                                meta["studies"], 128, 7).to(device)
    student.load_state_dict(torch.load(transfer_dir / "student_structured_128.pt", map_location="cpu", weights_only=True))
    student.eval().requires_grad_(False)
    global_student = StructuredStudent(original.width + 2, normalized_membership(masks[-1].T),
                                       meta["studies"], 128, 7).to(device)
    global_student.load_state_dict(torch.load(transfer_dir / "student_mlp_128.pt", map_location="cpu", weights_only=True))
    global_student.eval().requires_grad_(False)
    rna_control = None
    if joint:
        rna_control = StructuredStudent(original.width + 2, normalized_membership(masks[-1].T),
                                         meta["studies"], 128, 7).to(device)
        rna_control.load_state_dict(torch.load(joint / "student_rna_control.pt", map_location="cpu", weights_only=True))
        rna_control.eval().requires_grad_(False)
    adapter = CompassAdapter(raw, root / "configs/compass.json", "pt", device)
    if adapter.sha256 != meta["metadata"]["compass_sha256"]:
        raise ValueError("COMPASS immune tower mismatch")
    cohorts = {n: load_nsclc(raw, adapter.genes, registry) if n == "GSE207422"
               else load_clinical(n, raw, adapter.genes, registry, root / "configs") for n in names}
    validate_cohorts(cohorts)
    encoders, hashes = {}, {}
    pretrain_cfg = meta["config"]
    sources = {n: (transfer_dir, n, r) for n, r in meta["models"].items()}
    if joint:
        joint_meta = torch.load(joint / "architecture.pt", map_location="cpu", weights_only=True)
        if joint_meta["metadata"] != meta["metadata"]:
            raise ValueError("Joint encoder provenance disagrees with CPTAC")
        sources.update({f"joint_{n}": (joint, n, r) for n, r in joint_meta["models"].items()})
    for name, (directory, source_name, record) in sources.items():
        enc = InteractionEncoder(original.width + 2, 128, pretrain_cfg["width"], pretrain_cfg["interaction_layers"],
                                 record["prior"]).to(device)
        path = directory / f"interaction_{source_name}.pt"
        enc.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        encoders[name] = enc.eval().requires_grad_(False)
        hashes[name] = file_digest(path)
    seed_everything(pretrain_cfg["seed"], pretrain_cfg["threads"])
    record = meta["models"]["full"]
    encoders["untrained"] = InteractionEncoder(original.width + 2, 128, pretrain_cfg["width"],
                                              pretrain_cfg["interaction_layers"], record["prior"]).to(device).eval()
    rows, base = {}, {}
    for n, cohort in cohorts.items():
        with torch.no_grad():
            scores, vectors = frozen_compass_features(adapter, cohort, batch, output.parent / "clinical_compass")
            scores = scores.drop(columns="CANCER")
            if list(scores) != meta["metadata"]["immune_axis"]:
                raise ValueError("Clinical immune concept axis does not agree with CPTAC")
            prior = overlap_prior(scores.columns, registry["pathways"])
            immune = torch.as_tensor(vectors.to_numpy(), dtype=torch.float32).reshape(len(scores), len(scores.columns), 32)
            rna = cohort.expression.reindex(columns=genes).to_numpy(np.float32)
            x = rna_tokens(original.tower, original.checkpoint, rna, masks[-1], batch, device)
            rna_orig, legacy = original.encode(cohort.metabolic_rna, batch)
            p = torch.cat([student.protein_tokens(a.to(device)).cpu() for a in x.split(batch)])
            local_projection = torch.cat([student.project(student.adapt(a.to(device))).cpu() for a in x.split(batch)])
            global_projection = torch.cat([global_student.project(global_student.adapt(a.to(device))).cpu()
                                           for a in x.split(batch)])
            vals = {"structured_projection": local_projection, "global_projection": global_projection,
                    "immune": immune, "scores": torch.as_tensor(scores.to_numpy()), "rna": rna_orig,
                    "legacy": legacy, "structured": p}
            if rna_control is not None:
                vals["structured_rna_control"] = torch.cat([rna_control.protein_tokens(a.to(device)).cpu()
                                                             for a in x.split(batch)])
            for mode, enc in encoders.items():
                actual = []
                for start in range(0, len(x), batch):
                    k = slice(start, start + batch)
                    paths = enc.prior.shape[0]
                    a, b, c = x[k,:paths].to(device), p[k,:paths].to(device), immune[k].to(device)
                    if mode in {"no_immune", "joint_no_immune"}:
                        c = torch.zeros_like(c)
                    if mode == "no_protein":
                        b = torch.zeros_like(b)
                    actual.append(enc(c, a, b, torch.zeros(a.shape[:2], dtype=torch.bool, device=device))[0].cpu())
                vals[f"interaction_{mode}"] = torch.cat(actual)
            rows[n] = vals
            base[n] = cohort.source_qc
        print(f"Clinical encoded {n}: {len(cohort.patients)}", flush=True)
    if joint:
        hashes["student_rna_control"] = file_digest(joint / "student_rna_control.pt")
    return cohorts, rows, prior, pathways, {**meta["metadata"], "interaction_weights": hashes, "clinical_cohorts": base,
                                            "legacy_sha256": file_digest(checkpoint),
                                            "global_student_sha256": file_digest(transfer_dir / "student_mlp_128.pt"),
                                            "structured_student_sha256": file_digest(transfer_dir / "student_structured_128.pt")}


def run(root, cfg_path, foundation, legacy, transfer, output, device, independent=False, joint=None):
    output.mkdir(parents=True, exist_ok=False)
    cfg = json.loads(cfg_path.read_text())
    device = resolve_device(device)
    protocols = {"primary": cfg["primary_cohorts"], "sensitivity": cfg["sensitivity_cohorts"]}
    if independent:
        names = cfg.get("independent_cohorts", [])
        if not names or set(names) & set(protocols["sensitivity"] + protocols["primary"]):
            raise ValueError("Independent cohorts must be newly audited and distinct from the known six")
        protocols = {"independent": [*protocols["primary"], *names]}
    names = list(dict.fromkeys(n for cohort_list in protocols.values() for n in cohort_list))
    cohorts, feats, prior, pathways, meta = load_pretrained(root, root / "data/raw", device, foundation, legacy,
                                                          transfer, 16, output, names, joint)
    metric_rows, trace, diag, path_rows, folds = [], [], [], [], {}
    variants = {"B_rna_additive": ("rna", "additive"), "C_original_additive": ("legacy", "additive"),
                "D_structured_additive": ("structured", "additive"), "D_bilinear": ("structured", "bilinear"),
                "E_pretrained": ("interaction_full", "additive"),
                "F_conditional": ("interaction_full", "conditional")}
    variants.update(D_local_projection=("structured_projection", "additive"),
                    D_global_projection=("global_projection", "additive"),
                    B_rna_bilinear=("rna", "bilinear"))
    variants.update({f"E_{name}": (f"interaction_{name}", "additive") for name in
                    ("no_immune", "shuffled_immune", "no_protein", "random_prior", "reactome_only", "untrained")})
    if joint:
        variants.update(D_rna_capacity_control=("structured_rna_control", "additive"),
                        E_joint=("interaction_joint_full", "additive"),
                        E_joint_no_immune=("interaction_joint_no_immune", "additive"),
                        F_joint_conditional=("interaction_joint_full", "conditional"))
    for protocol, selected in protocols.items():
        f = {key: torch.cat([feats[n][key] for n in selected]) for key in feats[selected[0]]}
        y = np.concatenate([cohorts[n].labels for n in selected])
        groups = np.repeat(selected, [len(cohorts[n].labels) for n in selected])
        for n in selected:
            if independent and n not in cfg["independent_cohorts"]:
                continue
            output_key = {"protocol": protocol, "cohort": n}
            test = groups == n
            fit, dev = inner_split(~test, y, groups, cfg)
            if independent:
                fit, dev = inner_split(np.isin(groups, cfg["primary_cohorts"]), y, groups, cfg)
            scale = StandardScaler().fit(f["scores"][fit])
            X = scale.transform(f["scores"])
            base_model, chosen = select_linear(X, y, fit, dev, groups, cfg["matched_grid"], cfg["seed"])
            base = torch.as_tensor(base_model.decision_function(X), dtype=torch.float32)
            predictions = {"A_immune": expit(base[test].numpy())}
            f_shuf, f_const = feature_variants(f["structured"], groups, fit, dev, test, cfg["seed"])
            choices = {name: (f[key], kind) for name, (key, kind) in variants.items()}
            reactome_only = f["structured"].clone()
            reactome_only[:, -7:] = 0
            choices.update(D_shuffle=(f_shuf, "additive"), D_constant=(f_const, "additive"),
                           D_no_program_readout=(reactome_only, "additive"))
            folds[f"{protocol}/{n}"] = {"immune": {"coef": torch.tensor(base_model.coef_),
                "intercept": torch.tensor(base_model.intercept_), "mean": torch.tensor(scale.mean_),
                "scale": torch.tensor(scale.scale_), **chosen}, "heads": {}}
            models = folds[f"{protocol}/{n}"]["heads"]
            for name, (tokens, kind) in choices.items():
                scores, diagnostic, curve, state, contributions = clinical_head(
                    base, tokens, f["immune"], y, fit, dev, test, groups, cfg, device, kind, True)
                predictions[name] = expit(scores)
                models[name] = state
                context = {**output_key, "model": name}
                diag.append({**context, **diagnostic, "rank_rho_immune": spearmanr(scores, base[test]).statistic})
                trace.extend({**context, **r} for r in curve)
                path_rows.extend({**context, "pathway": p["id"], "mean_abs_logit": float(v)}
                                 for p, v in zip(pathways[:len(contributions)], contributions, strict=True))
            res, state, curve = optimize_head(base, f["immune"], f["legacy"], torch.as_tensor(y, dtype=torch.float32),
                                              fit, dev, groups, cfg, device, prior, True, testing=test)
            predictions["C_historical_cross_attention"] = expit(res[0][test].numpy())
            models["C_historical_cross_attention"] = {"weights": state}
            trace.extend({**output_key, "model": "C_historical_cross_attention", **r} for r in curve)
            weights = bootstrap_counts(y[test], cfg["seed"], cfg["bootstrap_replicates"])
            boot = {n: bootstrap_scores(y[test], score, weights) for n, score in predictions.items()}
            for name, value in predictions.items():
                pair = boot_delta(boot[name], boot["A_immune"])
                second = boot_delta(boot[name], boot["D_structured_additive"])
                metric_rows.append({**output_key, "model": name, **binary_metrics(y[test], value), **pair,
                                    **{f"vs_structured_{k}": v for k, v in second.items()}})
            print(f"LOCO {protocol}/{n}: {int(test.sum())}", flush=True)
    for name, rows in (("metrics", metric_rows), ("curves", trace), ("diagnostics", diag), ("path_logits", path_rows)):
        pd.DataFrame(rows).to_csv(output / f"{name}.csv", index=False)
    path = output / "clinical_heads.pt"
    atomic_save(folds, path)
    write_json(output / "run.json", {**meta, "device": device, "git": git_revision(root),
                                    "clinical_config_sha256": file_digest(cfg_path),
                                    "clinical_checkpoint_sha256": file_digest(path)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--foundation", type=Path, required=True)
    parser.add_argument("--legacy", type=Path, required=True)
    parser.add_argument("--transfer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--independent", action="store_true")
    parser.add_argument("--joint", type=Path)
    args = parser.parse_args()
    run(Path(__file__).resolve().parents[1], args.config, args.foundation, args.legacy, args.transfer,
        args.output, args.device, args.independent, args.joint)
