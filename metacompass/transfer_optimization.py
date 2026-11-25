"""Matched development selection, protein transfer controls and optimization diagnostics."""

from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from metacompass.training_runtime import scheduler_for, snapshot, synchronize
from models.proteomic_transfer import ContrastiveVAEBaseline, ProteinStudent, ProteinTeacher, masked_huber, paired_contrastive


def derangement(size, rng):
    if size < 2:
        raise ValueError("Shuffled protein control requires two or more training cases")
    order = rng.permutation(size)
    lookup = np.empty(size, dtype=int)
    lookup[order] = np.roll(order, 1)
    return lookup


def embedding_stats(x):
    x = torch.cat(x).numpy()
    std = x.std(axis=0)
    norm = np.linalg.norm(x, axis=1)
    unit = x / np.maximum(norm[:, None], 1e-12)
    n = len(unit)
    centered = x - x.mean(0)
    spectrum = np.square(np.linalg.svd(centered, compute_uv=False))
    distribution = spectrum / max(spectrum.sum(), 1e-12)
    positive = distribution > 0
    rank = np.exp(-(distribution[positive] * np.log(distribution[positive])).sum()) if positive.any() else 0.0
    return {"mean_feature_std": float(std.mean()), "median_norm": float(np.median(norm)),
            "pairwise_cosine": float((np.square(unit.sum(0)).sum() - np.square(unit).sum()) / max(n * (n - 1), 1)),
            "effective_rank": float(rank)}


def build_transfer_model(tower, cfg, indices):
    return ProteinStudent(tower.pathway.shape[-1], tower.gene_path, len(indices), cfg["width"], len(cfg["contrasts"]),
                          use_adapter=cfg.get("encoder_mode") != "head_only")


def fit_optimized(tower, datasets, cfg, device):
    from metacompass.proteomic_transfer import grouped_batches

    train, validation = datasets["train"], datasets["validation"]
    example = next(iter(train.values()))
    genes = example["protein"].shape[1]
    studies = {name: i for i, name in enumerate(train)}
    teacher = ProteinTeacher(genes, cfg["width"]).to(device)
    student = build_transfer_model(tower, cfg, studies).to(device)
    vae = ContrastiveVAEBaseline(genes, cfg["width"]).to(device) if cfg.get("fit_vae", True) else None
    control = cfg["supervision"]
    final = tower.context.layers[-1]
    norm = tower.context.norm
    tuning = [*final.parameters(), *norm.parameters()] if cfg["encoder_mode"] == "partial_unfreeze" else []
    for weights in tuning:
        weights.requires_grad_(True)
    maps = {key: derangement(len(data["protein"]), np.random.default_rng(cfg["seed"] + i))
            for i, (key, data) in enumerate(train.items())} if control == "shuffled" else {}
    phases = [("student", student, cfg["student_epochs"])]
    if control != "rna_only":
        phases.insert(0, ("teacher", teacher, cfg["teacher_epochs"]))
    if vae is not None:
        phases.append(("contrastive_vae_adapted", vae, cfg["student_epochs"]))
    curves, developer, representations, retrieval = [], [], [], []
    for name, net, cap in phases:
        params = [{"params": [p for p in net.parameters() if p.requires_grad], "lr": cfg["lr"]}]
        if name == "student" and tuning:
            params.append({"params": tuning, "lr": cfg["unfreeze_lr"]})
        optimizer = torch.optim.AdamW(params)
        scheduler = scheduler_for(optimizer, cfg)
        rng = np.random.default_rng(cfg["seed"])
        random_masks = torch.Generator().manual_seed(cfg["seed"])
        best, epoch_best, state, tuned = float("inf"), 0, None, None
        for epoch in range(1, cap + 1):
            synchronize(device)
            started = perf_counter()
            net.train()
            final.train(name == "student" and bool(tuning))
            metrics = []
            for study, ix in grouped_batches({k: v["protein"] for k, v in train.items()}, cfg["batch_size"], rng):
                data = train[study]
                pair = maps[study][ix] if study in maps and name == "student" else ix
                protein = data["protein"][pair].to(device)
                mask = protein.isfinite()
                if name == "teacher":
                    known = (torch.rand(protein.shape, generator=random_masks).to(device) < .25) & mask
                    loss = masked_huber(teacher(protein, mask & ~known), protein.masked_fill(~known, torch.nan))
                    components = {"denoising": loss}
                elif name == "student":
                    source = data["ssl_path" if control == "rna_only" else "path"][ix].to(device)
                    if tuning:
                        source = tower.final_layer(source)
                    pred, res, con, embed = student(source, studies[study])
                    if control == "rna_only":
                        components = {"rna_reconstruction": masked_huber(pred, data["ssl_target"][ix].to(device))}
                        loss = components["rna_reconstruction"]
                    else:
                        with torch.no_grad():
                            target = teacher.embed(protein, mask)
                        components = {"abundance": masked_huber(pred, protein),
                                      "residual": masked_huber(res, data["residual"][pair].to(device)),
                                      "program": masked_huber(con, data["contrasts"][pair].to(device)),
                                      "alignment": paired_contrastive(embed, target, cfg["temperature"])}
                        loss = (components["abundance"] + .5 * components["residual"] + .25 * components["program"]
                                + .1 * components["alignment"])
                else:
                    re = vae.project_rna(data["rna"][ix].to(device))
                    pe = vae.protein.embed(protein, mask)
                    pred, kl = vae.decode(pe, sample=True)
                    rpred, _ = vae.decode(re)
                    components = {"protein_reconstruction": masked_huber(pred, protein),
                                  "alignment": paired_contrastive(re, pe, cfg["temperature"]),
                                  "abundance": masked_huber(rpred, protein), "kl": kl}
                    loss = (components["protein_reconstruction"] + .01 * kl + .25 * components["alignment"]
                            + .5 * components["abundance"])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                grads = torch.nn.utils.clip_grad_norm_(net.parameters(), 2., error_if_nonfinite=True)
                grad_tuned = (torch.nn.utils.clip_grad_norm_(tuning, 1., error_if_nonfinite=True)
                              if name == "student" and tuning else grads.new_zeros(()))
                optimizer.step()
                components.update(train=loss, grad_norm=grads, encoder_grad_norm=grad_tuned)
                metrics.append(torch.stack([v.detach() for v in components.values()]))
            net.eval()
            final.eval()
            study_losses, pool, alignment_rows = [], {}, []
            rng_val = torch.Generator().manual_seed(cfg["seed"] + 1)
            with torch.no_grad():
                for study, data in validation.items():
                    p = data["protein"].to(device)
                    mask = p.isfinite()
                    if name == "teacher":
                        known = (torch.rand(p.shape, generator=rng_val).to(device) < .25) & mask
                        y = p.masked_fill(~known, torch.nan)
                        pred = teacher(p, mask & ~known)
                    elif name == "student":
                        source = data["ssl_path" if control == "rna_only" else "path"].to(device)
                        if tuning:
                            source = tower.final_layer(source)
                        pred, res, con, embed = student(source, studies[study])
                        y = data["ssl_target"].to(device) if control == "rna_only" else p
                        pool.setdefault("student", []).append(embed.cpu())
                        if control != "rna_only":
                            teacher_embed = teacher.embed(p, mask)
                            pool.setdefault("teacher", []).append(teacher_embed.cpu())
                            ss = F.normalize(embed, dim=1) @ F.normalize(teacher_embed, dim=1).T
                            n = len(ss)
                            right = torch.arange(n, device=device)
                            matched = ss.diagonal().mean()
                            alignment_rows.append({"phase": name, "epoch": epoch, "study": study,
                                "matched_cosine": float(matched), "unmatched_cosine": float((ss.sum() - n * matched) / max(n*(n-1), 1)),
                                "top1_retrieval": float((ss.argmax(1) == right).float().mean()),
                                "random_top1": 1 / n})
                            contrast = {"residual": masked_huber(res, data["residual"].to(device)),
                                        "program": masked_huber(con, data["contrasts"].to(device)),
                                        "alignment": paired_contrastive(embed, teacher_embed, cfg["temperature"])}
                        else:
                            contrast = {}
                    else:
                        y = p
                        pred, _ = vae.decode(vae.project_rna(data["rna"].to(device)))
                    result = float(masked_huber(pred, y))
                    study_losses.append(result)
                    developer.append({"phase": name, "epoch": epoch, "study": study, "loss": result,
                                      **({k: float(v) for k, v in contrast.items()} if name == "student" else {})})
            objective = float(np.mean(study_losses))
            if not np.isfinite(objective):
                raise ValueError("Nonfinite macro development loss")
            synchronize(device)
            averages = torch.stack(metrics).mean(0).cpu().tolist()
            row = {"phase": name, "epoch": epoch, "validation": objective, "development_studies": len(study_losses),
                   "lr": optimizer.param_groups[0]["lr"], "updates": len(metrics), "seconds": perf_counter() - started,
                   **dict(zip(components, averages, strict=True))}
            curves.append(row)
            if epoch == 1 or epoch % 5 == 0:
                print(row, flush=True)
            if objective < best - cfg.get("min_delta", 0.):
                best, epoch_best, state = objective, epoch, snapshot(net)
                if name == "student" and tuning:
                    tuned = {"final": snapshot(final), "norm": snapshot(norm)}
                retrieval.extend(alignment_rows)
                representations.extend({"phase": name, "epoch": epoch, "embedding": key, **embedding_stats(value)}
                                       for key, value in pool.items())
            if scheduler:
                scheduler.step(objective)
            if epoch >= cfg["min_epochs"] and epoch - epoch_best >= cfg["patience"]:
                break
        net.load_state_dict(state)
        net.eval()
        for row in curves:
            if row["phase"] == name:
                row["is_best"] = row["epoch"] == epoch_best
        if name == "student" and tuning:
            final.load_state_dict(tuned["final"])
            norm.load_state_dict(tuned["norm"])
    extra = {"tuned_encoder": {"final": snapshot(final), "norm": snapshot(norm)} if tuning else None,
             "development": developer, "embeddings": representations, "retrieval": retrieval}
    return teacher, student, vae, studies, curves, extra
