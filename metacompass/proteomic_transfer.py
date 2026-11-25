"""Fit study-masked proteomic supervision with a shared-reference external holdout."""

import json

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from data_pipeline.download import file_digest
from data_pipeline.research import patient_id, read_pairs, registry_at, study_eligible
from data_pipeline.stage_b import split_approval
from metacompass.foundation import git_revision, inputs, load_foundation, random_mask
from metacompass.training_runtime import atomic_save
from metacompass.transfer_optimization import build_transfer_model, fit_optimized
from metacompass.protein import pathway_mean, predict_protein, protein_target, seed_everything, statistics, write_json
from models.compass_adapter import resolve_device
from models.proteomic_transfer import (
    ContrastiveVAEBaseline, ProteinStudent, ProteinTeacher, masked_huber, paired_contrastive,
)


def normalize_protein(train, expression, min_samples):
    center, scale, variable = statistics(train)
    eligible = variable & (np.isfinite(train).sum(0) >= min_samples)
    return np.where(eligible, (expression - center) / scale, np.nan).astype(np.float32)


def fit_cis_ridge(x, y, penalty):
    mask = np.isfinite(x) & np.isfinite(y)
    n = np.maximum(mask.sum(0), 1)
    xm = np.where(mask, x, 0).sum(0) / n
    ym = np.where(mask, y, 0).sum(0) / n
    xc = np.where(mask, x - xm, 0)
    yc = np.where(mask, y - ym, 0)
    slope = (xc * yc).sum(0) / ((xc ** 2).sum(0) + penalty)
    slope = np.where(mask.sum(0) >= 3, slope, 0)
    return xm, ym, slope


def predict_cis(x, model):
    xm, ym, slope = model
    return ym + np.where(np.isfinite(x), x - xm, 0) * slope


def crossfit_residual(x, y, seed, penalty):
    folds = np.array_split(np.random.default_rng(seed).permutation(len(x)), min(5, len(x)))
    residual = np.full_like(y, np.nan)
    for ix in folds:
        train = np.setdiff1d(np.arange(len(x)), ix)
        residual[ix] = y[ix] - predict_cis(x[ix], fit_cis_ridge(x[train], y[train], penalty))
    return residual


def contrast_specs(registry, specs):
    genes = {gene: i for i, gene in enumerate(registry["genes"])}
    pathways = {path["id"]: path["genes"] for path in registry["pathways"]}
    return [tuple([genes[gene] for gene in pathways[key]] for key in pair) for pair in specs.values()]


def program_contrasts(values, specs):
    def mean(indices):
        y = values[:, indices]
        mask = np.isfinite(y)
        n = mask.sum(1)
        return np.where(n >= max(3, np.ceil(len(indices) * .5)),
                        np.where(mask, y, 0).sum(1) / np.maximum(n, 1), np.nan)

    return np.stack([mean(a) - mean(b) for a, b in specs], 1).astype(np.float32)


def split_groups(studies, cfg, exposed):
    anchor, external = cfg["anchor"], cfg["external"]
    if cfg["scope"] not in {"ucec_only", "study_relative_auxiliary"} or anchor == external:
        raise ValueError("Invalid Stage B scope or anchor/test study")
    full = [anchor, external] if cfg["scope"] == "ucec_only" else sorted(name for name, s in studies.items() if s.patients)
    splits = {"train": [], "validation": [], "test": []}
    external_cases = studies[external].patients
    test_patients = {patient_id(p) for p in external_cases}
    if set(exposed) & test_patients:
        raise ValueError("Outer CPTAC test contains patients exposed during metabolic pretraining")
    if len(test_patients) != len(external_cases):
        raise ValueError("Duplicate patients within the external study")
    assigned, uuids = set(test_patients), {r[0] for r in studies[external].identities.values()}
    splits["test"] = [external] * len(external_cases)
    partitions = {external: {"test": np.arange(len(external_cases))}}
    # Keep the original Phase 1 seeded split for the anchor irrespective of auxiliary studies.
    order = [anchor, *[s for s in full if s not in {anchor, external}]]
    for name in order:
        s = studies[name]
        eligible = []
        for i, p in enumerate(s.patients):
            case, uuid = patient_id(p), s.identities[p][0]
            if case not in assigned and uuid not in uuids:
                eligible.append(i)
                assigned.add(case)
                uuids.add(uuid)
        if len(eligible) < 10:
            continue
        rng = np.random.default_rng(cfg["split_seed"])
        idx = rng.permutation(eligible)
        n_val = int(np.ceil(len(idx) * cfg["validation_fraction"]))
        partitions[name] = {"train": idx[n_val:], "validation": idx[:n_val]}
    if anchor not in partitions:
        raise ValueError("Insufficient anchor training data")
    concrete = {key: [(external if key == "test" else anchor, studies[external if key == "test" else anchor].patients[i])
                      for i in partitions[external if key == "test" else anchor][key]]
                for key in splits}
    gate = split_approval(concrete, {name: s.report for name, s in studies.items()}, "study_held_out",
                          {name: s.identities for name, s in studies.items()})
    if not gate["split_approved"]:
        raise ValueError("External absolute-scale comparison denied: " + ", ".join(gate["reasons"]))
    return partitions, gate


def grouped_batches(partitions, batch_size, rng):
    orders = {name: rng.permutation(len(v)) for name, v in partitions.items()}
    counts = {name: int(np.ceil(len(v) / batch_size)) for name, v in orders.items()}
    names = list(orders)
    # One group from each study per cycle, oversampling small groups for balanced weights.
    for step in range(max(counts.values())):
        for name in rng.permutation(names):
            j = step % counts[name]
            ix = orders[name][j * batch_size:(j + 1) * batch_size]
            if len(ix) < 2:
                ix = orders[name][-2:]
            yield name, ix


def medians(target, prediction):
    metrics = []
    for y, p in zip(target.T, prediction.T, strict=True):
        mask = np.isfinite(y) & np.isfinite(p)
        if mask.sum() < 3:
            metrics.append((np.nan, np.nan, np.nan, int(mask.sum())))
            continue
        y, p = y[mask], p[mask]
        rho = spearmanr(y, p).statistic if np.ptp(y) and np.ptp(p) else np.nan
        metrics.append((rho, np.sqrt(np.mean((y - p) ** 2)), np.mean(np.abs(y - p)), int(mask.sum())))
    return metrics


def prepare_sets(pairs, partitions, foundation, tower, registry, cfg, device):
    source = cfg["anchor"]
    encodings, ssl = {}, {}
    partial = cfg.get("encoder_mode") == "partial_unfreeze"
    unsupervised = cfg.get("supervision") == "rna_only"
    mask_rng = torch.Generator().manual_seed(cfg["seed"])
    for study in partitions:
        values, mask = inputs(pairs[study][0], foundation["rna_location"], foundation["rna_scale"])
        encoder = tower.before_final_layer if partial else tower.encode
        with torch.no_grad():
            batches = list(zip(values.split(cfg["batch_size"]), mask.split(cfg["batch_size"]), strict=True))
            encodings[study] = torch.cat([encoder(x.to(device), m.to(device)).cpu() for x, m in batches])
            if unsupervised and study != cfg["external"]:
                heldout = [random_mask(m, .25, mask_rng) for _, m in batches]
                ssl[study] = (torch.cat([tower.encode(x.to(device), m.to(device), h.to(device)).cpu()
                                         for (x, m), h in zip(batches, heldout, strict=True)]),
                              values.masked_fill(~torch.cat(heldout), torch.nan))
    contrast = contrast_specs(registry, cfg["contrasts"])
    output = {}
    for study, splits in partitions.items():
        reference = source if study == cfg["external"] else study
        tr = partitions[reference]["train"]
        train_rna = np.log2(1 + pairs[reference][0][tr])
        raw_train = pairs[reference][1][tr]
        y_all = normalize_protein(raw_train, pairs[study][1], cfg["min_protein_samples"])
        eligible_proteins = np.isfinite(normalize_protein(raw_train, raw_train, cfg["min_protein_samples"])).any(0)
        x_all = np.log2(1 + pairs[study][0])
        x_center, x_scale, _ = statistics(train_rna)
        x_all = ((x_all - x_center) / x_scale).astype(np.float32)
        base = fit_cis_ridge((train_rna - x_center) / x_scale,
                             normalize_protein(raw_train, raw_train, cfg["min_protein_samples"]), cfg["ridge_penalty"])
        for part, ix in splits.items():
            ridge = predict_cis(x_all[ix], base)
            residual = (crossfit_residual(x_all[ix], y_all[ix], cfg["seed"], cfg["ridge_penalty"])
                        if part == "train" else y_all[ix] - ridge)
            output.setdefault(part, {})[study] = {
                "path": encodings[study][ix], "rna": torch.as_tensor(x_all[ix]),
                "protein": torch.as_tensor(y_all[ix]),
                "residual": torch.as_tensor(residual, dtype=torch.float32),
                "contrasts": torch.as_tensor(program_contrasts(y_all[ix], contrast)),
                "ridge": ridge,
                "eligible_proteins": eligible_proteins,
            }
            if study in ssl:
                output[part][study].update(ssl_path=ssl[study][0][ix], ssl_target=ssl[study][1][ix])
    return output


def fit_transfer(tower, datasets, cfg, device):
    train, validation = datasets["train"], datasets["validation"]
    example = next(iter(train.values()))
    genes, path_width = example["protein"].shape[1], example["path"].shape[-1]
    indices = {name: i for i, name in enumerate(train)}
    width = cfg["width"]
    teacher = ProteinTeacher(genes, width).to(device)
    student = ProteinStudent(path_width, tower.gene_path.cpu(), len(indices), width, len(cfg["contrasts"])).to(device)
    baseline = ContrastiveVAEBaseline(genes, width).to(device)
    rng = np.random.default_rng(cfg["seed"])
    curves = []
    for name, model, epoch_count in (("teacher", teacher, cfg["teacher_epochs"]),
                                     ("student", student, cfg["student_epochs"]),
                                     ("contrastive_vae_adapted", baseline, cfg["student_epochs"])):
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"])
        best, state = float("inf"), None
        for epoch in range(epoch_count):
            model.train()
            losses = []
            for study, ix in grouped_batches({k: v["protein"] for k, v in train.items()}, cfg["batch_size"], rng):
                data = train[study]
                p, r, c, path, x = [data[key][ix].to(device) for key in ("protein", "residual", "contrasts", "path", "rna")]
                mask = p.isfinite()
                if name == "teacher":
                    hidden = mask & (torch.rand_like(p) < .25)
                    loss = masked_huber(teacher(p, mask & ~hidden), p.masked_fill(~hidden, torch.nan))
                elif name == "student":
                    pred, res, con, embed = student(path, indices[study])
                    with torch.no_grad():
                        target = teacher.embed(p, mask)
                    loss = (masked_huber(pred, p) + .5 * masked_huber(res, r) + .25 * masked_huber(con, c)
                            + .1 * paired_contrastive(embed, target, cfg["temperature"]))
                else:
                    re = baseline.project_rna(x)
                    pe = baseline.protein.embed(p, mask)
                    pred, kl = baseline.decode(pe, sample=True)
                    rpred, _ = baseline.decode(re)
                    loss = (masked_huber(pred, p) + .01 * kl + .25 * paired_contrastive(re, pe, cfg["temperature"])
                            + .5 * masked_huber(rpred, p))
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2, error_if_nonfinite=True)
                optimizer.step()
                losses.append(float(loss.detach()))
            model.eval()
            with torch.no_grad():
                study = cfg["anchor"]
                d = {key: tensor.to(device) for key, tensor in validation[study].items() if key not in {"ridge", "eligible_proteins"}}
                p = d["protein"]
                if name == "teacher":
                    rng_val = torch.Generator().manual_seed(cfg["seed"])
                    hidden = p.isfinite() & (torch.rand(p.shape, generator=rng_val).to(device) < .25)
                    val = masked_huber(model(p, p.isfinite() & ~hidden), p.masked_fill(~hidden, torch.nan))
                elif name == "student":
                    val = masked_huber(model(d["path"], indices[study])[0], p)
                else:
                    val = masked_huber(model.decode(model.project_rna(d["rna"]))[0], p)
            curves.append({"phase": name, "epoch": epoch + 1, "train": np.mean(losses), "validation": float(val)})
            if float(val) < best:
                best = float(val)
                state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if state is None:
            raise ValueError(f"No finite validation state for {name}")
        model.load_state_dict(state)
        model.eval()
    return teacher, student, baseline, indices, curves


def phase1_comparison(path, cases, pairs, studies, partitions, registry, cfg, device):
    if path is None:
        return None, None
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    anchor, external = cfg["anchor"], cfg["external"]
    expected = {part: {(study, studies[study].patients[i]) for i in partitions[study][part]}
                for part, study in (("train", anchor), ("validation", anchor), ("test", external))}
    if expected != {part: {tuple(case) for case in split} for part, split in checkpoint["cases"].items()}:
        raise ValueError("The Phase 1 checkpoint does not match the external and anchor split")
    for study in (anchor, external):
        ids = {key: studies[study].report[key]["sha256"] for key in ("rna", "protein")}
        previous = checkpoint["sources"][study]
        if any(previous[key] != digest for key, digest in ids.items()):
            raise ValueError("The Phase 1 input sources differ from Stage B")
    lookup = {gene: j for j, gene in enumerate(registry["genes"])}
    keys = [lookup[symbol] for symbol in checkpoint["genes"]]
    x, y = (a[cases][:, keys] for a in pairs[external])
    select = partitions[anchor]["train"]
    raw_train = pairs[anchor][1][select]
    center, scale, variable = statistics(raw_train)
    fitted = {key: value.numpy() for key, value in checkpoint["transforms"].items()}
    membership = checkpoint["membership"].numpy()
    p1, _ = predict_protein(checkpoint, x, device)
    p1 = {f"phase1_38k_{name}" if name in {"nll", "huber"} else f"phase1_{name}": value
          for name, value in p1.items()}
    target = protein_target(y, membership, checkpoint["config"], fitted)
    eligible = variable[keys] & (np.isfinite(raw_train[:, keys]).sum(0) >= cfg["min_protein_samples"])
    if (fitted["y_genes"] & ~eligible).any():
        raise ValueError("Stage B gene supervision misses Phase 1 train targets")

    def anchored(prediction):
        raw_pred = prediction[:, keys] * scale[keys] + center[keys]
        standardized = np.where(fitted["y_genes"], (raw_pred - fitted["y_mean"]) / fitted["y_scale"], np.nan)
        return (pathway_mean(standardized, membership) - fitted["z_mean"]) / fitted["z_scale"]

    return (p1, target, anchored), checkpoint["pathways"]


def score_transfer(tower, student, vae, indices, datasets, registry, membership, cfg, device, output,
                   phase1, phase1_pathways):
    study = cfg["external"]
    data = datasets["test"][study]
    with torch.no_grad():
        predictions_raw = []
        for path in data["path"].split(cfg["batch_size"]):
            path = path.to(device)
            if cfg.get("encoder_mode") == "partial_unfreeze":
                path = tower.final_layer(path)
            predictions_raw.append([v.cpu() for v in student(path, indices[cfg["anchor"]])])
        pred, residual, contrasts, _ = map(torch.cat, zip(*predictions_raw, strict=True))
        adapted_vae = None if vae is None else vae.decode(vae.project_rna(data["rna"].to(device)))[0].cpu()
    if cfg.get("supervision") == "rna_only":
        residual = torch.zeros_like(residual)
        contrasts = torch.full_like(contrasts, torch.nan)
    actual = data["protein"].numpy()
    specs = contrast_specs(registry, cfg["contrasts"])
    metrics = []
    predictions = {"student": pred.numpy(), "cis_ridge": data["ridge"]}
    if adapted_vae is not None:
        predictions["contrastive_vae_adapted"] = adapted_vae.numpy()
    predictions["ridge_plus_student_residual"] = data["ridge"] + residual.cpu().numpy()
    metrics_sets = (
        ("gene_abundance", predictions, actual, registry["genes"]),
        ("rna_residual", {"student": residual.cpu().numpy(), "zero_residual": np.zeros_like(actual)},
         data["residual"].numpy(), registry["genes"]),
        ("protein_contrast", {"student_direct": contrasts.cpu().numpy(),
                              **{key: program_contrasts(np.where(np.isfinite(actual), value, np.nan), specs)
                                 for key, value in predictions.items()}},
         data["contrasts"].numpy(), list(cfg["contrasts"])),
    )
    eligible = data["eligible_proteins"]
    predicted_pathways = {key: pathway_mean(np.where(eligible, value, np.nan), membership)
                          for key, value in predictions.items()}
    predicted_pathways["rna_only_proxy"] = pathway_mean(data["rna"].numpy(), membership)
    metrics_sets += (("registry_pathway_abundance", predicted_pathways, pathway_mean(actual, membership),
                      [path["id"] for path in registry["pathways"]]),)
    if phase1 is not None:
        reference, target, anchored = phase1
        metrics_sets += (("phase1_matched_pathway_abundance", {**reference, **{
            key: anchored(value) for key, value in predictions.items()}},
            target, phase1_pathways),)
    for kind, preds, targets, labels in metrics_sets:
        for name, values in preds.items():
            for label, (rho, rmse, mae, count) in zip(labels, medians(targets, values), strict=True):
                metrics.append({"target_type": kind, "method": name, "target": label, "spearman": rho,
                                "rmse": rmse, "mae": mae, "n": count, "coverage": count / len(targets)})
    table = pd.DataFrame(metrics)
    table.to_csv(output / "target_metrics.csv", index=False)
    summary = table.groupby(["target_type", "method"])[["spearman", "rmse", "mae", "coverage"]].mean()
    summary.to_csv(output / "summary.csv")
    return summary


def train_transfer(args, root):
    if not args.input:
        raise ValueError("Provide --input with a metabolic foundation checkpoint")
    evaluation = args.mode == "evaluate_proteomic_transfer"
    if evaluation:
        if args.protein_checkpoint is None:
            raise ValueError("Evaluation requires --protein-checkpoint")
        saved = torch.load(args.protein_checkpoint, map_location="cpu", weights_only=True)
        if saved["schema"] != "proteomic-transfer-v1" or saved["foundation_sha256"] != file_digest(args.input):
            raise ValueError("The protein checkpoint does not match this foundation")
        cfg = saved["config"]
    else:
        cfg = json.loads((args.config or root / "configs" / "proteomic_transfer.json").read_text())
    output = args.output or root / "artifacts/research/proteomic"
    if cfg.get("research_training") and (cfg["supervision"] not in {"paired", "shuffled", "rna_only"}
            or cfg["encoder_mode"] not in {"head_only", "adapter", "partial_unfreeze"}
            or (cfg["supervision"] == "rna_only" and cfg["encoder_mode"] == "partial_unfreeze")):
        raise ValueError("Unsupported protein supervision or encoder configuration")
    output.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)
    seed_everything(cfg["seed"], cfg["threads"])
    registry, digest = registry_at(root)
    foundation = torch.load(args.input, map_location="cpu", weights_only=True)
    tower = load_foundation(foundation, registry, digest, device).eval().requires_grad_(False)
    studies = study_eligible(root, args.cache)
    partitions, gate = split_groups(studies, cfg, foundation["exposed_patient_ids"])
    pairs = read_pairs(args.cache, {s: studies[s] for s in partitions}, registry["genes"])
    datasets = prepare_sets(pairs, partitions, foundation, tower, registry, cfg, device)
    sources = {s: {k: studies[s].report[k]["sha256"] for k in ("rna", "protein")} for s in partitions}
    external = cfg["external"]
    phase1, pathways = phase1_comparison(args.phase1_checkpoint, partitions[external]["test"],
                                       pairs, studies, partitions, registry, cfg, device)
    extra = {}
    if evaluation:
        if saved["registry_sha256"] != digest or saved["sources"] != sources:
            raise ValueError("Evaluation source or registry fingerprints differ from training")
        indices = saved["training_studies"]
        student = build_transfer_model(tower, cfg, indices).to(device)
        student.load_state_dict(saved["student"])
        student.eval()
        vae = None
        if saved["adapted_vae"] is not None:
            vae = ContrastiveVAEBaseline(len(registry["genes"]), cfg["width"]).to(device)
            vae.load_state_dict(saved["adapted_vae"])
            vae.eval()
        if saved.get("tuned_encoder"):
            tower.context.layers[-1].load_state_dict(saved["tuned_encoder"]["final"])
            tower.context.norm.load_state_dict(saved["tuned_encoder"]["norm"])
    elif cfg.get("research_training"):
        teacher, student, vae, indices, curve, extra = fit_optimized(tower, datasets, cfg, device)
        pd.DataFrame(extra["development"]).to_csv(output / "development_metrics.csv", index=False)
        pd.DataFrame(extra["embeddings"]).to_csv(output / "embedding_diagnostics.csv", index=False)
        if extra["retrieval"]:
            pd.DataFrame(extra["retrieval"]).to_csv(output / "paired_retrieval.csv", index=False)
    else:
        teacher, student, vae, indices, curve = fit_transfer(tower, datasets, cfg, device)
    summary = score_transfer(tower, student, vae, indices, datasets, registry, tower.path_gene.cpu().numpy() > 0,
                             cfg, device, output, phase1, pathways)
    if evaluation:
        print(summary)
        return
    pd.DataFrame(curve).to_csv(output / "learning_curve.csv", index=False)
    write_json(output / "split.local.json", {s: {part: [studies[s].patients[i] for i in ix] for part, ix in sets.items()}
                                             for s, sets in partitions.items()})
    path = output / "proteomic_student.pt"
    atomic_save({"schema": "proteomic-transfer-v1", "foundation_sha256": file_digest(args.input),
                "student": student.state_dict(), "teacher": teacher.state_dict(), "adapted_vae": vae.state_dict() if vae is not None else None,
                "tuned_encoder": extra.get("tuned_encoder"),
                "eligible_protein_mask": torch.from_numpy(datasets["test"][external]["eligible_proteins"]),
                "registry_sha256": digest, "training_studies": indices, "config": cfg, "sources": sources}, path)
    write_json(output / "run.json", {"stage_a_sha256": file_digest(args.input), "checkpoint_sha256": file_digest(path),
               "registry_sha256": digest, "git_revision": git_revision(root), "device": device, "config": cfg, "gate": gate,
               "config_sha256": file_digest(args.config or root / "configs/proteomic_transfer.json"),
               "best_epochs": {row["phase"]: row["epoch"] for row in curve if row.get("is_best")},
               "split_sha256": file_digest(output / "split.local.json"),
               "counts": {s: {part: len(indices) for part, indices in sets.items()} for s, sets in partitions.items()},
               "sources": sources, "phase1_checkpoint_sha256": file_digest(args.phase1_checkpoint) if args.phase1_checkpoint else None,
               "parameters": {key: sum(p.numel() for p in net.parameters())
                              for key, net in (("student", student), ("teacher", teacher), ("adapted_vae", vae)) if net is not None}})
    print(summary)
