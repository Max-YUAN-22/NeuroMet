"""Train and evaluate Stage B models on QC-approved patient partitions."""

import json
import os
import random
import subprocess
from collections import Counter
from math import ceil
from importlib.metadata import version

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import ElasticNet, Ridge

from data_pipeline.download import file_digest
from data_pipeline.stage_b import (
    CPGTA_METADATA_SHA256, load_registry, load_studies, pathway_support, split_approval,
)
from models.compass_adapter import resolve_device
from models.metabolic import MetabolicEncoder, masked_protein_loss


def pathway_mean(values, membership):
    measured = np.isfinite(values)
    count = measured.astype(int) @ membership.T.astype(int)
    total = np.where(measured, values, 0) @ membership.T.astype(float)
    return np.divide(total, count, out=np.full_like(total, np.nan), where=count > 0)


def statistics(values):
    valid = np.isfinite(values)
    count = valid.sum(axis=0)
    mean = np.where(valid, values, 0).sum(axis=0) / np.maximum(count, 1)
    std = np.sqrt(np.where(valid, (values - mean) ** 2, 0).sum(axis=0) / np.maximum(count, 1))
    return mean, np.where(std > 1e-8, std, 1), (std > 1e-8) & (count >= 2)


def fit_transforms(x, y, membership, cfg):
    x_mean, x_scale, x_variable = statistics(np.log2(1 + x))
    y_mean, y_scale, y_variable = statistics(y)
    y_genes = y_variable & (np.isfinite(y).mean(axis=0) >= cfg["min_train_gene_fraction"])
    base = {"x_mean": x_mean, "x_scale": x_scale, "x_variable": x_variable,
            "y_mean": y_mean, "y_scale": y_scale, "y_genes": y_genes}
    standardized = np.where(y_genes, (y - y_mean) / y_scale, np.nan)
    _, supported = pathway_support(standardized, membership, cfg)
    target = np.where(supported, pathway_mean(standardized, membership), np.nan)
    z_mean, z_scale, z_variable = statistics(target)
    rna_score = pathway_mean(standardize_rna(x, base)[0], membership)
    rna_mean, rna_scale, _ = statistics(rna_score)
    return {**base, "z_mean": z_mean, "z_scale": z_scale, "z_variable": z_variable,
            "rna_score_mean": rna_mean, "rna_score_scale": rna_scale}


def standardize_rna(x, fitted):
    standardized = (np.log2(1 + x) - fitted["x_mean"]) / fitted["x_scale"]
    measured = np.isfinite(standardized) & fitted["x_variable"]
    return np.where(measured, standardized, np.nan), measured


def protein_target(y, membership, cfg, fitted):
    standardized = np.where(fitted["y_genes"], (y - fitted["y_mean"]) / fitted["y_scale"], np.nan)
    _, supported = pathway_support(standardized, membership, cfg)
    target = (pathway_mean(standardized, membership) - fitted["z_mean"]) / fitted["z_scale"]
    return np.where(supported & fitted["z_variable"], target, np.nan)


def partition_cases(studies, cfg):
    protocol = cfg["protocol"]
    rng = np.random.default_rng(cfg["split_seed"])
    if protocol == "patient_held_out":
        study = cfg["study"]
        keys = [(study, p) for p in studies[study].patients]
        if len(keys) < 5 or not all(0 < cfg[f"{part}_fraction"] < 0.5 for part in ("test", "validation")):
            raise ValueError("Invalid internal pilot fractions or insufficient eligible cases")
        order = rng.permutation(len(keys))
        n_test = ceil(len(keys) * cfg["test_fraction"])
        test = [keys[i] for i in order[:n_test]]
        development = [keys[i] for i in order[n_test:]]
    else:
        if protocol not in {"study_held_out", "cancer_held_out"}:
            raise ValueError(f"Unknown Stage B protocol: {protocol}")
        test_ids = set(cfg["test_studies"] if protocol == "study_held_out" else
                       [s for s, info in studies.items() if info.report["cancer"] in cfg["test_cancers"]])
        train_ids = set(cfg["train_studies"])
        if not (test_ids | train_ids) <= studies.keys() or (test_ids & train_ids):
            raise ValueError("Development and held-out studies must be distinct known studies")
        if any(not studies[s].patients for s in test_ids | train_ids):
            raise ValueError("Requested development or external study failed case QC")
        test = [(study, patient) for study in sorted(test_ids) for patient in studies[study].patients]
        development = [(study, patient) for study in sorted(train_ids) for patient in studies[study].patients]
        order = rng.permutation(len(development))
        development = [development[i] for i in order]
    n_val = ceil(len(development) * cfg["validation_fraction"])
    return {"train": development[n_val:], "validation": development[:n_val], "test": test}


def arrays(studies, cases):
    index = {s: {p: i for i, p in enumerate(study.patients)} for s, study in studies.items()}
    return tuple(np.stack([getattr(studies[s], name)[index[s][patient]] for s, patient in cases])
                 for name in ("rna", "protein"))


def linear_baseline(train, validation, cfg, method):
    x, y = train
    vx, vy = validation
    candidates = cfg["ridge_alpha" if method == "ridge" else "elastic_alpha"]
    coefficients, intercepts, selected = [], [], []
    for j in range(y.shape[1]):
        mask = np.isfinite(y[:, j])
        val = np.isfinite(vy[:, j])
        if mask.sum() < 2 or not val.any():
            coefficients.append(np.full(x.shape[1], np.nan))
            intercepts.append(float("nan"))
            selected.append(None)
            continue
        best = None
        for alpha in candidates:
            est = (Ridge(alpha=alpha, solver="lsqr") if method == "ridge" else
                   ElasticNet(alpha=alpha, l1_ratio=cfg["elastic_l1_ratio"], max_iter=20_000, tol=1e-5))
            est.fit(x[mask], y[mask, j])
            mse = np.mean((est.predict(vx[val]) - vy[val, j]) ** 2)
            if best is None or mse < best[0]:
                best = mse, est, alpha
        coefficients.append(best[1].coef_)
        intercepts.append(float(best[1].intercept_))
        selected.append(best[2])
    return {"coef": torch.as_tensor(np.asarray(coefficients)), "intercept": torch.as_tensor(intercepts),
            "selected_alpha": selected}


def run_inference(model, features, device, batch_size):
    model.eval()
    with torch.inference_mode():
        outputs = [model(x.to(device), m.to(device)) for x, m in
                   zip(features[0].split(batch_size), features[1].split(batch_size), strict=True)]
    return tuple(torch.cat(col, dim=0).cpu().numpy() for col in zip(*outputs, strict=True))


def tensors(x, fitted):
    x, measured = standardize_rna(x, fitted)
    return torch.as_tensor(np.nan_to_num(x), dtype=torch.float32), torch.as_tensor(measured)


def seed_everything(seed, threads):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)


def fit_neural(train, validation, membership, cfg, loss, device):
    seed_everything(cfg["training_seed"], cfg["cpu_threads"])
    model = MetabolicEncoder(torch.as_tensor(membership), **cfg["model"]).to(device)
    if not np.isfinite(train[1]).any() or not np.isfinite(validation[1]).any():
        raise ValueError("No measured train or validation pathway targets")
    features, measured = (v.to(device) for v in train[0])
    target = torch.as_tensor(train[1], device=device, dtype=torch.float32)
    val_target = torch.as_tensor(validation[1], dtype=torch.float32)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"])
    best_loss, snapshot, curve = np.inf, None, []
    best_epoch = 0
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        total, count = 0.0, 0
        for batch in torch.randperm(len(features), device=device).split(cfg["batch_size"]):
            n = int(torch.isfinite(target[batch]).sum())
            if not n:
                continue
            optimizer.zero_grad(set_to_none=True)
            mean, logvar, _ = model(features[batch], measured[batch])
            train_loss = masked_protein_loss(mean, logvar, target[batch], loss)
            train_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
            total += float(train_loss.detach()) * n
            count += n
        pred = run_inference(model, validation[0], device, cfg["batch_size"])
        val_loss = float(masked_protein_loss(torch.as_tensor(pred[0]), torch.as_tensor(pred[1]), val_target, loss))
        curve.append({"loss": loss, "epoch": epoch, "train": total / count, "validation": val_loss})
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            snapshot = {k: value.detach().cpu().clone() for k, value in model.state_dict().items()}
        if epoch - best_epoch >= cfg["patience"]:
            break
    if snapshot is None:
        raise ValueError("No finite validation objective")
    return {"state": snapshot, "best_epoch": best_epoch,
            "parameters": sum(p.numel() for p in model.parameters() if p.requires_grad)}, curve


def predict_protein(checkpoint, x, device):
    """Export pathway predictions and Transformer embeddings from ordered RNA TPM only."""
    membership = checkpoint["membership"].numpy()
    fitted = {k: value.numpy() for k, value in checkpoint["transforms"].items()}
    cfg = checkpoint["config"]
    features = tensors(x, fitted)
    rna, _ = standardize_rna(x, fitted)
    predictions, exports = {}, {}
    for loss, model_data in checkpoint["neural"].items():
        model = MetabolicEncoder(checkpoint["membership"], **cfg["model"]).to(device)
        model.load_state_dict(model_data["state"], strict=True)
        mean, logvar, latent = run_inference(model, features, device, cfg["batch_size"])
        predictions[loss] = mean
        exports[f"{loss}_mean"] = mean
        exports[f"{loss}_latent"] = latent
        if loss == "nll":
            exports["nll_variance"] = np.exp(logvar)
    for method, fit in checkpoint["linear"].items():
        predictions[method] = features[0].numpy() @ fit["coef"].numpy().T + fit["intercept"].numpy()
    scores = pathway_mean(rna, membership)
    predictions["rna_unsupervised"] = ((scores - fitted["rna_score_mean"]) / fitted["rna_score_scale"])
    if any(not np.isfinite(predictions[name]).all() for name in checkpoint["neural"]):
        raise ValueError("Nonfinite neural predictions")
    return predictions, exports


def evaluate_checkpoint(checkpoint, x, y, device):
    membership = checkpoint["membership"].numpy()
    fitted = {k: value.numpy() for k, value in checkpoint["transforms"].items()}
    cfg = checkpoint["config"]
    target = protein_target(y, membership, cfg, fitted)
    predictions, exports = predict_protein(checkpoint, x, device)
    output = []
    for method, pred in predictions.items():
        for j, pathway in enumerate(checkpoint["pathways"]):
            observed = np.isfinite(target[:, j])
            match = observed & np.isfinite(pred[:, j])
            a, b = pred[match, j], target[match, j]
            rho = None
            if len(a) > 2 and np.ptp(a) > 0 and np.ptp(b) > 0:
                rho = float(spearmanr(a, b).statistic)
            row = {"method": method, "pathway": pathway, "n_total": len(pred),
                   "n_target": int(observed.sum()), "n_scored": len(a), "coverage": float(match.mean()),
                   "spearman": rho, "rmse": float(np.sqrt(np.mean((a - b) ** 2))) if len(a) else None,
                   "mae": float(np.mean(np.abs(a - b))) if len(a) else None}
            if method == "nll" and len(a):
                sd = np.sqrt(exports["nll_variance"][match, j])
                row.update(interval90_coverage=float(np.mean(np.abs(a - b) <= 1.644854 * sd)),
                           mean_predicted_sd=float(sd.mean()))
            output.append(row)
    return pd.DataFrame(output), exports


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def audit_outputs(studies, output):
    reports = {s: item.report for s, item in studies.items()}
    keys = Counter(p for item in studies.values() for p in item.patients)
    uuid_counts = [Counter(rec[j] for item in studies.values() for rec in item.identities.values()) for j in range(3)]
    for s, item in studies.items():
        reports[s]["eligible_uuid_reuse"] = {label: sum(uuid_counts[j][rec[j]] > 1 for rec in item.identities.values())
                                              for j, label in enumerate(("case", "sample", "aliquot"))}
        reports[s]["eligible_exact_overlaps_with_other_studies"] = sum(keys[p] > 1 for p in item.patients)
    write_json(output / "study_qc.json", reports)
    rows = [{"study": study, **record} for study, item in studies.items() for record in item.exclusions]
    pd.DataFrame(rows, columns=["study", "case", "reason"]).to_csv(output / "excluded_cases.local.tsv", sep="\t", index=False)
    return reports


def transfer_gates(studies, reports, cfg):
    gates = {}
    identities = {s: item.identities for s, item in studies.items()}
    for source, external in [("PDC000125", "PDC000439"), ("PDC000439", "PDC000125")]:
        if {source, external} <= studies.keys():
            forward = source == "PDC000125"
            protocol = "study_held_out"
            proposed = {**cfg, "protocol": protocol, "train_studies": [source], "test_studies": [external]}
            cases = partition_cases(studies, proposed)
            gates[f"{source}->{external}"] = split_approval(
                cases, reports, protocol, identities, allow_test_reference_pool=not forward,
            )
    return gates

def save_evaluation(checkpoint, data, cases, output, device):
    metrics, exports = evaluate_checkpoint(checkpoint, *data, device)
    metrics.to_csv(output / "pathway_metrics.csv", index=False)
    metrics.groupby("method")[["spearman", "rmse", "mae", "coverage"]].mean().to_csv(output / "summary.csv")
    np.savez_compressed(output / "predictions.local.npz", **exports,
                        pathways=checkpoint["pathways"], sample_ids=[p for _, p in cases])


def plot_curves(curve, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, curve.loss.nunique(), figsize=(8, 3.2), squeeze=False)
    for (loss, curve_rows), ax in zip(curve.groupby("loss"), axes.flat, strict=True):
        ax.plot(curve_rows.epoch, curve_rows.train, label="Training")
        ax.plot(curve_rows.epoch, curve_rows.validation, label="Validation")
        ax.set(title=loss.upper(), xlabel="Epoch", ylabel="Masked loss")
        ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output / "training_curves.png", dpi=160)
    plt.close(fig)


def read_prediction_rna(path, genes, min_coverage):
    import csv

    from data_pipeline.verify import unique

    with path.open(encoding="utf-8-sig", newline="") as stream:
        header = next(csv.reader(stream, delimiter="\t"), [])
    if not header or header[0] != "Index" or len(header) < 2 or "Index" in header[1:]:
        raise ValueError("RNA prediction expects Index followed by gene-symbol TPM columns")
    unique(header, "RNA prediction gene columns")
    frame = pd.read_csv(path, sep="\t", index_col="Index", dtype={"Index": str})
    if frame.empty or frame.index.hasnans:
        raise ValueError("RNA prediction has no samples or contains missing IDs")
    unique(frame.index, "RNA prediction sample IDs")
    frame = frame.reindex(columns=genes).astype(float)
    values = frame.to_numpy()
    if np.isinf(values).any() or (values < 0).any() or (np.isfinite(values).mean(axis=1) < min_coverage).any():
        raise ValueError("RNA prediction requires nonnegative TPM and minimum registry coverage per sample")
    return frame


def run_protein(args, root):
    config_path = args.config or root / "configs" / "stage_b.json"
    registry_file = root / "configs" / "metabolic_pathways.json"
    evidence_file = root / "configs" / "protein_studies.json"
    registry, genes, pathways, membership = load_registry(registry_file)
    output = args.output or root / "artifacts" / ("proteome_audit" if args.mode == "audit_protein" else args.mode)
    output.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)
    if args.mode in {"evaluate_protein", "predict_protein"}:
        if not args.input:
            raise ValueError("Provide --input with a Stage B checkpoint")
        checkpoint = torch.load(args.input, map_location="cpu", weights_only=True)
        if checkpoint.get("format") != 1 or checkpoint["genes"] != genes or checkpoint["pathways"] != pathways:
            raise ValueError("Unsupported or incompatible Stage B checkpoint")
        cfg = checkpoint["config"]
        if checkpoint["registry_sha256"] != file_digest(registry_file):
            raise ValueError("Checkpoint registry differs from workspace registry")
        if checkpoint.get("metadata_sha256") != CPGTA_METADATA_SHA256:
            raise ValueError("Checkpoint sample metadata differs from audited release")
        if checkpoint["evidence_sha256"] != file_digest(evidence_file):
            raise ValueError("Checkpoint study evidence differs from workspace evidence")
        seed_everything(cfg["training_seed"], cfg["cpu_threads"])
        if args.mode == "predict_protein":
            if args.rna is None:
                raise ValueError("Provide --rna with a tab-separated gene-symbol TPM matrix")
            frame = read_prediction_rna(args.rna, genes, cfg["min_case_rna_coverage"])
            _, exports = predict_protein(checkpoint, frame.to_numpy(), device)
            np.savez_compressed(output / "predictions.local.npz", **exports,
                                pathways=pathways, sample_ids=frame.index.to_numpy(dtype=str))
            return
        studies = load_studies(args.cache, registry_file, evidence_file, cfg, tuple(checkpoint["sources"]))
        actual = {s: {kind: item.report[kind]["sha256"] for kind in ("protein", "rna")}
                  for s, item in studies.items()}
        if actual != checkpoint["sources"]:
            raise ValueError("Evaluation input differs from checkpoint provenance")
        split = checkpoint["cases"]
        replay_gate = split_approval(split, {s: item.report for s, item in studies.items()}, cfg["protocol"],
                                     {s: item.identities for s, item in studies.items()},
                                     allow_test_reference_pool=cfg.get("allow_test_reference_pool", False))
        if not replay_gate["split_approved"]:
            raise ValueError("Checkpoint split failed current data QC")
        cases = split["test"]
        save_evaluation(checkpoint, arrays(studies, cases), cases, output, device)
        return

    cfg = json.loads(config_path.read_text())
    if args.mode == "audit_protein":
        studies = load_studies(args.cache, registry_file, evidence_file, cfg, args.source)
        reports = audit_outputs(studies, output)
        write_json(output / "transfer_gates.json", transfer_gates(studies, reports, cfg))
        return

    requested = [cfg["study"]] if cfg["protocol"] == "patient_held_out" else ()
    studies = load_studies(args.cache, registry_file, evidence_file, cfg, requested)
    reports = audit_outputs(studies, output)
    cases = partition_cases(studies, cfg)
    gate = split_approval(cases, reports, cfg["protocol"], {s: item.identities for s, item in studies.items()},
                          allow_test_reference_pool=cfg.get("allow_test_reference_pool", False))
    write_json(output / "split_gate.json", gate)
    if not gate["split_approved"]:
        raise ValueError(f"Split denied: {'; '.join(gate['reasons'])}")
    # Hold out test matrices from fit, model selection and all calibration.
    train_x, train_y = arrays(studies, cases["train"])
    val_x, val_y = arrays(studies, cases["validation"])
    fitted = fit_transforms(train_x, train_y, membership, cfg)
    train = tensors(train_x, fitted), protein_target(train_y, membership, cfg, fitted)
    validation = tensors(val_x, fitted), protein_target(val_y, membership, cfg, fitted)
    neural, curve = {}, []
    for loss in cfg["losses"]:
        neural[loss], history = fit_neural(train, validation, membership, cfg, loss, device)
        curve.extend(history)
    linear = {method: linear_baseline((train[0][0].numpy(), train[1]), (validation[0][0].numpy(), validation[1]),
                                     cfg, method) for method in ("ridge", "elastic_net")}
    used = {study for group in cases.values() for study, _ in group}
    sources = {s: {kind: reports[s][kind]["sha256"] for kind in ("protein", "rna")} for s in sorted(used)}
    git = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True)
    registry_sha, evidence_sha = file_digest(registry_file), file_digest(evidence_file)
    software = {pkg: version(pkg) for pkg in ("torch", "numpy", "pandas", "scipy", "scikit-learn")}
    git_revision = git.stdout.strip() if git.returncode == 0 else None
    checkpoint = {
        "format": 1, "config": cfg, "sources": sources, "cases": cases,
        "git_revision": git_revision, "software": software, "registry_sha256": registry_sha,
        "evidence_sha256": evidence_sha, "metadata_sha256": CPGTA_METADATA_SHA256, "genes": genes, "pathways": pathways,
        "membership": torch.as_tensor(membership), "neural": neural, "linear": linear,
        "transforms": {key: torch.as_tensor(val) for key, val in fitted.items()},
    }
    path = output / "stage_b.pt"
    from tempfile import NamedTemporaryFile

    with NamedTemporaryFile(dir=output, suffix=".pt", delete=False) as stream:
        temporary = output / os.path.basename(stream.name)
    try:
        torch.save(checkpoint, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    write_json(output / "run.json", {"config": cfg, "registry_version": registry["version"],
               "registry_sha256": registry_sha, "evidence_sha256": evidence_sha, "sources": sources,
               "metadata_sha256": CPGTA_METADATA_SHA256,
               "partitions": {k: len(v) for k, v in cases.items()}, "split_gate": gate, "device": device,
               "git_revision": git_revision, "software": software, "checkpoint_sha256": file_digest(path),
               "neural": {k: {a: b for a, b in v.items() if a != "state"} for k, v in neural.items()},
               "linear_selected_alpha": {method: data["selected_alpha"] for method, data in linear.items()}})
    curve = pd.DataFrame(curve)
    curve.to_csv(output / "training_curves.csv", index=False)
    plot_curves(curve, output)
    save_evaluation(checkpoint, arrays(studies, cases["test"]), cases["test"], output, device)
    print(output / "summary.csv")
