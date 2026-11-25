"""Cancer-held-out, study-relative proteome ranking on paired CPTAC cases."""

import hashlib
import json

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata

from data_pipeline.download import file_digest
from data_pipeline.research import patient_id, read_pairs, registry_at, study_eligible
from metacompass.foundation import git_revision, inputs, load_foundation
from metacompass.protein import seed_everything, statistics, write_json
from metacompass.proteomic_transfer import fit_cis_ridge, normalize_protein, predict_cis, prepare_sets
from metacompass.training_runtime import atomic_save, memory_sample, synchronize
from metacompass.transfer_optimization import fit_optimized
from models.compass_adapter import resolve_device


METHODS = {
    "paired_head_only": ("head_only", "paired"),
    "paired_adapter": ("adapter", "paired"),
    "partial_unfreeze": ("partial_unfreeze", "paired"),
    "shuffled_pairs": ("adapter", "shuffled"),
}


def rna_fingerprint(row):
    return hashlib.sha256(np.nan_to_num(row, nan=-1).tobytes()).digest()


def cancer_partitions(studies, rna, holdouts, reserved, cfg):
    """Assign patients once by case alias, PDC UUID and exact registry RNA fingerprint."""
    if set(holdouts) & set(reserved) or len(set(holdouts)) != len(holdouts):
        raise ValueError("Ambiguous cancer fold")
    if any(name not in studies or not studies[name].patients for name in holdouts):
        raise ValueError("Missing qualified external study")
    assigned = set()
    test, dev, excluded = {}, {}, {}
    order = [*sorted(holdouts), *sorted(set(rna) - set(holdouts) - set(reserved))]
    for name in order:
        indices = []
        for i, sample in enumerate(studies[name].patients):
            fingerprint = rna_fingerprint(rna[name][i])
            identity = {("case", patient_id(sample)), ("uuid", studies[name].identities[sample][0]),
                        ("rna", fingerprint)}
            if not identity & assigned:
                indices.append(i)
            assigned.update(identity)
        excluded[name] = len(studies[name].patients) - len(indices)
        if len(indices) < 10:
            raise ValueError(f"Too few independent patients in {name}")
        if name in holdouts:
            test[name] = np.array(indices)
        else:
            order_dev = np.random.default_rng(cfg["split_seed"]).permutation(indices)
            cut = int(np.ceil(len(indices) * cfg["validation_fraction"]))
            dev[name] = {"validation": order_dev[:cut], "train": order_dev[cut:]}
    return dev, test, excluded


def anchored_ridge(rna, pairs, dev, cfg):
    """Equal-weight cis prediction from development studies eligible for each gene."""
    fit, anchors = [], []
    for name, split in dev.items():
        ix = split["train"]
        x, y = np.log2(1 + pairs[name][0][ix]), pairs[name][1][ix]
        yc = normalize_protein(y, y, cfg["min_protein_samples"])
        eligible = (np.isfinite(x) & np.isfinite(yc)).sum(0) >= cfg["min_protein_samples"]
        location, scale, _ = statistics(x)
        model = fit_cis_ridge((x - location) / scale, yc, cfg["ridge_penalty"])
        prediction = predict_cis((np.log2(1 + rna) - location) / scale, model)
        fit.append(np.where(eligible, prediction, 0))
        anchors.append(eligible)
    counts = np.sum(anchors, axis=0)
    return np.sum(fit, axis=0) / np.maximum(counts, 1), counts


def study_gene_ranks(x):
    n = np.isfinite(x).sum(0)
    return (rankdata(x, axis=0, nan_policy="omit") - .5) / np.maximum(n, 1)


def vector_spearman(y, predictions, minimum):
    """Fixed support across methods; constant predictions receive zero rank skill."""
    measured = np.isfinite(y)
    n = measured.sum(0)
    yr = rankdata(y, axis=0, nan_policy="omit")
    yc = np.where(measured, yr - (n + 1) / 2, 0)
    yy = np.square(yc).sum(0)
    eligible = (n >= minimum) & (yy > 0)
    scores = []
    for values in predictions:
        ranked = rankdata(np.where(measured, values, np.nan), axis=0, nan_policy="omit")
        pc = np.where(measured, ranked - (n + 1) / 2, 0)
        denom = np.sqrt(yy * np.square(pc).sum(0))
        corr = np.divide((yc * pc).sum(0), denom, out=np.zeros_like(denom), where=denom > 0)
        scores.append(np.where(eligible, corr, np.nan))
    return np.stack(scores), n


def pathway_rank_inputs(y, predictions, membership, min_coverage):
    """Use measured-supported gene ranks as a scoring-only pathway endpoint."""
    measured = np.isfinite(y)
    coverage = measured @ membership.T
    size = membership.sum(1)
    valid = coverage >= np.maximum(3, np.ceil(min_coverage * size))
    ranks = [study_gene_ranks(y), *[study_gene_ranks(np.where(measured, p, np.nan)) for p in predictions]]
    return [np.where(valid, np.nan_to_num(r, nan=0) @ membership.T / np.maximum(coverage, 1), np.nan)
            for r in ranks], coverage


def validate_foundation(foundation, holdouts, reserved, studies):
    sources = foundation["sources"]
    blocked = set(holdouts) | set(reserved)
    exposed = set(foundation["exposed_patient_ids"])
    outer = {patient_id(p) for name in holdouts for p in studies[name].patients}
    if (sources["tcga"] is not None or blocked & set(sources["counts"])
            or set(foundation["withhold_cptac_studies"]) != blocked or exposed & outer):
        raise ValueError("Metabolic foundation contains prohibited or unverified outer exposure")


def run_cancer_generalization(args, root):
    cfg_path = args.config or root / "configs/generalization/protein.json"
    plan = json.loads(cfg_path.read_text())
    cancer = args.cancer
    if not args.input or not args.output or cancer not in plan["folds"]:
        raise ValueError("Specify --cancer, the fold-specific --input foundation, and a new --output directory")
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)
    registry, digest = registry_at(root)
    studies = study_eligible(root, args.cache)
    holdouts, reserved = plan["folds"][cancer], plan["reserved"]
    foundation = torch.load(args.input, weights_only=True, map_location="cpu")
    validate_foundation(foundation, holdouts, reserved, studies)
    pairs = read_pairs(args.cache, {k: v for k, v in studies.items() if k not in reserved}, registry["genes"])
    rna_keys = {rna_fingerprint(row) for name in holdouts for row in pairs[name][0]}
    exposed = set(foundation["exposed_patient_ids"])
    for name in foundation["sources"]["counts"]:
        if any(patient_id(sample) in exposed and rna_fingerprint(row) in rna_keys
               for sample, row in zip(studies[name].patients, pairs[name][0], strict=True)):
            raise ValueError("An exact held-out RNA profile was present in Stage A")
    dev, test, excluded = cancer_partitions(studies, {k: v[0] for k, v in pairs.items()}, holdouts, reserved, plan)
    base_path = root / "configs/proteomic_mac_adapter.json"
    base_cfg = {**json.loads(base_path.read_text()), **plan["optimization"],
                "external": None, "anchor": min(dev), "fit_vae": False,
                "split_seed": plan["split_seed"], "validation_fraction": plan["validation_fraction"]}
    for name, split in dev.items():
        if not np.isfinite(pairs[name][0][split["train"]]).any():
            raise ValueError("Development study has no measured RNA")
    foundation_hash = file_digest(args.input)
    write_json(output / "run.json", {
        "cancer": cancer, "protocol_sha256": file_digest(cfg_path), "base_config_sha256": file_digest(base_path),
        "foundation_sha256": foundation_hash, "registry_sha256": digest, "git_revision": git_revision(root),
        "device": device, "torch": str(torch.__version__), "reviewed_assay_qc": {
            name: {part: studies[name].report[part]["sha256"] for part in ("rna", "protein")}
            for name in sorted(pairs)},
        "development": {k: {p: len(ix) for p, ix in v.items()} for k, v in dev.items()},
        "external": {k: len(ix) for k, ix in test.items()}, "duplicates_excluded": excluded,
        "effective_configuration": base_cfg, "plan": plan,
    })
    prediction_cache = {}
    for name, ix in test.items():
        x, y = [v[ix] for v in pairs[name]]
        ridge, anchors = anchored_ridge(x, pairs, dev, base_cfg)
        panel = anchors >= plan["min_development_studies"]
        prediction_cache[name] = {"target": np.where(panel, y, np.nan), "cis_ridge": ridge, "panel": panel}
    for seed in plan["seeds"]:
        for label, (mode, supervision) in METHODS.items():
            run = output / f"{label}-{seed}"
            run.mkdir(exist_ok=True)
            weights, cached = run / "student.pt", run / "prediction.local.npz"
            cfg = {**base_cfg, "encoder_mode": mode, "supervision": supervision, "seed": seed}
            if cached.is_file() and weights.is_file():
                checkpoint = torch.load(weights, weights_only=True, map_location="cpu")
                if checkpoint["config"] != cfg or checkpoint["foundation_sha256"] != foundation_hash:
                    raise ValueError("Run output exists for a different configuration or foundation")
                with np.load(cached) as archive:
                    for name in test:
                        prediction_cache[name][f"{label}:{seed}"] = archive[name]
                continue
            seed_everything(seed, cfg["threads"])
            tower = load_foundation(foundation, registry, digest, device).eval().requires_grad_(False)
            sets = prepare_sets({k: pairs[k] for k in dev}, dev, foundation, tower, registry, cfg, device)
            print(f"{cancer} {label} seed={seed} starting", flush=True)
            _, student, _, indices, curves, diagnostics = fit_optimized(tower, sets, cfg, device)
            pd.DataFrame(curves).to_csv(run / "curve.csv", index=False)
            write_json(run / "diagnostics.json", {k: v for k, v in diagnostics.items() if k != "tuned_encoder"})
            atomic_save({"student": student.state_dict(), "tuned_encoder": diagnostics["tuned_encoder"],
                         "config": cfg, "training_studies": indices, "foundation_sha256": foundation_hash},
                        weights)
            arrays = {}
            with torch.no_grad():
                for name, ix in test.items():
                    x, mask = inputs(pairs[name][0][ix], foundation["rna_location"], foundation["rna_scale"])
                    values = []
                    for a, b in zip(x.split(cfg["batch_size"]), mask.split(cfg["batch_size"]), strict=True):
                        tokens = tower.encode(a.to(device), b.to(device))
                        # Average the training study codes; no fitted embedding for a new study.
                        residuals = [student(tokens, code)[1] for code in indices.values()]
                        values.append(torch.stack(residuals).mean(0).cpu().numpy())
                    pred = prediction_cache[name]["cis_ridge"] + np.concatenate(values)
                    if not np.isfinite(pred).all():
                        raise ValueError("Nonfinite held-out prediction")
                    prediction_cache[name][f"{label}:{seed}"] = arrays[name] = pred
            synchronize(device)
            write_json(run / "checkpoint.json", {"sha256": file_digest(weights), **memory_sample(device)})
            np.savez_compressed(cached, **arrays)

    summarize(prediction_cache, registry, plan, cancer, output)


def summarize(cache, registry, cfg, cancer, output):
    labels = ["cis_ridge", *[f"{label}:{seed}" for label in METHODS for seed in cfg["seeds"]]]
    gene_rows, pathway_rows, scores, contrasts = [], [], [], []
    membership = np.array([[gene in p["genes"] for gene in registry["genes"]]
                           for p in registry["pathways"]], dtype=np.int32)
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    cancer_estimates = {"gene": [], "pathway": []}
    for study, group in cache.items():
        y = group["target"]
        predictions = [group[k] for k in labels]
        gene_inputs = [y, *predictions]
        path_inputs, path_coverage = pathway_rank_inputs(y, predictions, membership * group["panel"],
                                                        cfg["min_pathway_coverage"])
        for kind, arrays, names, out in (
            ("gene", gene_inputs, registry["genes"], gene_rows),
            ("pathway", path_inputs, [p["id"] for p in registry["pathways"]], pathway_rows),
        ):
            per_feature, n = vector_spearman(arrays[0], arrays[1:], cfg["min_evaluation_patients"])
            if not np.isfinite(per_feature[0]).any():
                raise ValueError(f"No scoreable {kind} endpoints in {study}")
            point = np.nanmean(per_feature, axis=1)
            reps = []
            for _ in range(cfg["bootstrap_replicates"]):
                ix = rng.integers(0, len(y), len(y))
                values, _ = vector_spearman(arrays[0][ix], [p[ix] for p in arrays[1:]],
                                            cfg["min_evaluation_patients"])
                reps.append(np.nanmean(values, axis=1))
            reps = np.stack(reps)
            add_summary(cancer, study, kind, labels, point, reps, cfg, scores, contrasts,
                        len(y), int(np.isfinite(per_feature[0]).sum()))
            cancer_estimates[kind].append((point, reps))
            for j, key in enumerate(labels):
                for i, name in enumerate(names):
                    out.append({"study": study, "endpoint": name, "method_seed": key,
                                "spearman": per_feature[j, i], "observed": n[i],
                                "patient_coverage": n[i] / len(y),
                                "mean_measured_genes": path_coverage[:, i].mean() if kind == "pathway" else None})
    for kind, groups in cancer_estimates.items():
        point, reps = [np.mean(np.stack(rows), axis=0) for rows in zip(*groups, strict=True)]
        add_summary(cancer, "study_macro", kind, labels, point, reps, cfg, scores, contrasts,
                    sum(len(v["target"]) for v in cache.values()), None)
    for name, rows in (("gene_metrics", gene_rows), ("pathway_metrics", pathway_rows),
                       ("summary", scores), ("paired_deltas", contrasts)):
        pd.DataFrame(rows).to_csv(output / f"{name}.csv", index=False)


def add_summary(cancer, study, kind, labels, point, reps, cfg, scores, contrasts, patients, endpoints):
    scope = {"cancer": cancer, "study": study, "endpoint": kind,
             "patients": patients, "scoreable_endpoints": endpoints}

    def interval(a):
        return dict(zip(("ci_low", "ci_high"), np.nanquantile(a, [.025, .975]), strict=True))

    aggregates = {"cis_ridge": (point[0], reps[:, 0])}
    for method in METHODS:
        ix = [labels.index(f"{method}:{s}") for s in cfg["seeds"]]
        aggregates[method] = (point[ix].mean(), reps[:, ix].mean(axis=1))
    for key, effect, bs in [(label, value, reps[:, i]) for i, (label, value) in
                            enumerate(zip(labels, point, strict=True)) if label != "cis_ridge"] + [
                            (label, value, bs) for label, (value, bs) in aggregates.items()]:
        scores.append({**scope, "method_seed": key, "spearman": effect, **interval(bs)})
    for study_method, reference in [*((m, "cis_ridge") for m in METHODS), ("paired_adapter", "shuffled_pairs")]:
        a, a_reps = aggregates[study_method]
        b, b_reps = aggregates[reference]
        contrasts.append({**scope, "method": study_method, "reference": reference,
                          "delta": a - b, **interval(a_reps - b_reps)})
