"""Evaluate model sensitivity to virtual changes in observed transcript abundance."""

import json
import warnings

import numpy as np
import pandas as pd
import torch

from data_pipeline.download import file_digest
from data_pipeline.research import registry_at
from metacompass.clinical_research import MetabolicFeatures
from metacompass.foundation import git_revision
from metacompass.protein import seed_everything, statistics, write_json
from models.clinical_research import ClinicalResidual
from models.compass_adapter import resolve_device


def fit_support(raw, low, high):
    log = np.log2(1 + np.asarray(raw))
    center, _, _ = statistics(log)
    coverage = np.isfinite(log).mean(0)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered", category=RuntimeWarning)
        lower, upper = np.nanquantile(log, [low, high], axis=0)
    return center, coverage, lower, upper


def select_controls(center, coverage, target_index, target_indices, rng, cfg):
    pool = np.flatnonzero(coverage >= cfg["min_training_coverage"])
    pool = pool[~np.isin(pool, target_indices)]
    distance = (center[pool] - center[target_index]) ** 2 + 4 * (coverage[pool] - coverage[target_index]) ** 2
    nearest = pool[np.argsort(distance, kind="stable")[:cfg["nearest_control_candidates"]]]
    if len(nearest) < cfg["controls_per_target"]:
        raise ValueError("Too few eligible matched-control genes")
    return rng.choice(nearest, cfg["controls_per_target"], replace=False)


def change_dosage(raw, index, factor, lower, upper):
    changed = raw.clone()
    changed[:, index] *= factor
    old = torch.log2(1 + raw[:, index]).numpy()
    new = torch.log2(1 + changed[:, index]).numpy()
    observed = np.isfinite(old)
    baseline_ood = observed & ((old < lower) | (old > upper))
    change_ood = observed & ((new < lower) | (new > upper))
    return changed, observed, baseline_ood, change_ood


def make_map(targets, output):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    data = targets.pivot(index=["cohort", "target"], columns="factor", values="mean_delta")
    if data.empty:
        return
    fig, ax = plt.subplots(figsize=(7, max(3, len(data) * .38)), constrained_layout=True)
    finite = np.abs(data.to_numpy())[np.isfinite(data.to_numpy())]
    bound = max(finite.max(), 1e-10) if finite.size else 1e-10
    im = ax.imshow(data.to_numpy(), vmin=-bound, vmax=bound, cmap="coolwarm", aspect="auto")
    ax.set_yticks(np.arange(len(data)), [f"{cohort} / {name}" for cohort, name in data.index])
    ax.set_xticks(np.arange(len(data.columns)), [f"{factor:g}×" for factor in data.columns])
    ax.set_xlabel("Model input transcript dosage")
    ax.set_title("In-domain change in predicted response probability")
    fig.colorbar(im, ax=ax, label="Mean probability change", format="%.1e")
    fig.savefig(output, dpi=180)
    plt.close(fig)


def analyze_perturbation(args, root):
    if args.input is None or args.metabolic_checkpoint is None:
        raise ValueError("Provide --input with the clinical fold checkpoint and --metabolic-checkpoint with Stage A")
    cfg = json.loads((args.config or root / "configs/perturbation.json").read_text())
    if (not cfg["factors"] or any(not np.isfinite(f) or f <= 0 for f in cfg["factors"])
            or len(set(cfg["factors"])) != len(cfg["factors"])
            or not 0 <= cfg["lower_quantile"] < cfg["upper_quantile"] <= 1
            or cfg["min_in_domain_patients"] < 1):
        raise ValueError("Invalid perturbation sweep or OOD support settings")
    output = args.output or root / "artifacts/research/perturbation"
    output.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)
    seed_everything(cfg["seed"], cfg["threads"])
    registry, digest = registry_at(root)
    genes = registry["genes"]
    if len(set(cfg["targets"])) != len(cfg["targets"]) or not set(cfg["targets"]) <= set(genes):
        raise ValueError("Targets must uniquely match observed registry names")
    target_indices = [genes.index(gene) for gene in cfg["targets"]]
    clinical = torch.load(args.input, weights_only=True, map_location="cpu")
    features = MetabolicFeatures(registry, digest, args.metabolic_checkpoint, args.protein_checkpoint, device)
    if (clinical["schema"] != "clinical-loco-v1" or clinical["registry_sha256"] != digest
            or clinical["foundation_sha256"] != features.hash or clinical["protein_sha256"] != features.protein_hash):
        raise ValueError("Clinical and upstream checkpoint hashes do not match")
    if cfg["model"] not in {"full", "rna_only"}:
        raise ValueError("Perturbation requires the full or RNA-only clinical head for the supplied foundation")
    use_protein = cfg["model"] == "full"
    draws = np.random.default_rng(cfg["seed"])
    rows, summary, exclusions = [], [], []
    with torch.no_grad():
        for fold_key, fold in clinical["folds"].items():
            protocol, cohort = fold_key.split("/")
            if protocol != cfg["protocol"]:
                continue
            fitted = fold["models"].get(cfg["model"])
            if fitted is None or (use_protein and features.student is None):
                raise ValueError("Configured clinical head is unavailable")
            head = ClinicalResidual(fitted["width"], clinical["config"]["width"], clinical["config"]["heads"],
                                    fitted["interaction"], clinical["prior"] if fitted["guided"] else None)
            head.load_state_dict(fitted["state"])
            head.to(device).eval()
            base = fold["base_test"].to(device)
            immune = fold["immune_test"].to(device)
            raw = fold["raw_test"]
            center, coverage, lower, upper = fit_support(fold["raw_train"], cfg["lower_quantile"], cfg["upper_quantile"])

            def predict(expression):
                terms = features.encode(expression, args.batch_size)[int(use_protein)].to(device)
                _, metabolic, interaction = head(base, immune, terms)
                metabolic, interaction = metabolic.cpu().double(), interaction.cpu().double()
                logit = base.cpu().double() + metabolic + interaction
                return torch.stack((logit.sigmoid(), logit, metabolic, interaction), dim=1).cpu().numpy()

            baseline = predict(raw)
            for target, index in zip(cfg["targets"], target_indices, strict=True):
                if coverage[index] < cfg["min_training_coverage"]:
                    exclusions.append({"cohort": cohort, "target": target, "reason": "low training coverage"})
                    continue
                controls = select_controls(center, coverage, index, target_indices, draws, cfg)
                for gene in [index, *controls]:
                    for factor in cfg["factors"]:
                        changed, measured, old_ood, new_ood = change_dosage(raw, gene, factor, lower[gene], upper[gene])
                        in_domain = measured & ~old_ood & ~new_ood
                        differences = predict(changed) - baseline if factor != 1 else np.zeros_like(baseline)
                        is_control = gene != index
                        for i, sample in enumerate(fold["samples"]):
                            delta = differences[i] if measured[i] else [None] * 4
                            rows.append({"cohort": cohort, "target": target, "perturbed_gene": genes[gene],
                                         "control": is_control, "sample": sample, "factor": factor,
                                         "measured": bool(measured[i]), "baseline_ood": bool(old_ood[i]),
                                         "perturbed_ood": bool(new_ood[i]), "delta_probability": delta[0],
                                         "delta_logit": delta[1], "delta_metabolic_logit": delta[2],
                                         "delta_interaction_logit": delta[3]})
                        results = differences[in_domain, 0]
                        rankable = len(results) >= cfg["min_in_domain_patients"]
                        summary.append({"cohort": cohort, "target": target, "perturbed_gene": genes[gene],
                                        "control": is_control, "factor": factor, "n": len(raw),
                                        "n_observed": int(measured.sum()), "n_in_domain": int(in_domain.sum()),
                                        "n_baseline_ood": int(old_ood.sum()), "n_perturbed_ood": int(new_ood.sum()),
                                        "training_coverage": coverage[gene], "mean_delta": results.mean() if rankable else np.nan,
                                        "mean_absolute_delta": np.abs(results).mean() if rankable else np.nan})
            print(f"{cohort} perturbation done", flush=True)
    if not summary:
        raise ValueError("Selected protocol contains no evaluable perturbations")
    table = pd.DataFrame(summary)
    table.to_csv(output / "dose_response.csv", index=False)
    pd.DataFrame(rows).to_csv(output / "sensitivity.local.tsv", sep="\t", index=False)
    targets = table[~table.control]
    comparison = table[table.control].groupby(["cohort", "target", "factor"]).mean_absolute_delta.agg(
        control_mean="mean", controls_in_domain="count").reset_index()
    ranks = targets.merge(comparison, on=["cohort", "target", "factor"], how="left")
    ranks["rank"] = ranks.groupby(["cohort", "factor"]).mean_absolute_delta.rank(method="min", ascending=False)
    ranks.to_csv(output / "target_ranking.csv", index=False)
    make_map(targets, output / "metabolic_vulnerability.png")
    write_json(output / "run.json", {"config": cfg, "device": device, "registry_sha256": digest,
        "git_revision": git_revision(root), "clinical_checkpoint_sha256": file_digest(args.input),
        "stage_a_sha256": features.hash, "stage_b_sha256": features.protein_hash, "exclusions": exclusions,
        "interpretation": "Fixed immune representation with virtual single-feature transcript dosage changes, hypothesis generation"})
