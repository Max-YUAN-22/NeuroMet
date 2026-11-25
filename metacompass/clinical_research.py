"""Fit and evaluate patient-disjoint clinical LOCO models."""

import json
from importlib.resources import files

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
from metacompass.clinical_comparators import TIDE_REF, TideReference, select_linear
from metacompass.foundation import git_revision, inputs, load_foundation
from metacompass.clinical_optimization import feature_variants, inner_split, logit_distribution, merge_feature_channels, optimize_head
from metacompass.training_runtime import atomic_save
from metacompass.protein import seed_everything, statistics, write_json
from models.clinical_research import ClinicalResidual
from models.compass_adapter import CompassAdapter, resolve_device
from models.proteomic_transfer import ProteinStudent


class MetabolicFeatures:
    def __init__(self, registry, digest, input_path, protein_path, device):
        self.hash = file_digest(input_path)
        self.checkpoint = torch.load(input_path, weights_only=True, map_location="cpu")
        self.tower = load_foundation(self.checkpoint, registry, digest, device).eval().requires_grad_(False)
        self.student = None
        self.protein_tower = self.tower
        self.protein_study = None
        self.protein_panel = None
        self.protein_hash = None
        self.transfer = None
        self.device = device
        if protein_path:
            self.protein_hash = file_digest(protein_path)
            protein = torch.load(protein_path, weights_only=True, map_location="cpu")
            if (protein["schema"] != "proteomic-transfer-v1" or protein["foundation_sha256"] != self.hash
                    or protein["registry_sha256"] != digest):
                raise ValueError("Protein adapter, metabolic foundation and registry must agree")
            self.transfer = {k: protein[k] for k in ("config", "training_studies", "sources")}
            config = protein["config"]
            self.student = ProteinStudent(self.width, self.tower.gene_path, len(protein["training_studies"]),
                                          config["width"], len(config["contrasts"]),
                                          use_adapter=config.get("encoder_mode") != "head_only").to(device)
            self.student.load_state_dict(protein["student"])
            self.student.eval().requires_grad_(False)
            self.protein_study = protein["training_studies"][config["anchor"]]
            self.protein_panel = protein.get("eligible_protein_mask")
            if protein.get("tuned_encoder"):
                self.protein_tower = load_foundation(self.checkpoint, registry, digest, device).eval().requires_grad_(False)
                self.protein_tower.context.layers[-1].load_state_dict(protein["tuned_encoder"]["final"])
                self.protein_tower.context.norm.load_state_dict(protein["tuned_encoder"]["norm"])

    @property
    def width(self):
        return self.checkpoint["model_config"]["width"]

    @torch.no_grad()
    def encode_with_protein(self, rna, batch_size, fusion=False):
        values, mask = inputs(rna, self.checkpoint["rna_location"], self.checkpoint["rna_scale"])
        original, supervised, extras = [], [], []
        if fusion and self.protein_panel is None:
            raise ValueError("Fusion requires a Stage B checkpoint with a train-derived protein panel")
        for x, m in zip(values.split(batch_size), mask.split(batch_size), strict=True):
            x, m = x.to(self.device), m.to(self.device)
            original_terms = self.tower.encode(x, m)
            original.append(original_terms.cpu())
            if self.student is not None:
                terms = original_terms if self.protein_tower is self.tower else self.protein_tower.encode(x, m)
                supervised.append(self.student.adapt(terms).cpu())
                if fusion:
                    pred, residual, program, _ = self.student(terms, self.protein_study)
                    membership = self.protein_tower.path_gene * self.protein_panel.to(self.device)
                    membership = membership / membership.sum(1, keepdim=True).clamp_min(1e-8)
                    pathway = torch.stack((pred @ membership.T, residual @ membership.T), dim=-1)
                    extras.append(torch.cat((pathway, program[:, None].expand(-1, len(membership), -1)), dim=-1).cpu())
        return torch.cat(original), torch.cat(supervised) if supervised else None, torch.cat(extras) if extras else None

    def encode(self, rna, batch_size):
        a, b, _ = self.encode_with_protein(rna, batch_size)
        return a, b


def overlap_prior(immune_names, pathways):
    resource = files("compass.tokenizer").joinpath("conception_processed.tsv")
    with resource.open("rb") as source:
        groups = pd.read_csv(source, sep="\t")
    genes = {key: {gene for row in values["Genes"].dropna() for gene in row.split(":")}
             for key, values in groups.groupby("BroadCelltypePathway")}
    table = [[len(genes.get(concept, set()) & set(path["genes"])) for path in pathways] for concept in immune_names]
    return 0.35 * torch.log1p(torch.as_tensor(table, dtype=torch.float32))


def paired_intervals(y, first, reference, seed, reps):
    rng = np.random.default_rng(seed)
    classes = [np.flatnonzero(y == label) for label in (0, 1)]
    results = []
    for _ in range(reps):
        ix = np.concatenate([rng.choice(group, len(group), replace=True) for group in classes])
        a, b = binary_metrics(y[ix], first[ix]), binary_metrics(y[ix], reference[ix])
        results.append([a[key] - b[key] for key in ("auroc", "auprc_average_precision")])
    intervals = np.quantile(results, [.025, .975], axis=0)
    return {key: intervals[:, i].tolist() for i, key in enumerate(("auroc_delta_95ci", "auprc_delta_95ci"))}


def validate_cohorts(cohorts):
    patients = [patient for c in cohorts.values() for patient in c.patients]
    if len(patients) != len(set(patients)):
        raise ValueError("Duplicate qualified patient across cohorts")
    fingerprints = [np.nan_to_num(row, nan=-1).tobytes()
                    for cohort in cohorts.values() for row in cohort.metabolic_rna]
    if len(set(fingerprints)) != len(fingerprints):
        raise ValueError("Exact duplicate metabolic profiles across baseline samples")


def fit_residual(base, immune, metabolic, labels, train, cohort_names, cfg, device, prior, interaction):
    seed_everything(cfg["seed"], cfg["threads"])
    head = ClinicalResidual(metabolic.shape[-1], cfg["width"], cfg["heads"], interaction, prior).to(device)
    base, immune, metabolic, labels = (v.to(device) for v in (base, immune, metabolic, labels))
    groups = [torch.as_tensor(np.flatnonzero(train & (cohort_names == name)), device=device)
              for name in sorted(set(cohort_names[train]))]
    optimizer = torch.optim.AdamW(head.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    curve = []
    for _ in range(cfg["epochs"]):
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for ix in groups:
            total, met, inter = head(base[ix], immune[ix], metabolic[ix])
            losses.append(F.binary_cross_entropy_with_logits(total, labels[ix])
                          + cfg["residual_l2"] * (met.square() + inter.square()).mean())
        loss = torch.stack(losses).mean()
        loss.backward()
        optimizer.step()
        curve.append(float(loss.detach()))
    with torch.no_grad():
        outputs = head(base, immune, metabolic)
    state = {key: value.detach().cpu() for key, value in head.state_dict().items()}
    return tuple(value.cpu() for value in outputs), state, curve


def external_scores(path, cohorts):
    if path is None:
        return {}
    frame = pd.read_csv(path, sep="\t", dtype={"sample": str})
    required = {"model", "version", "cohort", "sample", "score", "exposure", "provenance"}
    if not required <= set(frame) or frame[list(required)].isna().any().any():
        raise ValueError("External baseline missing required score/provenance fields")
    result = {}
    for (method, cohort), group in frame.groupby(["model", "cohort"]):
        if (method not in {"IRnet", "TIDE"} or cohort not in cohorts or not group["sample"].is_unique
                or group["version"].nunique() != 1 or group["provenance"].nunique() != 1
                or set(group["exposure"]) != {"held_out"}):
            raise ValueError("External baseline failed declared held-out provenance requirements")
        index = cohorts[cohort].compass_rna.index
        if set(group["sample"]) != set(index):
            raise ValueError("External baseline samples must exactly match the evaluated clinical cohort")
        scores = group.set_index("sample").loc[index, "score"].to_numpy(float)
        if not np.isfinite(scores).all():
            raise ValueError("External baseline scores must be finite")
        result[method, cohort] = scores, {k: str(group[k].iat[0]) for k in ("version", "provenance")}
    return result


def frozen_compass_features(adapter, cohort, batch_size, cache):
    if cache is None:
        return adapter.features(cohort.compass_rna, batch_size=batch_size)
    import hashlib

    # Include exact aligned sample/feature values and native provider arguments in the cache key.
    expression = cohort.compass_rna
    digest = hashlib.sha256(np.ascontiguousarray(expression.to_numpy(dtype=np.float64)).tobytes())
    digest.update(json.dumps([expression.index.tolist(), expression.columns.tolist(), batch_size,
                              adapter.sha256, adapter.device, adapter.config["version"]]).encode())
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"compass-{cohort.name}-{digest.hexdigest()}.local.pt"
    if path.is_file():
        data = torch.load(path, weights_only=True, map_location="cpu")
        return (pd.DataFrame(data["scores"].numpy(), index=expression.index, columns=data["score_names"]),
                pd.DataFrame(data["vectors"].numpy(), index=data["vector_indices"], columns=data["vector_names"]))
    scores, vectors = adapter.features(expression, batch_size=batch_size)
    atomic_save({"scores": torch.tensor(scores.to_numpy()), "score_names": scores.columns.tolist(),
                 "vectors": torch.tensor(vectors.to_numpy()), "vector_names": vectors.columns.tolist(),
                 "vector_indices": vectors.index.tolist()}, path)
    return scores, vectors


def train_clinical(args, root):
    if not args.input:
        raise ValueError("Provide --input with a metabolic foundation checkpoint")
    config = root / "configs"
    cfg = json.loads((args.config or config / "clinical_research.json").read_text())
    output = args.output or root / "artifacts/research/clinical"
    output.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)
    seed_everything(cfg["seed"], cfg["threads"])
    registry, digest = registry_at(root)
    features = MetabolicFeatures(registry, digest, args.input, args.protein_checkpoint, device)
    smaller = MetabolicFeatures(registry, digest, args.capacity_checkpoint, None, device) if args.capacity_checkpoint else None
    if smaller and (smaller.checkpoint["exposed_patient_ids"] != features.checkpoint["exposed_patient_ids"]
                    or smaller.checkpoint["sources"] != features.checkpoint["sources"]):
        raise ValueError("Capacity ablation requires identical foundation patient splits and sources")
    controls = {}
    for key, target in (("rna_only", args.rna_control_checkpoint), ("shuffled", args.shuffle_control_checkpoint)):
        if target is None:
            continue
        control = MetabolicFeatures(registry, digest, args.input, target, device)
        if not features.transfer or not control.transfer:
            raise ValueError("Matched adapter controls require a Stage B supervised reference")
        keys = ("training_studies", "sources")
        same_config = ("seed", "split_seed", "validation_fraction", "encoder_mode", "width", "contrasts")
        if (control.transfer["config"]["supervision"] != key or
                features.transfer["config"]["supervision"] != "paired" or
                any(features.transfer[k] != control.transfer[k] for k in keys) or
                any(features.transfer["config"][k] != control.transfer["config"][k] for k in same_config)):
            raise ValueError("Matched controls must share the Stage B adapter capacity and development split")
        controls[key] = control
    tide = TideReference() if cfg.get("tide_reference") else None
    pt = CompassAdapter(args.cache, config / "compass.json", "pt", device)
    cohorts = {name: load_clinical(name, args.cache, pt.genes, registry, config)
               for name in dict.fromkeys([*cfg["primary_cohorts"], *cfg["sensitivity_cohorts"]])}
    validate_cohorts(cohorts)
    added = external_scores(args.external_scores, cohorts)
    official, status, tensors = {}, {}, {}
    prior = None
    tide_values, tide_qc = {}, []
    diagnostics, debug, split_rows, utilization, linear_selection = [], [], [], [], []
    use_fusion = bool(features.student and cfg.get("protein_fusion"))
    for name, cohort in cohorts.items():
        scores, vectors = frozen_compass_features(pt, cohort, args.batch_size, args.compass_feature_cache)
        scores = scores.drop(columns="CANCER")
        shape = (len(scores), scores.shape[1], pt.config["project_channels"])
        p = overlap_prior(scores.columns, registry["pathways"])
        if prior is not None and not torch.equal(prior, p):
            raise ValueError("Inconsistent immune concept axis across cohorts")
        prior = p
        raw, protein, extra = features.encode_with_protein(cohort.metabolic_rna, args.batch_size, use_fusion)
        tensors[name] = {"scores": scores.to_numpy(), "vectors": torch.tensor(vectors.to_numpy().reshape(shape),
                         dtype=torch.float32), "raw_metabolic": raw, "proteome_metabolic": protein, "protein_metrics": extra,
                         "capacity": smaller.encode(cohort.metabolic_rna, args.batch_size)[0] if smaller else None}
        for key, control in controls.items():
            tokens = control.encode_with_protein(cohort.metabolic_rna, args.batch_size)[1]
            tensors[name][f"stage_b_{key}"] = tokens
        if tide:
            tide_values[name] = tide.prepare(cohort.expression)
        kind = name.lower() + "_loco"
        known = pt.config["checkpoints"].get(kind)
        if known and (args.cache / known["filename"]).is_file():
            comparator = CompassAdapter(args.cache, config / "compass.json", kind, device)
            official[name] = comparator.response(cohort.compass_rna, batch_size=args.batch_size).to_numpy()
            status[name] = {"status": "evaluated", "sha256": comparator.sha256, "exposure": known["exposure"]}
        else:
            status[name] = {"status": "checkpoint unavailable"}
    comparison_rows, individual_rows, curves = [], [], []
    payload = {"schema": "clinical-loco-v1", "foundation_sha256": features.hash, "protein_sha256": features.protein_hash,
               "registry_sha256": digest, "config": cfg, "prior": prior, "folds": {}}
    variants = {"rna_only": ("raw_metabolic", True, True), "rna_only_no_prior": ("raw_metabolic", True, False)}
    if features.student:
        variants.update({"full": ("proteome_metabolic", True, True),
                         "no_interaction": ("proteome_metabolic", False, False),
                         "no_prior": ("proteome_metabolic", True, False)})
    for key in controls:
        variants[f"stage_b_{key}"] = (f"stage_b_{key}", True, True)
    if smaller:
        variants["small_rna_only"] = ("capacity", True, True)
    for protocol, names in (("primary", cfg["primary_cohorts"]), ("sensitivity", cfg["sensitivity_cohorts"])):
        if not names:
            continue
        if len(set(names)) < 2 or len(names) != len(set(names)):
            raise ValueError("Clinical LOCO requires at least two unique cohorts per protocol")
        dataset = [cohorts[name] for name in names]
        labels = np.concatenate([c.labels for c in dataset])
        groups = np.repeat(names, [len(c.labels) for c in dataset])
        values = np.concatenate([c.metabolic_rna for c in dataset])
        sample = np.concatenate([c.compass_rna.index.to_numpy() for c in dataset])
        patients = np.concatenate([c.patients for c in dataset])
        original = np.concatenate([tensors[n]["scores"] for n in names])
        immune = torch.cat([tensors[n]["vectors"] for n in names])
        encoded = {key: torch.cat([tensors[n][key] for n in names]) for key, _, _ in variants.values()}
        for test_name in names:
            testing = groups == test_name
            train = ~testing
            if set(patients[testing]) & set(patients[train]) or set(labels[train]) != {0, 1}:
                raise ValueError("Clinical LOCO patient or class gate failed")
            fitted, dev = inner_split(train, labels, groups, cfg)
            split_rows.extend({"protocol": protocol, "cohort": test_name, "patient": patient,
                               "partition": "fit" if fit else "development" if val else "test"}
                              for patient, fit, val in zip(patients, fitted, dev, strict=True))
            transform = StandardScaler().fit(original[fitted])
            matched_input = transform.transform(original)
            match, matched_selection = select_linear(matched_input, labels, fitted, dev, groups,
                                                       cfg.get("matched_grid", [cfg["matched_c"]]), cfg["seed"])
            base = torch.tensor(match.decision_function(matched_input), dtype=torch.float32)
            median_rna = np.log2(1 + values)
            mean_rna, std_rna, _ = statistics(median_rna[fitted])
            elastic_input = np.where(np.isfinite(median_rna), (median_rna - mean_rna) / std_rna, 0)
            elastic, elastic_selection = select_linear(elastic_input, labels, fitted, dev, groups,
                                                         cfg.get("elastic_grid", [cfg["elastic_c"]]), cfg["seed"],
                                                         elastic=True, l1_ratio=cfg["elastic_l1_ratio"])
            linear_selection.extend({"protocol": protocol, "cohort": test_name, "model": model, **row}
                                    for model, row in (("matched_compass_pt", matched_selection),
                                                       ("elastic_net", elastic_selection)))
            predictions = {"matched_compass_pt": expit(base[testing].numpy()),
                           "elastic_net": elastic.predict_proba(elastic_input[testing])[:, 1]}
            if test_name in official:
                predictions["official_compass_loco"] = official[test_name]
            for method in ("IRnet", "TIDE"):
                if (method, test_name) in added:
                    predictions[method] = added[method, test_name][0]
            if tide:
                reference = [tide_values[n].loc[:, sample[fitted & (groups == n)]] for n in names if n != test_name]
                score, genes = tide.score(reference, tide_values[test_name],
                                          "Other" if test_name in {"Rose", "IMvigor210", "CheckMate009"} else "Melanoma")
                predictions["tide_fixed_reference"] = score
                tide_qc.append({"protocol": protocol, "cohort": test_name, "mapped_common_genes": genes,
                                "normalization": "log2(TPM+1), equal cohort fit-only mean",
                                "prior_ici": "default stock flag false", "source_revision": TIDE_REF})
            fold_models, decomposition = {}, {}
            label_tensor = torch.tensor(labels, dtype=torch.float32)
            fold_inputs = {name: (encoded[key], interaction, guidance)
                           for name, (key, interaction, guidance) in variants.items()}
            if cfg.get("token_controls") and features.student:
                permuted, constant = feature_variants(encoded["proteome_metabolic"], groups, fitted, dev, testing, cfg["seed"])
                fold_inputs.update(shuffled_tokens=(permuted, True, True), constant_tokens=(constant, True, True))
            if use_fusion:
                extra = torch.cat([tensors[n]["protein_metrics"] for n in names])
                for name, key in (("abundance", slice(0,1)), ("residual", slice(1,2)),
                                  ("program", slice(2,None)), ("all", slice(None))):
                    fused = merge_feature_channels(encoded["proteome_metabolic"], extra[..., key], fitted)
                    fold_inputs[f"fusion_{name}"] = (fused, True, True)
            if features.student and cfg.get("conditional_interaction"):
                fold_inputs["conditional_cross_attention"] = (encoded["proteome_metabolic"], True, True)
            for name, (tokens, interaction, guidance) in fold_inputs.items():
                conditional = name == "conditional_cross_attention"
                if cfg.get("validation_fraction"):
                    result, state, curve = optimize_head(base, immune, tokens, label_tensor, fitted, dev, groups,
                                                         cfg, device, prior if guidance else None, interaction,
                                                         conditional=conditional,
                                                         testing=testing if cfg.get("feature_diagnostics") else None)
                else:
                    result, state, loss_curve = fit_residual(base, immune, tokens, label_tensor, train, groups, cfg,
                                                            device, prior if guidance else None, interaction)
                    curve = [{"epoch": i + 1, "loss": loss} for i, loss in enumerate(loss_curve)]
                predictions[name] = expit(result[0][testing].numpy())
                decomposition[name] = [v[testing].tolist() for v in result[1:]]
                fold_models[name] = {"state": state, "width": tokens.shape[-1],
                                     "interaction": interaction, "guided": guidance}
                if conditional:
                    fold_models[name]["conditional"] = True
                curves.extend({"protocol": protocol, "cohort": test_name, "model": name, **row} for row in curve)
                for portion, ix in (("fit", fitted), ("development", dev), ("test", testing)):
                    if not ix.any():
                        continue
                    for channel, vector in zip(("metabolic", "interaction"), result[1:], strict=True):
                        diagnostics.append({"protocol": protocol, "cohort": test_name, "model": name, "partition": portion,
                                            "channel": channel, **logit_distribution(vector[ix])})
            if cfg.get("overfit_debug") and protocol == "primary" and test_name == names[0] and features.student:
                selected = np.concatenate([np.flatnonzero(fitted & (labels == label))[:4] for label in (0, 1)])
                inspect = np.isin(np.arange(len(labels)), selected)
                fit_cfg = dict(cfg, epochs=100, lr=.01, residual_l2=0.)
                out, _, trace = optimize_head(base, immune, encoded["proteome_metabolic"], label_tensor, inspect,
                                               np.zeros_like(inspect), groups, fit_cfg, device, prior, True)
                debug.append({"cases": len(selected), "first_bce": trace[0]["loss"], "last_bce": trace[-1]["loss"],
                              "accuracy": float(((out[0][inspect].numpy() >= 0) == labels[inspect]).mean())})
            if cfg.get("feature_diagnostics"):
                reference = predictions["matched_compass_pt"]
                ordinal = pd.Series(reference).rank().to_numpy()
                for name in fold_inputs:
                    scores = predictions[name]
                    row = {"protocol": protocol, "cohort": test_name, "model": name,
                           "rank_rho_vs_immune": float(spearmanr(reference, scores).statistic),
                           "rank_shift_abs_median": float(np.median(np.abs(pd.Series(scores).rank().to_numpy() - ordinal)))}
                    if name == "full":
                        for key in ("rna_only", "stage_b_rna_only", "stage_b_shuffled"):
                            if key in predictions:
                                row.update({f"vs_{key}_{k}": v for k, v in paired_intervals(
                                    labels[testing], scores, predictions[key], cfg["seed"],
                                    cfg["bootstrap_replicates"]).items()})
                    utilization.append(row)
            for name, scores in predictions.items():
                metrics = binary_metrics(labels[testing], scores)
                reference = predictions["matched_compass_pt"]
                intervals = paired_intervals(labels[testing], scores, reference, cfg["seed"], cfg["bootstrap_replicates"])
                comparison_rows.append({"protocol": protocol, "cohort": test_name, "model": name, "n_training": int(fitted.sum()),
                                        "n_development": int(dev.sum()),
                                        **metrics, **intervals})
                met, it = decomposition.get(name, ([None] * len(scores), [None] * len(scores)))
                individual_rows.extend({"protocol": protocol, "cohort": test_name, "model": name, "sample": str(s),
                                        "label": int(y), "score": float(score), "metabolic_logit": m, "interaction_logit": i}
                                       for s, y, score, m, i in zip(sample[testing], labels[testing], scores, met, it, strict=True))
            payload["folds"][f"{protocol}/{test_name}"] = {
                "models": fold_models, "raw_test": torch.tensor(values[testing]), "raw_train": torch.tensor(values[fitted]),
                "immune_test": immune[testing], "base_test": base[testing], "samples": sample[testing].tolist(),
                "train_patients": patients[fitted].tolist(), "selection_patients": patients[dev].tolist(),
                "test_patients": patients[testing].tolist()}
            print(f"{protocol}/{test_name} done ({int(testing.sum())} held-out cases)", flush=True)
    pd.DataFrame(comparison_rows).to_csv(output / "benchmark.csv", index=False)
    pd.DataFrame(individual_rows).to_csv(output / "predictions.local.tsv", sep="\t", index=False)
    pd.DataFrame(curves).to_csv(output / "learning_curve.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(output / "logit_diagnostics.csv", index=False)
    if cfg.get("feature_diagnostics"):
        pd.DataFrame(utilization).to_csv(output / "feature_utilization.csv", index=False)
        pd.DataFrame(linear_selection).to_csv(output / "linear_selection.csv", index=False)
    if tide_qc:
        write_json(output / "tide_reference.json", tide_qc)
    if debug:
        write_json(output / "overfit_debug.json", debug)
    split_path = output / "split.local.tsv"
    pd.DataFrame(split_rows).to_csv(split_path, sep="\t", index=False)
    path = output / "clinical_folds.local.pt"
    atomic_save(payload, path)
    write_json(output / "run.json", {"config": cfg, "device": device, "git_revision": git_revision(root),
        "checkpoint_sha256": file_digest(path), "stage_a_sha256": features.hash,
        "config_sha256": file_digest(args.config or config / "clinical_research.json"), "split_sha256": file_digest(split_path),
        "compass_device": pt.device, "stage_b_sha256": features.protein_hash,
        "matched_stage_b_controls": {k: control.protein_hash for k, control in controls.items()},
        "capacity_checkpoint_sha256": smaller.hash if smaller else None, "registry_sha256": digest,
        "compass_pt_sha256": pt.sha256, "cohorts": {name: c.source_qc for name, c in cohorts.items()},
        "official_loco": status, "external_scores": {f"{m}/{c}": item[1] for (m, c), item in added.items()},
        "unavailable_external_comparators": [f"{m}/{c}" for m in ("IRnet", "TIDE") for c in cohorts if (m, c) not in added and not (m == "TIDE" and tide)],
        "prior_nonzero_pairs": int(torch.count_nonzero(prior)), "patient_linkage": "cohort IDs and exact RNA duplicate check",
        "torch": str(torch.__version__)})
