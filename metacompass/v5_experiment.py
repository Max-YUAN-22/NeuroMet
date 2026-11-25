"""Train and lock the multi-source MetaCOMPASS v5 research benchmark."""

import argparse
import copy
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from joblib import dump
from scipy.stats import rankdata
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from torch.nn import functional as F

from data_pipeline.download import file_digest
from data_pipeline.metabolic_v3 import json_file
from data_pipeline.v3_network import compile_graph, gpr_plan, typed_rewire
from metacompass.protein import seed_everything
from metacompass.training_runtime import atomic_save
from metacompass.v5_data import (
    CAMP_DEVELOPMENT, CAMP_EXTERNAL, V5Data, rank_expression,
)
from models.metabolic_v5 import MetabolicV5, RNAOnlyV5


GRAPH_MODES = (
    "real", "ports_shuffled", "gpr_shuffled", "no_gpr",
    "randomized", "generic",
)
MODEL_MODES = GRAPH_MODES + (
    "rna_only", "rna_v4_pretrained", "real_untrained_rna",
    "rna_untrained", "paired_shuffled",
)
RNA_ONLY_MODES = {"rna_only", "rna_v4_pretrained", "rna_untrained"}
UNTRAINED_RNA_MODES = {"real_untrained_rna", "rna_untrained"}
BIOCHEMICAL_CONTRASTS = (
    "randomized", "ports_shuffled", "gpr_shuffled", "no_gpr",
    "generic", "rna_only", "rna_v4_pretrained", "paired_shuffled",
)


def _graph_mode(mode):
    if mode in {
        "paired_shuffled", "real_untrained_rna", "rna_only",
        "rna_v4_pretrained", "rna_untrained",
    }:
        return "real"
    return mode


def _pretraining_path(mode, seed, pretraining_dir, v4_pretraining_dir):
    if mode == "rna_v4_pretrained":
        return v4_pretraining_dir / f"rna-{seed}.pt"
    return pretraining_dir / f"rank-rna-{seed}.pt"


def _digest_json(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def _leaves(node):
    if node is None:
        return set()
    if "gene" in node:
        return {node["gene"]}
    return set().union(*( _leaves(child) for child in next(iter(node.values())) ))


def _clean_graph(graph):
    graph["assay_links"] = []
    graph["metabolites"] = []
    return graph


def build_graphs(data, seed):
    real = _clean_graph(compile_graph(data.network, [], data.axis, "real", seed, cap=None))
    graphs = {"real": real}

    ports = copy.deepcopy(real)
    ports["edges"], swaps = typed_rewire(
        ports["edges"], ports["species_compartment"], ports["reaction_class"], seed
    )
    if not swaps:
        raise ValueError("The port-rewired full Human-GEM graph did not change")
    ports["swaps"] = swaps
    graphs["ports_shuffled"] = ports

    genes = [data.axis["ensembl"][gene] for gene in data.axis["genes"]]
    gene_index = {gene: i for i, gene in enumerate(genes)}
    reaction_rows = [data.network["reactions"][name] for name in real["reactions"]]
    forms = [row["gpr"] for row in reaction_rows]
    for mode, input_forms, plan_mode in (
        ("gpr_shuffled", forms, "randomized"),
        ("no_gpr", [None] * len(forms), "real"),
    ):
        graph = copy.deepcopy(real)
        levels, terminals, permutation = gpr_plan(input_forms, genes, plan_mode, seed + 1)
        graph["gpr_levels"] = levels
        graph["gpr_terminal"] = terminals
        graph["gene_links"] = [
            [gene_index[permutation.get(gene, gene)], reaction] for reaction, form in enumerate(input_forms)
            for gene in sorted(_leaves(form)) if permutation.get(gene, gene) in gene_index
        ]
        graph["changed_gpr_genes"] = sum(a != b for a, b in permutation.items())
        graphs[mode] = graph

    graphs["randomized"] = _clean_graph(
        compile_graph(data.network, [], data.axis, "randomized", seed, cap=None)
    )
    graphs["generic"] = _clean_graph(
        compile_graph(data.network, [], data.axis, "generic", seed, cap=None)
    )
    return graphs, {mode: _digest_json(graph) for mode, graph in graphs.items()}


def _features(cohort):
    ranked, observed = rank_expression(cohort.x)
    expression = np.nan_to_num(ranked, nan=0.0).astype(np.float32, copy=False)
    graph_input = np.zeros_like(expression)
    graph_input[observed] = np.log(
        np.clip(ranked[observed], 0.005, 0.995) / (1 - np.clip(ranked[observed], 0.005, 0.995))
    )
    return expression, observed, graph_input.astype(np.float32, copy=False)


def _assemble(cohorts, target_keys):
    target_index = {key: i for i, key in enumerate(target_keys)}
    expression, observed, graph_input, labels = [], [], [], []
    source, groups, names, sample_ids, slices = [], [], [], [], {}
    start = 0
    for cohort in cohorts:
        values, seen, graph_values = _features(cohort)
        target = np.full((len(values), len(target_keys)), np.nan, dtype=np.float32)
        if cohort.y is not None:
            for column, key in enumerate(cohort.target_keys):
                position = target_index.get(key)
                if position is not None:
                    target[:, position] = cohort.y[:, column]
        stop = start + len(values)
        slices[cohort.name] = np.arange(start, stop)
        expression.append(values)
        observed.append(seen)
        graph_input.append(graph_values)
        labels.append(target)
        source.extend([cohort.source] * len(values))
        group = cohort.lineage if cohort.name == "CCLE" else np.repeat(cohort.name, len(values))
        groups.extend(group.tolist())
        names.extend([cohort.name] * len(values))
        sample_ids.extend(cohort.sample_ids.tolist())
        start = stop
    if not cohorts:
        raise ValueError("No fitting cohorts were supplied")
    return {
        "expression": np.concatenate(expression),
        "observed": np.concatenate(observed),
        "graph_input": np.concatenate(graph_input),
        "y": np.concatenate(labels),
        "source": np.asarray(source, dtype=object),
        "group": np.asarray(groups, dtype=object),
        "cohort": np.asarray(names, dtype=object),
        "sample_ids": np.asarray(sample_ids, dtype=object),
        "slices": slices,
    }


def _shuffle_pairing(arrays, seed):
    shuffled = dict(arrays)
    shuffled["y"] = arrays["y"].copy()
    rng = np.random.default_rng(seed + 2137)
    for stratum in np.unique(arrays["group"]):
        rows = np.flatnonzero(arrays["group"] == stratum)
        shuffled["y"][rows] = arrays["y"][rng.permutation(rows)]
    return shuffled


def _support(y, source):
    observed = np.isfinite(y)
    studies = np.zeros(y.shape[1], dtype=np.int16)
    for name in np.unique(source):
        studies += np.any(observed[source == name], axis=0)
    return (observed.sum(0) >= 8) & (studies >= 2), studies, observed.sum(0)


def _source_weights(source, group):
    source_names = np.unique(source)
    weights = np.zeros(len(source), dtype=np.float64)
    for name in source_names:
        rows = np.flatnonzero(source == name)
        strata = np.unique(group[rows])
        for stratum in strata:
            selected = rows[group[rows] == stratum]
            weights[selected] = 1.0 / (len(source_names) * len(strata) * len(selected))
    return weights * len(weights)


def _ridge_view(fit, query, gene_count):
    coverage = np.isfinite(fit).mean(0)
    variance = np.nanvar(fit, axis=0)
    eligible = np.flatnonzero((coverage >= 0.60) & (variance > 1e-7))
    if len(eligible) < 8:
        raise ValueError("Insufficient train-supported RNA genes for Ridge")
    selected = eligible[np.argsort(-variance[eligible], kind="stable")[:gene_count]]
    center = np.nanmean(fit[:, selected], axis=0)
    scale = np.nanstd(fit[:, selected], axis=0)
    scale = np.maximum(scale, 1e-4)
    a = np.where(np.isfinite(fit[:, selected]), (fit[:, selected] - center) / scale, 0.0)
    b = np.where(np.isfinite(query[:, selected]), (query[:, selected] - center) / scale, 0.0)
    return a.astype(np.float32), b.astype(np.float32), selected.tolist()


def _ridge_predict(fit_x, fit_y, fit_source, fit_group, query_x, alpha):
    prediction = np.full((len(query_x), fit_y.shape[1]), 0.5, dtype=np.float32)
    for column in range(fit_y.shape[1]):
        seen = np.isfinite(fit_y[:, column])
        if seen.sum() < 2:
            continue
        weights = _source_weights(fit_source[seen], fit_group[seen])
        model = Ridge(alpha=alpha, solver="cholesky")
        model.fit(fit_x[seen], fit_y[seen, column], sample_weight=weights)
        prediction[:, column] = model.predict(query_x)
    return prediction


def _fit_random_forests(fit_x, fit_y, source, group, support, seed, config):
    forests = {}
    for column in np.flatnonzero(support):
        observed = np.isfinite(fit_y[:, column])
        weights = _source_weights(source[observed], group[observed])
        model = RandomForestRegressor(
            n_estimators=config["rf_estimators"],
            max_depth=config["rf_max_depth"],
            min_samples_leaf=config["rf_min_samples_leaf"],
            max_features=config["rf_max_features"],
            n_jobs=1,
            random_state=seed + int(column) * 17,
        )
        model.fit(fit_x[observed], fit_y[observed, column], sample_weight=weights)
        forests[int(column)] = model
    return forests


def _predict_random_forests(forests, query_x, targets):
    prediction = np.full((len(query_x), targets), 0.5, dtype=np.float32)
    for column, model in forests.items():
        prediction[:, column] = model.predict(query_x)
    return prediction


def _crossfit_ridge(x, y, source, group, alpha, seed):
    folds = np.full(len(y), -1, dtype=np.int8)
    rng = np.random.default_rng(seed)
    for stratum in np.unique(group):
        rows = np.flatnonzero(group == stratum)
        order = rng.permutation(rows)
        folds[order] = np.arange(len(order), dtype=np.int8) % 3
    output = np.full_like(y, 0.5, dtype=np.float32)
    for fold in range(3):
        hold = folds == fold
        fit = ~hold
        if fit.sum() and hold.any():
            output[hold] = _ridge_predict(
                x[fit], y[fit], source[fit], group[fit], x[hold], alpha
            )
    return output


def correlations(truth, prediction, minimum=8):
    observed = np.isfinite(truth) & np.isfinite(prediction)
    count = observed.sum(0)
    actual_rank = rankdata(np.where(observed, truth, np.nan), axis=0, nan_policy="omit")
    predicted_rank = rankdata(np.where(observed, prediction, np.nan), axis=0, nan_policy="omit")
    actual_rank = np.where(observed, actual_rank, 0.0)
    predicted_rank = np.where(observed, predicted_rank, 0.0)
    actual_rank -= (actual_rank.sum(0) / count.clip(1))[None, :] * observed
    predicted_rank -= (predicted_rank.sum(0) / count.clip(1))[None, :] * observed
    covariance = (actual_rank * predicted_rank).sum(0)
    denominator = np.sqrt((actual_rank ** 2).sum(0) * (predicted_rank ** 2).sum(0))
    result = np.divide(covariance, denominator, out=np.full(len(count), np.nan), where=denominator > 0)
    result[count < minimum] = np.nan
    return result


def _panel_score(truth, prediction, support, mapped=None):
    panel = support.copy() if mapped is None else support & mapped
    per_target = correlations(truth, prediction)
    valid = panel & np.isfinite(per_target)
    return {
        "median_spearman": float(np.nanmedian(per_target[valid])) if valid.any() else np.nan,
        "support_targets": int(panel.sum()),
        "scored_targets": int(valid.sum()),
        "per_target": per_target,
        "panel": panel,
    }


def _forecasts_for_study(forecasts, study):
    result = {}
    for key, prediction in forecasts.items():
        model, separator, forecast_study = key.rpartition("__")
        if separator and forecast_study == study:
            result[model] = prediction
    return result


def _target_names(target_records):
    names = {}
    for record in target_records.values():
        names.setdefault(record["identity_key"], record["canonical_name"])
    return names


def _target_species(graph, target_keys, mapping, mode, seed):
    positions = {species: i for i, species in enumerate(graph["species"])}
    pairs = []
    if mode == "generic":
        rng = np.random.default_rng(seed + 8701)
        return [(i, int(rng.integers(len(positions)))) for i in range(len(target_keys))] if positions else []
    for i, key in enumerate(target_keys):
        pairs.extend((i, positions[item]) for item in mapping.get(key, ()) if item in positions)
    return pairs


def _parameters(model):
    return {name: value.detach().cpu() for name, value in model.named_parameters()}


def _load_parameters(model, state):
    current = model.state_dict()
    current.update(state)
    model.load_state_dict(current)


def _make_model(mode, graph, target_keys, mapping, seed, config, pretraining):
    seed_everything(seed, config["threads"])
    graph_mode = _graph_mode(mode)
    if mode in RNA_ONLY_MODES:
        model = RNAOnlyV5(len(graph["axis"]["genes"]), len(target_keys),
                          config["width"], config["graph_rank"])
    else:
        links = _target_species(graph, target_keys, mapping, graph_mode, seed)
        model = MetabolicV5(
            graph, len(target_keys), links, width=config["width"],
            rank=config["graph_rank"], blocks=config["graph_blocks"],
        )
    if mode in UNTRAINED_RNA_MODES:
        model.rna.observed.weight.data.zero_()
    else:
        checkpoint = torch.load(pretraining, map_location="cpu", weights_only=True)
        model.rna.load_state_dict(checkpoint["state"])
    return model


def _loss(prediction, base, target, mask, pairwise_weight=0.1, pairwise_temperature=0.1):
    estimate = base + prediction
    valid = mask.to(estimate.dtype)
    count = valid.sum(0)
    huber = F.smooth_l1_loss(estimate, target, reduction="none", beta=0.12)
    per_target = (huber * valid).sum(0) / count.clamp_min(1)
    active = count > 0
    correlation = estimate.new_zeros(())
    good = count >= 5
    if good.any():
        p = estimate - (estimate * valid).sum(0, keepdim=True) / count.clamp_min(1)[None, :]
        y = target - (target * valid).sum(0, keepdim=True) / count.clamp_min(1)[None, :]
        p, y = p * valid, y * valid
        cov = (p * y).sum(0)
        scale = torch.sqrt((p.square().sum(0) + 1e-5) * (y.square().sum(0) + 1e-5))
        correlation = (cov[good] / scale[good]).mean()
    observed = mask.to(torch.bool)
    target_difference = target[:, None, :] - target[None, :, :]
    upper = torch.triu(
        torch.ones((len(target), len(target)), dtype=torch.bool, device=target.device),
        diagonal=1,
    )
    valid_pairs = (
        observed[:, None, :] & observed[None, :, :] & upper[:, :, None]
        & (target_difference.abs() > 0.01)
    )
    pair_counts = valid_pairs.sum((0, 1))
    pair_active = pair_counts > 0
    if pair_active.any():
        prediction_difference = estimate[:, None, :] - estimate[None, :, :]
        pair_loss = F.softplus(
            -target_difference.sign() * prediction_difference / pairwise_temperature
        )
        ranking = (
            (pair_loss * valid_pairs).sum((0, 1)) / pair_counts.clamp_min(1)
        )[pair_active].mean()
    else:
        ranking = estimate.new_zeros(())
    return (
        per_target[active].mean() - 0.025 * correlation
        + pairwise_weight * ranking + 0.002 * prediction.square().mean()
    )


def _evaluate_epoch(model, mode, fit_arrays, query_arrays, base_query, target_support, mapped):
    model.eval()
    expression = torch.from_numpy(query_arrays["expression"])
    observed = torch.from_numpy(query_arrays["observed"])
    with torch.inference_mode():
        if mode in RNA_ONLY_MODES:
            delta = model(expression, observed).numpy()
        else:
            delta = model(
                expression, observed, torch.from_numpy(query_arrays["graph_input"]),
                graph_enabled=True,
            ).numpy()
    predictions = base_query + delta
    if query_arrays["y"] is None:
        return predictions, {}
    return predictions, {
        "full": _panel_score(query_arrays["y"], predictions, target_support),
        "mapped": _panel_score(query_arrays["y"], predictions, target_support, mapped),
    }


def _fit_one(data, train_cohorts, query, mode, seed, alpha, graph, graph_hash, config,
             pretraining_dir, v4_pretraining_dir, output_dir, epochs, updates, config_sha256):
    target_keys = sorted({key for cohort in train_cohorts for key in cohort.target_keys})
    train_arrays = _assemble(train_cohorts, target_keys)
    supervision_arrays = (
        _shuffle_pairing(train_arrays, seed) if mode == "paired_shuffled" else train_arrays
    )
    query_arrays = _assemble([query], target_keys)
    support, source_counts, target_counts = _support(
        supervision_arrays["y"], supervision_arrays["source"]
    )
    mapping = data.graph_mapping()
    mapped = np.asarray([bool(mapping.get(key)) for key in target_keys])
    ridge_fit, ridge_query, selected_genes = _ridge_view(
        train_arrays["expression"], query_arrays["expression"], config["ridge_genes"]
    )
    base_query = _ridge_predict(
        ridge_fit, supervision_arrays["y"], supervision_arrays["source"],
        supervision_arrays["group"], ridge_query, alpha,
    )
    base_oof = _crossfit_ridge(
        ridge_fit, supervision_arrays["y"], supervision_arrays["source"],
        supervision_arrays["group"], alpha, seed + 19,
    )
    checkpoint_path = output_dir / "checkpoints" / f"{query.name}-{mode}-{seed}.pt"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    pretrained_path = _pretraining_path(mode, seed, pretraining_dir, v4_pretraining_dir)
    model = _make_model(mode, graph, target_keys, mapping, seed, config, pretrained_path)
    rna_parameters = [p for p in model.rna.parameters() if p.requires_grad]
    rna_ids = {id(p) for p in rna_parameters}
    other_parameters = [p for p in model.parameters() if p.requires_grad and id(p) not in rna_ids]
    optimizer = torch.optim.AdamW([
        {"params": rna_parameters, "lr": config["rna_learning_rate"]},
        {"params": other_parameters, "lr": config["learning_rate"]},
    ], weight_decay=config["weight_decay"])

    tensors = {
        key: torch.from_numpy(train_arrays[key])
        for key in ("expression", "observed", "graph_input")
    }
    targets = torch.from_numpy(np.nan_to_num(supervision_arrays["y"], nan=0.0))
    mask = torch.from_numpy(np.isfinite(supervision_arrays["y"]))
    baseline = torch.from_numpy(base_oof)
    batch_size = config["development_batch_size"]
    curve, predictions = [], {}
    started = perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        rng = np.random.default_rng(seed * 1009 + epoch)
        losses, gradient_norms = [], []
        for cohort in train_cohorts:
            rows = train_arrays["slices"][cohort.name]
            if cohort.name == "CCLE":
                strata = sorted(np.unique(train_arrays["group"][rows]))
                strata_rows = {name: rows[train_arrays["group"][rows] == name] for name in strata}
            for _ in range(updates):
                pool = rows if cohort.name != "CCLE" else strata_rows[rng.choice(strata)]
                selected = rng.choice(pool, size=min(batch_size, len(pool)), replace=len(pool) < batch_size)
                index = torch.as_tensor(selected, dtype=torch.long)
                optimizer.zero_grad(set_to_none=True)
                if mode in RNA_ONLY_MODES:
                    delta = model(tensors["expression"][index], tensors["observed"][index])
                else:
                    delta = model(
                        tensors["expression"][index], tensors["observed"][index],
                        tensors["graph_input"][index], graph_enabled=True,
                    )
                loss = _loss(
                    delta, baseline[index], targets[index], mask[index],
                    config["pairwise_weight"], config["pairwise_temperature"],
                )
                loss.backward()
                active_parameters = [p for p in model.parameters() if p.requires_grad and p.grad is not None]
                gradient_norm = torch.nn.utils.clip_grad_norm_(
                    active_parameters, 2.0, error_if_nonfinite=True
                )
                optimizer.step()
                losses.append(float(loss.detach()))
                gradient_norms.append(float(gradient_norm))
        predictions[epoch], metric = _evaluate_epoch(
            model, mode, train_arrays, query_arrays, base_query, support, mapped
        )
        row = {
            "held_study": query.name, "mode": mode, "seed": seed, "epoch": epoch,
            "training_loss": float(np.mean(losses)),
            "gradient_norm_mean": float(np.mean(gradient_norms)),
            "support_targets": int(support.sum()),
            "mapped_support_targets": int((support & mapped).sum()),
            "seconds": perf_counter() - started,
        }
        if metric:
            row["dev_full_spearman"] = metric["full"]["median_spearman"]
            row["dev_mapped_spearman"] = metric["mapped"]["median_spearman"]
            row["dev_full_scored_targets"] = metric["full"]["scored_targets"]
            row["dev_mapped_scored_targets"] = metric["mapped"]["scored_targets"]
        curve.append(row)
        print(json.dumps(row), flush=True)

    checkpoint = {
        "parameters": _parameters(model), "mode": mode, "seed": seed,
        "target_keys": target_keys, "alpha": alpha, "epochs": epochs,
        "graph_sha256": graph_hash,
        "pretraining_sha256": file_digest(pretrained_path),
        "pairing_control_seed": seed + 2137 if mode == "paired_shuffled" else None,
        "config_sha256": config_sha256,
    }
    atomic_save(checkpoint, checkpoint_path)
    return {
        "target_keys": target_keys, "support": support, "source_counts": source_counts,
        "target_counts": target_counts, "mapped": mapped, "ridge_query": base_query,
        "predictions": predictions, "curve": curve,
        "checkpoint": checkpoint_path, "checkpoint_sha256": file_digest(checkpoint_path),
        "selected_genes": selected_genes,
    }


def _dev_cohorts(data):
    return [data.camp(study, load_labels=True) for study in CAMP_DEVELOPMENT] + [data.ccle()]


def _sample_manifest(data, cohorts):
    development = {}
    for cohort in cohorts:
        development[cohort.name] = {
            "source": cohort.source,
            "sample_ids": cohort.sample_ids.astype(str).tolist(),
            "groups": cohort.lineage.astype(str).tolist(),
        }
    return {
        "development": development,
        "reserved_camp": {
            study: data.camp(study, load_labels=False).sample_ids.astype(str).tolist()
            for study in CAMP_EXTERNAL
        },
        "identity_exclusions": data.excluded,
        "overlap_audit": data.sample_audit,
    }


def _select_alpha(data, cohorts, config, output_dir, include_random_forest=True):
    rows = []
    rf_rows = []
    mapped_by_key = data.graph_mapping()
    for held in CAMP_DEVELOPMENT:
        query = next(cohort for cohort in cohorts if cohort.name == held)
        train = [cohort for cohort in cohorts if cohort.name != held]
        keys = sorted({key for cohort in train for key in cohort.target_keys})
        fit_arrays, query_arrays = _assemble(train, keys), _assemble([query], keys)
        support, _, _ = _support(fit_arrays["y"], fit_arrays["source"])
        mapped = np.asarray([bool(mapped_by_key.get(key)) for key in keys])
        a, b, selected = _ridge_view(
            fit_arrays["expression"], query_arrays["expression"], config["ridge_genes"]
        )
        if include_random_forest:
            forest_seed = config["seeds"][0] + CAMP_DEVELOPMENT.index(held) * 101
            forests = _fit_random_forests(
                a, fit_arrays["y"], fit_arrays["source"], fit_arrays["group"],
                support, forest_seed, config,
            )
            forest_prediction = _predict_random_forests(forests, b, len(keys))
            forest_full = _panel_score(query_arrays["y"], forest_prediction, support)
            forest_mapped = _panel_score(query_arrays["y"], forest_prediction, support, mapped)
            rf_rows.append({
                "study": held, "seed": forest_seed,
                "full_median_spearman": forest_full["median_spearman"],
                "full_scored_targets": forest_full["scored_targets"],
                "mapped_median_spearman": forest_mapped["median_spearman"],
                "mapped_scored_targets": forest_mapped["scored_targets"],
                "ridge_genes": len(selected),
            })
        for alpha in config["ridge_alphas"]:
            pred = _ridge_predict(a, fit_arrays["y"], fit_arrays["source"],
                                  fit_arrays["group"], b, alpha)
            full = _panel_score(query_arrays["y"], pred, support)
            local = _panel_score(query_arrays["y"], pred, support, mapped)
            rows.append({
                "study": held, "alpha": float(alpha),
                "full_median_spearman": full["median_spearman"],
                "full_scored_targets": full["scored_targets"],
                "mapped_median_spearman": local["median_spearman"],
                "mapped_scored_targets": local["scored_targets"],
                "ridge_genes": len(selected),
            })
    result = pd.DataFrame(rows)
    summary = result.groupby("alpha", as_index=False).full_median_spearman.mean()
    best = summary.sort_values(["full_median_spearman", "alpha"], ascending=[False, True]).iloc[0]
    result.to_csv(output_dir / "ridge_development.csv", index=False)
    if include_random_forest:
        pd.DataFrame(rf_rows).to_csv(output_dir / "random_forest_development.csv", index=False)
    json_file(output_dir / "ridge_selection.json", {
        "alpha": float(best.alpha), "scores": summary.to_dict(orient="records"),
        "selection": "mean leave-one-CAMP-development-study-out full-panel median Spearman",
    })
    return float(best.alpha), result


def develop(args):
    config = json.loads(args.config.read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    data = V5Data(args.data)
    cohorts = _dev_cohorts(data)
    sample_manifest = _sample_manifest(data, cohorts)
    sample_manifest_path = args.output / "sample_manifest.json"
    json_file(sample_manifest_path, sample_manifest)
    graphs, graph_hashes = build_graphs(data, config["seeds"][0])
    graph = graphs["real"]
    alpha, ridge_rows = _select_alpha(
        data, cohorts, config, args.output, include_random_forest=not args.skip_random_forest
    )
    rf_path = args.output / "random_forest_development.csv"
    rf_development = (
        pd.read_csv(rf_path).to_dict(orient="records") if rf_path.is_file() else None
    )
    modes = tuple(args.modes or MODEL_MODES)
    seeds = tuple(args.seeds or (config["seeds"][0],))
    epoch_count = args.epochs or config["development_epochs"]
    updates = args.updates_per_source or config["updates_per_source"]
    curve_rows, target_rows = [], []
    for held in CAMP_DEVELOPMENT:
        query = next(cohort for cohort in cohorts if cohort.name == held)
        train = [cohort for cohort in cohorts if cohort.name != held]
        keys = sorted({key for cohort in train for key in cohort.target_keys})
        _, query_arrays = _assemble(train, keys), _assemble([query], keys)
        for mode in modes:
            for seed in seeds:
                result = _fit_one(
                    data, train, query, mode, seed, alpha, graphs[_graph_mode(mode)],
                    graph_hashes[_graph_mode(mode)], config, args.pretraining,
                    args.v4_pretraining, args.output, epoch_count, updates,
                    file_digest(args.config),
                )
                curve_rows.extend(result["curve"])
                for record in result["curve"]:
                    epoch = record["epoch"]
                    pred = result["predictions"][epoch]
                    truth = query_arrays["y"]
                    rho = correlations(truth, pred)
                    for i, key in enumerate(result["target_keys"]):
                        target_rows.append({
                            "study": held, "mode": mode, "seed": seed, "epoch": epoch,
                            "target_key": key, "spearman": rho[i],
                            "training_supported": bool(result["support"][i]),
                            "graph_mapped": bool(result["mapped"][i]),
                            "held_measured": int(np.isfinite(truth[:, i]).sum()),
                        })
    curves = pd.DataFrame(curve_rows)
    curves.to_csv(args.output / "development_curves.csv", index=False)
    per_target = pd.DataFrame(target_rows)
    per_target.to_csv(args.output / "development_per_target.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    summary = curves.groupby(["mode", "epoch"], as_index=False).agg(
        mean_study_spearman=("dev_full_spearman", "mean"),
        mean_mapped_spearman=("dev_mapped_spearman", "mean"),
        mean_loss=("training_loss", "mean"),
    )
    summary.to_csv(args.output / "development_summary.csv", index=False)
    selections = {}
    for mode, block in summary.groupby("mode"):
        chosen = block.sort_values(["mean_study_spearman", "epoch"], ascending=[False, True]).iloc[0]
        selections[mode] = {"epoch": int(chosen.epoch),
                            "mean_study_spearman": float(chosen.mean_study_spearman),
                            "mean_mapped_spearman": float(chosen.mean_mapped_spearman)}
    pretraining_hashes = {}
    for mode in modes:
        if mode in UNTRAINED_RNA_MODES:
            continue
        for seed in seeds:
            path = _pretraining_path(
                mode, seed, args.pretraining, args.v4_pretraining
            )
            if not path.is_file():
                raise FileNotFoundError(f"Missing pretraining checkpoint for {mode}/{seed}")
            pretraining_hashes[f"{mode}/{seed}"] = file_digest(path)
    json_file(args.output / "selection.json", {
        "config_sha256": file_digest(args.config), "input_manifest": data.input_manifest(),
        "sample_overlap_audit": data.sample_audit, "graph_sha256": graph_hashes,
        "random_forest_config": {
            key: config[key] for key in (
                "rf_estimators", "rf_max_depth",
                "rf_min_samples_leaf", "rf_max_features",
            )
        },
        "random_forest_development": rf_development,
        "sample_manifest_sha256": _digest_json(sample_manifest),
        "ridge_alpha": alpha, "selection": selections,
        "pretraining_sha256": pretraining_hashes,
        "seeds": list(seeds), "modes": list(modes),
        "note": "Development cohorts are used for model and epoch selection. CAMP outcomes were partially exposed as assay masks in the initial audit.",
    })
    print(json.dumps(selections, indent=2), flush=True)


def lock(args):
    config = json.loads(args.config.read_text())
    selection = json.loads((args.development / "selection.json").read_text())
    if selection["config_sha256"] != file_digest(args.config):
        raise ValueError("Development selection was produced with a different configuration")
    args.output.mkdir(parents=True, exist_ok=True)
    data = V5Data(args.data)
    cohorts = _dev_cohorts(data)
    sample_manifest = _sample_manifest(data, cohorts)
    if selection["input_manifest"] != data.input_manifest():
        raise ValueError("Development inputs changed after candidate selection")
    if selection["sample_manifest_sha256"] != _digest_json(sample_manifest):
        raise ValueError("Sample identities or cohort assignments changed after candidate selection")
    graphs, graph_hashes = build_graphs(data, config["seeds"][0])
    if selection["graph_sha256"] != graph_hashes:
        raise ValueError("Graph inputs changed after candidate selection")
    alpha = float(selection["ridge_alpha"])
    train_keys = sorted({key for cohort in cohorts for key in cohort.target_keys})
    fit_arrays = _assemble(cohorts, train_keys)
    support, _, _ = _support(fit_arrays["y"], fit_arrays["source"])
    mapped = np.asarray([bool(data.graph_mapping().get(key)) for key in train_keys])
    external = {study: data.camp(study, load_labels=False) for study in CAMP_EXTERNAL}
    available = {name: query for name, query in external.items() if len(query.x) > 0}
    query_arrays = {name: _assemble([query], train_keys) for name, query in available.items()}
    ridge_x, query_ridge, selected_genes = _ridge_view(
        fit_arrays["expression"],
        np.concatenate([values["expression"] for values in query_arrays.values()]),
        config["ridge_genes"],
    )
    query_lengths = {name: len(value["expression"]) for name, value in query_arrays.items()}
    # Refit the fixed Ridge baseline jointly on the development sources.
    ridge_predictions = _ridge_predict(
        ridge_x, fit_arrays["y"], fit_arrays["source"], fit_arrays["group"],
        query_ridge, alpha,
    )
    starts, offset = {}, 0
    for name, length in query_lengths.items():
        starts[name] = ridge_predictions[offset:offset + length]
        offset += length
    ridge_fit, external_ridge, selected_genes = _ridge_view(
        fit_arrays["expression"],
        np.concatenate([query_arrays[name]["expression"] for name in available]),
        config["ridge_genes"],
    )
    rf_seed = config["seeds"][0] + 900001
    forests = _fit_random_forests(
        ridge_fit, fit_arrays["y"], fit_arrays["source"], fit_arrays["group"],
        support, rf_seed, config,
    )
    rf_predictions = _predict_random_forests(forests, external_ridge, len(train_keys))
    random_forest_path = args.output / "random_forest.joblib"
    dump(forests, random_forest_path, compress=3)
    rf_starts, offset = {}, 0
    for name, length in query_lengths.items():
        rf_starts[name] = rf_predictions[offset:offset + length]
        offset += length

    modes = tuple(args.modes or MODEL_MODES)
    seeds = tuple(args.seeds or config["seeds"])
    missing_modes = set(modes) - set(selection["selection"])
    missing_seeds = set(seeds) - set(selection["seeds"])
    if missing_modes or missing_seeds:
        raise ValueError(
            f"External lock requested unselected modes={sorted(missing_modes)} "
            f"or seeds={sorted(missing_seeds)}"
        )
    forecasts = {
        "rna_ridge": {name: value for name, value in starts.items()},
        "rna_random_forest": rf_starts,
    }
    checkpoint_hashes, checkpoint_paths, pretraining_hashes, pretraining_sources = {}, {}, {}, {}
    train_curves = []
    for mode in modes:
        if mode not in selection["selection"]:
            raise ValueError(f"Mode {mode} has no development-selected training budget")
        epochs = int(selection["selection"].get(mode, {}).get("epoch", config["development_epochs"]))
        for seed in seeds:
            pretraining = _pretraining_path(
                mode, seed, args.pretraining, args.v4_pretraining
            )
            entry = f"{mode}/{seed}"
            if mode not in UNTRAINED_RNA_MODES:
                if not pretraining.is_file():
                    raise FileNotFoundError(f"Missing pretraining checkpoint for {entry}")
                if selection["pretraining_sha256"].get(entry) != file_digest(pretraining):
                    raise ValueError(f"Pretraining checkpoint differs from development selection: {entry}")
            pretraining_hashes[entry] = file_digest(pretraining)
            pretraining_sources[entry] = "v4" if mode == "rna_v4_pretrained" else "v5"
            graph_mode = _graph_mode(mode)
            graph = graphs[graph_mode]
            # Fit once against a zero-label placeholder cohort, then score external RNA features.
            query = next(iter(available.values()))
            result = _fit_one(
                data, cohorts, query, mode, seed, alpha, graph,
                graph_hashes[graph_mode], config, args.pretraining, args.v4_pretraining,
                args.output, epochs, config["updates_per_source"],
                file_digest(args.config),
            )
            checkpoint_hashes[f"{mode}/{seed}"] = result["checkpoint_sha256"]
            checkpoint_paths[f"{mode}/{seed}"] = str(
                result["checkpoint"].relative_to(args.output)
            )
            train_curves.extend(result["curve"])
            model_target_keys = result["target_keys"]
            train_arrays = _assemble(cohorts, model_target_keys)
            # The fitted candidate already has its final-epoch query predictions. Re-score all
            # external cohorts with the same checkpoint and its shared Ridge residual anchor.
            checkpoint = torch.load(result["checkpoint"], map_location="cpu", weights_only=True)
            model = _make_model(mode, graph, model_target_keys, data.graph_mapping(), seed, config, pretraining)
            _load_parameters(model, checkpoint["parameters"])
            model.eval()
            for name, query_data in available.items():
                q = _assemble([query_data], model_target_keys)
                q_ridge, q_rank, _ = _ridge_view(
                    train_arrays["expression"], q["expression"], config["ridge_genes"]
                )
                # The same selected genes and scaler are refit from training data for each query.
                anchor_arrays = (
                    _shuffle_pairing(train_arrays, seed)
                    if mode == "paired_shuffled" else train_arrays
                )
                base = _ridge_predict(
                    q_ridge, anchor_arrays["y"], anchor_arrays["source"],
                    anchor_arrays["group"], q_rank, alpha,
                )
                with torch.inference_mode():
                    if mode in RNA_ONLY_MODES:
                        delta = model(torch.from_numpy(q["expression"]),
                                      torch.from_numpy(q["observed"])).numpy()
                    else:
                        delta = model(
                            torch.from_numpy(q["expression"]), torch.from_numpy(q["observed"]),
                            torch.from_numpy(q["graph_input"]), graph_enabled=True,
                        ).numpy()
                forecasts.setdefault(f"{mode}_{seed}", {})[name] = base + delta

    pd.DataFrame(train_curves).to_csv(args.output / "locked_training_curves.csv", index=False)
    prediction_path = args.output / "forecasts.local.npz"
    arrays = {}
    for model_name, studies in forecasts.items():
        for study, prediction in studies.items():
            arrays[f"{model_name}__{study}"] = prediction.astype(np.float32)
    np.savez_compressed(prediction_path, **arrays)
    input_manifest = data.input_manifest()
    json_file(args.output / "lock.json", {
        "schema": "metabolic-v5-lock-v2", "config_sha256": file_digest(args.config),
        "development_selection_sha256": file_digest(args.development / "selection.json"),
        "input_manifest": input_manifest, "sample_overlap_audit": data.sample_audit,
        "sample_manifest_sha256": _digest_json(sample_manifest),
        "graph_sha256": graph_hashes, "seeds": list(seeds), "modes": list(modes),
        "ridge_alpha": alpha, "ridge_genes": len(selected_genes),
        "random_forest_seed": rf_seed,
        "random_forest_path": random_forest_path.name,
        "random_forest_sha256": file_digest(random_forest_path),
        "random_forest_config": {
            key: config[key] for key in (
                "rf_estimators", "rf_max_depth",
                "rf_min_samples_leaf", "rf_max_features",
            )
        },
        "target_keys": train_keys, "target_support": support.astype(int).tolist(),
        "mapped_panel": mapped.astype(int).tolist(),
        "external_sample_counts": {name: len(query.x) for name, query in external.items()},
        "excluded_empty_cohorts": [name for name, query in external.items() if len(query.x) == 0],
        "forecasts_sha256": file_digest(prediction_path),
        "checkpoint_sha256": checkpoint_hashes,
        "checkpoint_paths": checkpoint_paths,
        "pretraining_sha256": pretraining_hashes,
        "pretraining_source": pretraining_sources,
    })
    print(json.dumps({
        "forecasts_sha256": file_digest(prediction_path),
        "samples": {name: len(value.x) for name, value in external.items()},
        "model_modes": list(forecasts),
    }, indent=2), flush=True)


def _bootstrap_difference(truth, left, right, support, mapped, replicates, seed):
    panel = support if mapped is None else support & mapped
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(replicates):
        rows = rng.integers(0, len(truth), len(truth))
        score_a = _panel_score(truth[rows], left[rows], panel)["median_spearman"]
        score_b = _panel_score(truth[rows], right[rows], panel)["median_spearman"]
        if np.isfinite(score_a) and np.isfinite(score_b):
            deltas.append(score_a - score_b)
    if not deltas:
        return np.nan, np.nan
    return tuple(float(value) for value in np.quantile(deltas, [0.025, 0.975]))


def score(args):
    config = json.loads(args.config.read_text())
    lock = json.loads((args.lock_dir / "lock.json").read_text())
    forecast_path = args.lock_dir / "forecasts.local.npz"
    if lock["schema"] != "metabolic-v5-lock-v2":
        raise ValueError("Unsupported lock format")
    if lock["config_sha256"] != file_digest(args.config):
        raise ValueError("The configuration changed after external forecasts were locked")
    if lock["forecasts_sha256"] != file_digest(forecast_path):
        raise ValueError("Locked external forecasts changed")
    random_forest_path = args.lock_dir / lock["random_forest_path"]
    if not random_forest_path.is_file() or file_digest(random_forest_path) != lock["random_forest_sha256"]:
        raise ValueError("Locked random forest model changed or is missing")
    for name, digest in lock["checkpoint_sha256"].items():
        path = args.lock_dir / lock["checkpoint_paths"][name]
        if not path.is_file():
            raise FileNotFoundError(f"Locked checkpoint is missing: {name}")
        if file_digest(path) != digest:
            raise ValueError(f"Locked checkpoint changed: {name}")
    for seed, digest in lock["pretraining_sha256"].items():
        mode, seed = seed.rsplit("/", 1)
        source = lock["pretraining_source"][f"{mode}/{seed}"]
        directory = args.v4_pretraining if source == "v4" else args.pretraining
        filename = f"rna-{seed}.pt" if source == "v4" else f"rank-rna-{seed}.pt"
        path = directory / filename
        if not path.is_file() or file_digest(path) != digest:
            raise ValueError(f"Pretraining checkpoint changed or is missing: {mode}/{seed}")
    data = V5Data(args.data)
    manifest = data.input_manifest()
    if lock["input_manifest"] != manifest:
        raise ValueError("The data inputs or identity audit changed after forecasts were locked")
    with np.load(forecast_path) as archive:
        forecasts = {key: archive[key] for key in archive.files}

    target_keys = lock["target_keys"]
    support = np.asarray(lock["target_support"], dtype=bool)
    mapped = np.asarray(lock["mapped_panel"], dtype=bool)
    target_names = _target_names(data.targets)
    study_rows, target_rows, interval_rows = [], [], []
    for study in CAMP_EXTERNAL:
        if study in lock["excluded_empty_cohorts"]:
            study_rows.append({
                "study": study, "model": "all", "panel": "full",
                "median_spearman": np.nan, "scored_targets": 0,
                "status": "excluded_no_eligible_samples_after_identity_audit",
            })
            continue
        cohort = data.camp(study, load_labels=True, scoring=True)
        truth = _assemble([cohort], target_keys)["y"]
        names = {key: target_names.get(key, key) for key in target_keys}
        per_model = {}
        for model_name, prediction in _forecasts_for_study(forecasts, study).items():
            panel_metrics = {
                "full": _panel_score(truth, prediction, support),
                "mapped": _panel_score(truth, prediction, support, mapped),
            }
            per_model[model_name] = prediction
            for panel_name, metric in panel_metrics.items():
                study_rows.append({
                    "study": study, "model": model_name, "panel": panel_name,
                    "median_spearman": metric["median_spearman"],
                    "support_targets": metric["support_targets"],
                    "scored_targets": metric["scored_targets"],
                    "n_samples": len(truth), "status": "scored" if metric["scored_targets"] else "no_shared_support",
                })
                for i, target in enumerate(target_keys):
                    if support[i] and (panel_name == "full" or mapped[i]):
                        target_rows.append({
                            "study": study, "model": model_name, "panel": panel_name,
                            "target_key": target, "metabolite": names[target],
                            "n_measured": int(np.isfinite(truth[:, i]).sum()),
                            "spearman": metric["per_target"][i],
                        })
        if "rna_ridge" not in per_model:
            continue
        ridge = per_model["rna_ridge"]
        for model_name, prediction in per_model.items():
            if model_name == "rna_ridge":
                continue
            for panel_name, panel_mask in (("full", None), ("mapped", mapped)):
                low, high = _bootstrap_difference(
                    truth, prediction, ridge, support, panel_mask,
                    config["bootstrap_replicates"], 9317 + CAMP_EXTERNAL.index(study),
                )
                interval_rows.append({
                    "study": study, "model": model_name, "reference": "rna_ridge",
                    "panel": panel_name, "difference_ci_low": low, "difference_ci_high": high,
                })
        for seed in lock["seeds"]:
            real_name = f"real_{seed}"
            if real_name not in per_model:
                continue
            for mode in BIOCHEMICAL_CONTRASTS:
                comparison = f"{mode}_{seed}"
                if comparison not in per_model:
                    continue
                for panel_name, panel_mask in (("full", None), ("mapped", mapped)):
                    low, high = _bootstrap_difference(
                        truth, per_model[real_name], per_model[comparison], support, panel_mask,
                        config["bootstrap_replicates"], 9317 + CAMP_EXTERNAL.index(study),
                    )
                    interval_rows.append({
                        "study": study, "model": real_name, "reference": comparison,
                        "panel": panel_name, "difference_ci_low": low,
                        "difference_ci_high": high,
                    })

    study_summary = pd.DataFrame(study_rows)
    per_metabolite = pd.DataFrame(target_rows)
    intervals = pd.DataFrame(interval_rows)
    study_summary.to_csv(args.output / "per_study.csv", index=False)
    per_metabolite.to_csv(args.output / "per_metabolite.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    intervals.to_csv(args.output / "paired_bootstrap.csv", index=False)
    eligible = study_summary[study_summary.status == "scored"]
    macro = eligible.groupby(["model", "panel"], as_index=False).agg(
        mean_study_median_spearman=("median_spearman", "mean"),
        studies=("median_spearman", "count"),
        total_target_scores=("scored_targets", "sum"),
    )
    macro.to_csv(args.output / "macro.csv", index=False)
    json_file(args.output / "score_manifest.json", {
        "lock_sha256": file_digest(args.lock_dir / "lock.json"),
        "scored_outcomes": {study: file_digest(data.camp_root / study / "metabolite.local.npz")
                              for study in CAMP_EXTERNAL if study not in lock["excluded_empty_cohorts"]},
        "score_files": {
            name: file_digest(args.output / name)
            for name in ("per_study.csv", "per_metabolite.csv.gz", "paired_bootstrap.csv", "macro.csv")
        },
    })
    print(macro.to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/v3"))
    parser.add_argument("--config", type=Path, default=Path("configs/metabolic_v5.json"))
    parser.add_argument("--pretraining", type=Path, default=Path("artifacts/metabolic-v5/pretraining"))
    parser.add_argument("--v4-pretraining", type=Path, default=Path("artifacts/metabolic-v4/rna"))
    sub = parser.add_subparsers(dest="command", required=True)
    dev = sub.add_parser("develop")
    dev.add_argument("--output", type=Path, default=Path("artifacts/metabolic-v5/development"))
    dev.add_argument("--epochs", type=int)
    dev.add_argument("--updates-per-source", type=int)
    dev.add_argument("--modes", nargs="+", choices=MODEL_MODES)
    dev.add_argument("--seeds", nargs="+", type=int)
    dev.add_argument("--skip-random-forest", action="store_true")
    lock_parser = sub.add_parser("lock")
    lock_parser.add_argument("--development", type=Path, default=Path("artifacts/metabolic-v5/development"))
    lock_parser.add_argument("--output", type=Path, default=Path("artifacts/metabolic-v5/locked"))
    lock_parser.add_argument("--modes", nargs="+", choices=MODEL_MODES)
    lock_parser.add_argument("--seeds", nargs="+", type=int)
    score_parser = sub.add_parser("score")
    score_parser.add_argument("--lock-dir", type=Path, default=Path("artifacts/metabolic-v5/locked"))
    score_parser.add_argument("--output", type=Path, default=Path("artifacts/metabolic-v5/external"))
    args = parser.parse_args()
    if args.command == "develop":
        develop(args)
    elif args.command == "lock":
        lock(args)
    else:
        args.output.mkdir(parents=True, exist_ok=True)
        score(args)


if __name__ == "__main__":
    main()
