"""Small donor-separated metabolic post-training on development CCLE and DepMap pairs."""
from dataclasses import asdict
import hashlib
from pathlib import Path
import time

import numpy as np
import torch
from scipy.linalg import solve
from scipy.stats import spearmanr
from torch import nn
from torch.nn import functional as F

from metacompass.training_runtime import atomic_save
from metacompass.v7_bulk import BULK_REVISION, BULK_WEIGHTS
from metacompass.v7_checkpoint import FrozenRepresentation
from metacompass.v7_data import PILOT_COVERAGE_FLOOR, align
from metacompass.v7_network import assay_routes, representation_graph_sha256, structural_control
from models.metabolic_v7 import EXPRESSIVE, GeneReadout, MetabolicPrototype


def fit_standardize(array, fit):
    visible = np.isfinite(array[fit])
    count = visible.sum(0).clip(1)
    centered = np.where(visible, array[fit], 0)
    location = centered.sum(0) / count
    scale = np.sqrt(np.where(visible, (centered - location)**2, 0).sum(0) / count)
    scale = np.where(scale >= 1e-4, scale, 1.)
    transformed = ((array - location) / scale).clip(-8, 8).astype(np.float32)
    return transformed, location.astype(np.float32), scale.astype(np.float32)


def supported_targets(y, fit, limit, optional_mask=None):
    z = y[fit]
    enough = (np.isfinite(z).sum(0) >= max(8, int(.6 * len(fit))))
    if optional_mask is not None:
        enough &= optional_mask
    valid = np.flatnonzero(enough)
    score = np.nanstd(z[:, valid], axis=0)
    valid = valid[score > 1e-6]
    return valid[:limit]


def paired_median(y, pred):
    values = []
    for target, estimate in zip(y.T, pred.T, strict=True):
        keep = np.isfinite(target) & np.isfinite(estimate)
        if keep.sum() >= 6 and np.ptp(target[keep]) > 0:
            values.append(float(spearmanr(target[keep], estimate[keep]).statistic)
                          if np.ptp(estimate[keep]) else 0.)
    return {"median_rho": float(np.median(values)) if values else None, "scored_targets": len(values)}


def ridge(x, y, fit, query):
    observed = np.isfinite(x)
    x = np.nan_to_num(fit_standardize(x, fit)[0])
    variable = (observed[fit].mean(0) >= .6) & (x[fit].std(0) > 1e-5)
    x = x[:, variable]
    if not x.shape[1]:
        raise ValueError("No supported Ridge inputs")
    gram = (x @ x.T / x.shape[1]).astype(np.float64)
    y_standardized = fit_standardize(y, fit)[0]
    splits = np.array_split(fit, 3)
    candidates = (.05, 1., 8.)

    def forecast(rows, targets, eval_rows, alpha):
        result = np.zeros((len(eval_rows), targets.shape[1]), dtype=np.float32)
        for i, target in enumerate(targets.T):
            measured = rows[np.isfinite(target[rows])]
            if len(measured) >= 3:
                anchor = target[measured].mean()
                system = gram[np.ix_(measured, measured)]
                diagonal = np.arange(len(measured))
                system[diagonal, diagonal] += alpha
                result[:, i] = anchor + gram[np.ix_(eval_rows, measured)] @ solve(
                    system, target[measured] - anchor, assume_a="pos",
                )
        return result

    # Penalization is selected on inner splits using correlations, with no query labels.
    values = []
    for alpha in candidates:
        scores = []
        for inner_query in splits:
            inner_fit = np.setdiff1d(fit, inner_query)
            score = paired_median(y[inner_query], forecast(inner_fit, y_standardized, inner_query, alpha))
            scores.append(score["median_rho"] if score["median_rho"] is not None else 0.)
        values.append(float(np.mean(scores)))
    alpha = candidates[int(np.argmax(values))]
    return forecast(fit, y_standardized, query, alpha), alpha


class NonGraph(nn.Module):
    """Same dot-product target heads. Inputs are contextual genes and their mean."""
    def __init__(self, genes, assays, width, bulk_width=256):
        super().__init__()
        self.context = nn.Linear(bulk_width, width, bias=False)
        self.raw = nn.Linear(1, width, bias=False)
        self.norm = nn.LayerNorm(width, elementwise_affine=False)
        self.readout = GeneReadout(width, assays)
        self.dependency = GeneReadout(width, genes)

    def forward(self, x, seen, hidden, dependency_targets):
        values = self.norm(self.context(hidden) + self.raw(x[..., None]))
        values = values.masked_fill(~seen[..., None], 0.)
        pooled = values.sum(1) / seen.sum(1, keepdim=True).clamp_min(1)
        assay_index = torch.arange(len(self.readout.weight), device=x.device)
        assay = self.readout(pooled[:, None, :].expand(-1, len(assay_index), -1), assay_index)
        return assay, self.dependency(values.index_select(1, dependency_targets), dependency_targets)


def masked_huber(prediction, y):
    finite = torch.isfinite(y)
    error = F.smooth_l1_loss(prediction, torch.where(finite, y, prediction.detach()), reduction="sum")
    return error / finite.sum().clamp_min(1)


def train_comparison(model, label, inputs, ys, fit, query, targets, device, batch, epochs, seed):
    x, seen, context = (tensor.to(device) for tensor in inputs)
    abundance, dependency = (tensor.to(device) for tensor in ys)
    targets = targets.to(device)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0015, weight_decay=.015)
    rng = np.random.default_rng(seed)
    history = []
    steps = 0

    def predict(index):
        if label == "pretrained_no_graph":
            return model(x[index], seen[index], context[index], targets)
        state = model.encode(x[index], seen[index], context[index])
        return model.abundance(state), model.gene_task(state, targets, "dependency")

    for epoch in range(epochs):
        model.train()
        order = rng.permutation(fit)
        losses = []
        for indices in np.array_split(order, int(np.ceil(len(fit) / batch))):
            index = torch.from_numpy(indices).to(device)
            optimizer.zero_grad(set_to_none=True)
            ab, dep = predict(index)
            loss = masked_huber(ab, abundance[index]) + masked_huber(dep, dependency[index])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
            steps += 1
        history.append(float(np.mean(losses)))
        print(label, f"epoch={epoch+1}/{epochs}", f"train_loss={history[-1]:.5f}", flush=True)

    def evaluate(index):
        model.eval()
        with torch.inference_mode():
            all_batches = []
            for indices in np.array_split(index, int(np.ceil(len(index) / batch))):
                ind = torch.from_numpy(indices).to(device)
                all_batches.append(tuple(t.cpu().numpy() for t in predict(ind)))
            return tuple(np.concatenate(t) for t in zip(*all_batches, strict=True))

    return evaluate(query), history, steps


def run_pilot(net, joined, encoder, output, device, backend, samples, batch, epochs, seed):
    if samples < 32 or batch < 1 or epochs < 1:
        raise ValueError("Pilot requires ≥32 profiles and positive batch/epochs")
    data, rows, panels, functional, _, _ = joined
    if functional is None:
        raise ValueError("Pilot requires the verified DepMap CRISPR release")
    _, dependency, model_table, _ = functional
    cohort = next(row for row in rows if row.name == "CCLE")
    eligible = model_table.index.intersection(panels["CCLE"].matrix.index)
    source = panels["CCLE"].matrix
    raw = align(source.loc[eligible], encoder.genes)
    coverage = np.isfinite(raw).mean(1)
    available = np.flatnonzero(coverage >= PILOT_COVERAGE_FLOOR)
    if len(available) < samples:
        raise ValueError("Insufficient held-donor pairs meeting the exploratory BulkRNA coverage floor")
    rng = np.random.default_rng(seed)
    picked = rng.choice(available, size=samples, replace=False)
    identifiers = eligible[picked]
    train_size = 3 * samples // 4
    fit, query = np.arange(train_size), np.arange(train_size, samples)
    dep_lookup = model_table.index.get_indexer(identifiers)
    met_lookup = list(cohort.sample_ids)
    met_order = [met_lookup.index(i) for i in identifiers]
    assay = data._ccle.dev[met_order].astype(np.float32)
    dependency = dependency[dep_lookup]
    mapping = data.graph_mapping()
    mapped = np.array([bool(mapping.get(key)) for key in cohort.target_keys])
    assay_index = np.concatenate((
        supported_targets(assay, fit, 20, mapped),
        supported_targets(assay, fit, 8, ~mapped),
    ))
    with_gpr = np.asarray(net.gene_reaction.getnnz(axis=1)) > 0
    dep_index = supported_targets(dependency, fit, 32, with_gpr)
    if not len(assay_index) or not len(dep_index):
        raise ValueError("No supported assay or dependency targets in fitting rows")
    keys = [cohort.target_keys[i] for i in assay_index]
    assay, dependency = assay[:, assay_index], dependency[:, dep_index]
    y1, _, _ = fit_standardize(assay, fit)
    y2, _, _ = fit_standardize(dependency, fit)
    map_columns = {gene: i for i, gene in enumerate(encoder.genes)}
    selected = [map_columns.get(gene, -1) for gene in net.genes]
    print(f"Extracting frozen bulk tokens for {samples} development profiles", flush=True)
    hidden = encoder.cached(Path(output) / "ccle_context.pt", raw[picked], "log2_TPM_plus_1", selected)
    native = align(source.loc[identifiers], net.genes)
    x, location, scale = fit_standardize(native, fit)
    seen = np.isfinite(x)
    # Suppress samples/genes lacking true contextual input after centering.
    pretraining_observed = np.isfinite(raw[picked][:, np.maximum(selected, 0)]) & (np.array(selected) >= 0)
    pretraining_mask = torch.from_numpy(pretraining_observed)
    hidden = hidden.float()
    local_fit = hidden[fit].sum(0)/pretraining_mask[fit].sum(0).clamp_min(1)[:, None]
    hidden = (hidden - local_fit).masked_fill(~pretraining_mask[..., None], 0.)
    x_tensor = torch.from_numpy(np.nan_to_num(x))
    inputs = x_tensor, torch.from_numpy(seen), hidden
    ys = torch.from_numpy(y1), torch.from_numpy(y2)
    records = {}
    for task, labels in (("abundance", assay), ("dependency", dependency)):
        pred, alpha = ridge(raw[picked], labels, fit, query)
        records.setdefault("raw_RNA_ridge", {})[task] = {**paired_median(labels[query], pred), "alpha": alpha}

    assay_map = assay_routes(net, keys, mapping)
    control = structural_control(net, seed)
    for name in ("pretrained_no_graph", "true_graph", "rewired_graph"):
        torch.manual_seed(seed)
        if name == "pretrained_no_graph":
            model = NonGraph(len(net.genes), len(keys), EXPRESSIVE.width)
        else:
            g = control if name == "rewired_graph" else net
            model = MetabolicPrototype(g, assay_map, spec=EXPRESSIVE, backend=backend)
        start = time.perf_counter()
        preds, losses, steps = train_comparison(model, name, inputs, ys, fit, query, torch.from_numpy(dep_index),
                                                device, batch, epochs, seed)
        records[name] = {"parameters": sum(p.numel() for p in model.parameters()), "train_loss": losses,
                         "elapsed_s": time.perf_counter()-start, "optimizer_steps": steps}
        for task, label, prediction in zip(("abundance", "dependency"), (assay, dependency), preds, strict=True):
            records[name][task] = paired_median(label[query], prediction)
        if name == "true_graph":
            recorded_state = {k: v.detach().cpu() for k, v in model.backbone.state_dict().items()}
            atomic_save({
                "version": 2, "capacity": asdict(EXPRESSIVE), "physical_sha256": net.physical_sha256,
                "graph_sha256": representation_graph_sha256(net),
                "upstream_revision": BULK_REVISION, "upstream_sha256": BULK_WEIGHTS,
                "backbone": recorded_state, "rna_genes": net.genes, "reactions": net.reactions,
                "species": net.species, "modules": net.modules, "concepts": net.concepts,
                "rna_location": torch.from_numpy(location), "rna_scale": torch.from_numpy(scale),
                "context_fit_mean": local_fit,
                "stage": "development joint abundance plus dependency",
                "checkpoint_source": "frozen BulkRNABert release 4ee84d5",
            }, Path(output) / "prototype_backbone.pt")
            replay = FrozenRepresentation(net, Path(output) / "prototype_backbone.pt", backend=backend)
            with torch.inference_mode():
                expected = model.backbone.to("cpu")(x_tensor[query[:1]], inputs[1][query[:1]], hidden[query[:1]])
                actual = replay.backbone(x_tensor[query[:1]], inputs[1][query[:1]], hidden[query[:1]])
                records[name]["backbone_reload_max_abs"] = max(
                    (a - b).abs().max().item() for a, b in zip(vars(expected).values(), vars(actual).values(), strict=True)
                )
    return {
        "scope": "single prespecified internal CCLE non-Lung donor split; intersected CRISPR models",
        "seed": seed, "fit_donors": len(fit), "validation_donors": len(query), "epochs": epochs,
        "split_sha256": hashlib.sha256("\n".join(map(str, identifiers)).encode()).hexdigest(),
        "mapped_assays": int(mapped[assay_index].sum()), "assays": len(assay_index),
        "dependency_genes": len(dep_index), "coverage_floor": PILOT_COVERAGE_FLOOR, "profiles_coverage_min": float(coverage[picked].min()),
        "physical_sha256": net.physical_sha256, "permuted_neural_ports": control.neural_permuted_ports,
        "comparisons": records,
    }
