"""Fit-only model selection and cohort-batched training for FluxRankNet."""
import argparse
from dataclasses import asdict, dataclass, replace
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
import torch
from torch.nn.functional import one_hot

from data_pipeline.human_gem import stable_gene
from metacompass.metabolic_formal_residual import choose_ridge
from metacompass.nextgen_adaptive_metaridge import analytical_donor_loo
from metacompass.nextgen_data import (
    MIN_DONORS, available_mean, disjoint, inner_splits, read_packet, seal, source_sha,
    support, target_rhos, validate_labels,
)
from metacompass.nextgen_losses import (
    coral_loss, masked_huber, within_cohort_pearson_loss, within_cohort_rank_loss,
)
from metacompass.v5_experiment import _source_weights
from metacompass.v6_baselines import features, kernel_predict, kernels, mask_groups
from models.metabolic_fluxrank import FluxRankNet, SignedFlux, compile_graph
from models.metabolic_programhub import _rank_gaussian

SEEDS = (3019, 3027, 3041)
SEEDS_V2 = (*SEEDS, 3053, 3061)
CHECKPOINT_STEPS = (60, 100, 150, 200)
ARMS = ("ranknet", "fluxrank", "unsigned", "residual", "huber", "no_coral", "pairwise", "all_genes")


def match_genes(genes, registry):
    axis = {}
    for i, gene in enumerate(genes):
        axis.setdefault(stable_gene(str(gene)), []).append(i)
    aliases = {}
    for identifier, annotation in registry["genes"].items():
        for name in (identifier, annotation.get("geneSymbols") or ""):
            matches = axis.get(stable_gene(name), ())
            if len(matches) == 1:
                aliases[identifier] = matches[0]
                break
    return aliases


def _view(x, name):
    if name == "log":
        return x
    if name != "rank":
        raise ValueError("RNA view must be rank or log")
    result = []
    for start in range(0, len(x), 128):
        values = torch.as_tensor(np.array(x[start:start + 128], dtype=np.float32, copy=True))
        observed = torch.isfinite(values)
        z = _rank_gaussian(values, observed).masked_fill(~observed, torch.nan)
        result.append(z.numpy())
    return np.concatenate(result)


@dataclass(frozen=True)
class RNAView:
    name: str
    index: np.ndarray
    center: np.ndarray
    spread: np.ndarray

    @classmethod
    def fit(cls, x, view, top_k, metabolic):
        z = _view(x, view)
        keep = np.isfinite(z).sum(0) >= max(1, .6 * len(z))
        observed = np.flatnonzero(keep)
        if not len(observed):
            raise ValueError("No sufficiently observed fitting RNA genes")
        means = np.nanmean(z[:, observed], axis=0, dtype=np.float64)
        sds = np.nanstd(z[:, observed], axis=0, dtype=np.float64)
        metabolic = np.isin(observed, metabolic)
        admissible = metabolic | (sds > 1e-4)
        if top_k is not None:
            varying = np.argsort(-sds, kind="stable")[:top_k]
            admissible &= metabolic | np.isin(np.arange(len(observed)), varying)
        ix = observed[admissible]
        if not len(ix):
            raise ValueError("No variable genes or measured metabolic genes in fitting RNA")
        return cls(view, ix, means[admissible], np.where(sds[admissible] > 1e-4, sds[admissible], 1.))

    def transform(self, x):
        x = _view(x, self.name)
        v = (x[:, self.index] - self.center) / self.spread
        return np.nan_to_num(v, nan=0.).clip(-6., 6.).astype(np.float32)


@dataclass(frozen=True)
class FluxConfig:
    view: str = "rank"
    top_k: int | None = 2000
    latent: int = 32
    gene_dropout: float = .3
    coral: float = .05
    anchor: float = .075
    pairwise: float = 0.
    objective: str = "pearson"
    steps: int = 200
    hidden: int = 64
    gain: float = .25
    learning_rate: float = .003
    weight_decay: float = .05
    batch_limit: int = 256
    dropout: float = .35
    noise: float = .05

    def __post_init__(self):
        if self.objective not in ("pearson", "huber") or self.view not in ("rank", "log"):
            raise ValueError("Invalid FluxRankNet objective or input view")
        if (self.steps < 1 or not MIN_DONORS <= self.batch_limit <= 256 or self.latent < 1
                or (self.top_k is not None and self.top_k < 1) or not 0 <= self.gain <= 1):
            raise ValueError("Invalid FluxRankNet training schedule, input budget, or residual gain")


def options(arm, matched=None):
    regularizers = (
        {"hidden": 64, "top_k": 2000, "gene_dropout": .3, "weight_decay": .05},
        {"hidden": 128, "top_k": 4000, "gene_dropout": .5, "weight_decay": .10},
    )
    base = (matched,) if matched is not None else tuple(
        FluxConfig(view=view, **reg) for reg in regularizers for view in ("rank", "log")
    )
    if arm == "ranknet" and matched is None:
        base += tuple(replace(config, latent=128) for config in base if config.hidden == 128)
    setting = {
        "ranknet": {}, "fluxrank": {}, "unsigned": {}, "residual": {},
        "huber": {"objective": "huber"},
        "no_coral": {"coral": 0.},
        "pairwise": {"pairwise": .15},
        "all_genes": {"top_k": None},
    }[arm]
    grid = tuple(replace(config, **setting) for config in base)
    if arm == "residual":
        grid = (replace(grid[0], gain=0.), *grid, replace(grid[0], gain=.5))
    return grid


def training_blocks(study, limit, rng):
    blocks = []
    for cohort in np.unique(study):
        rows = np.flatnonzero(study == cohort)
        blocks.append(rows if len(rows) <= limit else np.sort(rng.choice(rows, limit, replace=False)))
    return np.concatenate(blocks)


def donor_blocks(pred, labels, latent, study, donor, blocks=None):
    if blocks is None:
        keys = torch.stack((study, donor), dim=1)
        blocks = torch.unique(keys, dim=0, return_inverse=True)
    unique, index = blocks
    if len(unique) == len(pred):
        return pred, labels, latent, study
    group = one_hot(index, num_classes=len(unique)).T.to(pred.dtype)
    valid = torch.isfinite(labels)
    weight = group @ valid.to(pred.dtype)
    a = (group @ torch.where(valid, pred, 0.)) / weight.clamp_min(1)
    b = ((group @ torch.where(valid, labels, 0.)) / weight.clamp_min(1)).masked_fill(weight == 0, torch.nan)
    z = (group @ latent) / group.sum(1, keepdim=True)
    return a, b, z, unique[:, 0]


def _ridge_offset(fit, y, query, minimum, *, view, alpha):
    x, q, _ = features(fit.x, query.x, view)
    if not x.shape[1]:
        raise ValueError("No variable fitting RNA genes for the Ridge offset")
    gram, cross = kernels(x, q, "linear")
    active = support(y, fit.donor, minimum)
    query_base = kernel_predict(gram, cross, y, fit.study, fit.donor, active, (alpha,), minimum=minimum)[alpha]
    train_base = np.zeros_like(y)
    for rows, cols in mask_groups(y, active, minimum):
        donors = fit.donor[rows]
        weights = _source_weights(fit.study[rows], donors)
        train_base[np.ix_(rows, cols)] = analytical_donor_loo(
            gram[np.ix_(rows, rows)], y[np.ix_(rows, cols)], donors, alpha, weights,
        )
    return train_base, np.nan_to_num(query_base, nan=0.)


def adamw(model, config):
    decay, exempt, gate = [], [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        module_name, _, leaf = name.rpartition(".")
        module = model.get_submodule(module_name)
        if leaf == "flux_gate":
            gate.append(parameter)
        elif leaf == "bias" or module_name.startswith("flux") or isinstance(module, torch.nn.LayerNorm):
            exempt.append(parameter)
        else:
            decay.append(parameter)
    groups = [{"params": decay, "weight_decay": config.weight_decay},
              {"params": exempt, "weight_decay": 0.}]
    if gate:
        groups.append({"params": gate, "weight_decay": .01})
    return torch.optim.AdamW(groups, lr=config.learning_rate)


def flux_features(fit, query, registry, parents):
    """The initialized, row-normalized signed output, scaled using reference RNA only."""
    disjoint(fit, query)
    mapped = match_genes(fit.genes, registry)
    if not mapped:
        return np.zeros((len(fit.x), 1)), np.zeros((len(query.x), 1))
    chosen = RNAView.fit(fit.x, "log", 0, list(mapped.values()))
    lookup = {j: i for i, j in enumerate(chosen.index)}
    genes = {g: lookup[j] for g, j in mapped.items() if j in lookup}
    graph = compile_graph(registry, parents, genes)
    model = SignedFlux(len(chosen.index), len(parents), graph).eval()
    with torch.no_grad():
        return tuple(model(torch.from_numpy(chosen.transform(p.x))).numpy() for p in (fit, query))


def cosine_schedule(optimizer, steps):
    warmup = max(1, round(steps * .10)) if steps > 1 else 0
    if not warmup:
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)
    warm = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1 / warmup, total_iters=warmup)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps - warmup)
    return torch.optim.lr_scheduler.SequentialLR(optimizer, [warm, cosine], milestones=[warmup])


def validation_checkpoints(config):
    return tuple(step for step in CHECKPOINT_STEPS if step < config.steps) + (config.steps,)


def train_checkpoints(fit, y, query, *, config, arm, registry, parents, seed, device, checkpoints,
                      minimum=MIN_DONORS, return_latent=False):
    if not checkpoints or min(checkpoints) < 1 or max(checkpoints) > config.steps:
        raise ValueError("Checkpoint falls outside the training schedule")
    disjoint(fit, query)
    y = validate_labels(fit, y)
    if arm not in ARMS:
        raise ValueError(f"Unknown FluxRankNet arm {arm}")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    mapped = match_genes(fit.genes, registry)
    transform = RNAView.fit(fit.x, config.view, config.top_k, list(mapped.values()))
    a = transform.transform(fit.x)
    b = transform.transform(query.x)
    lookup = {raw: i for i, raw in enumerate(transform.index)}
    aliases = {g: lookup[j] for g, j in mapped.items() if j in lookup}
    # All controls except RankNet use the same topology.
    graph = None if arm == "ranknet" else compile_graph(registry, parents, aliases)
    active = support(y, fit.donor, minimum)
    if not active.any():
        raise ValueError("No target has enough fitting donors")
    visible = np.isfinite(y)
    n = visible.sum(0).clip(1)
    center = np.where(visible, y, 0.).sum(0) / n
    spread = np.sqrt(np.where(visible, (y - center) ** 2, 0.).sum(0) / n).clip(1e-4)
    target = (y - center) / spread
    target[:, ~active] = np.nan
    base, query_base, anchor_info = None, None, {}
    if arm == "residual":
        (view, alpha), fallback = choose_ridge(fit.x, y, fit.donor, False)
        anchor_info = {"ridge_view": view, "ridge_alpha": alpha, "ridge_fallback": fallback}
        base, query_base = _ridge_offset(fit, target, query, minimum, view=view, alpha=alpha)
        if config.gain == 0:
            pred = query_base * spread + center
            pred[:, ~active] = np.nan
            return dict.fromkeys(checkpoints, pred), {"trainable_params": 0, "genes": len(transform.index), "signed_edges": 0} | anchor_info

    model = FluxRankNet(a.shape[1], y.shape[1], graph=graph, unsigned=arm == "unsigned",
                        latent=config.latent, hidden=config.hidden, gene_dropout=config.gene_dropout, dropout=config.dropout,
                        noise=config.noise).to(device)
    opt = adamw(model, config)
    schedule = cosine_schedule(opt, config.steps)
    a, b = (torch.as_tensor(v, device=device) for v in (a, b))
    y_train = torch.as_tensor(target, dtype=torch.float32, device=device)
    cohort = torch.as_tensor(np.unique(fit.study, return_inverse=True)[1], device=device)
    donor = torch.as_tensor(np.unique(fit.donor, return_inverse=True)[1], device=device)
    if base is not None:
        base = torch.as_tensor(base, dtype=torch.float32, device=device)
    with torch.no_grad():
        a_flux, b_flux = (None, None) if model.flux is None else (
            model.flux.reaction_activity(a), model.flux.reaction_activity(b)
        )
    blocks = None
    if np.unique(fit.study, return_counts=True)[1].max() <= config.batch_limit:
        rows = training_blocks(fit.study, config.batch_limit, rng)
        ids = torch.stack((cohort[rows], donor[rows]), dim=1)
        blocks = torch.unique(ids, dim=0, return_inverse=True)
    forecasts = {}
    for step in range(1, max(checkpoints) + 1):
        rows = training_blocks(fit.study, config.batch_limit, rng)
        rows = torch.as_tensor(rows, device=device)
        pred, latent = model(a[rows], None if a_flux is None else a_flux[rows])
        if base is not None:
            pred = base[rows] + config.gain * pred
        pred, labels, latent, study = donor_blocks(pred, y_train[rows], latent, cohort[rows], donor[rows], blocks=blocks)
        anchor = masked_huber(pred, labels, study)
        loss = anchor if config.objective == "huber" else (
            within_cohort_pearson_loss(pred, labels, study, minimum=minimum) + config.anchor * anchor
        )
        if config.pairwise:
            loss = loss + config.pairwise * within_cohort_rank_loss(pred, labels, study)
        if config.coral:
            loss = loss + config.coral * coral_loss(latent, study)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite FluxRankNet training loss")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if step in checkpoints:
            model.eval()
            with torch.inference_mode():
                pred, z_query = model(b, b_flux)
                if return_latent:
                    z_fit = model(a, a_flux)[1]
                    forecasts[step] = (z_fit.cpu().numpy(), z_query.cpu().numpy())
                pred = pred.cpu().numpy()
            if return_latent:
                model.train()
                continue
            model.train()
            if query_base is not None:
                pred = query_base + config.gain * pred
            pred = pred * spread + center
            if not np.isfinite(pred).all():
                raise FloatingPointError("Nonfinite supported FluxRankNet predictions")
            pred[:, ~active] = np.nan
            forecasts[step] = pred
    return forecasts, {"trainable_params": sum(p.numel() for p in model.parameters()),
                      "genes": len(transform.index), "signed_edges": len(graph.edges) if graph else 0} | anchor_info


def train_once(fit, y, query, *, config, checkpoint=None, **kwargs):
    step = config.steps if checkpoint is None else checkpoint
    forecasts, details = train_checkpoints(fit, y, query, config=config, checkpoints=(step,), **kwargs)
    return forecasts[step], details


def standardize_predictions(pred, study, scale):
    if scale == "none":
        return pred
    result = np.full_like(pred, np.nan, dtype=float)
    for cohort in np.unique(study):
        rows = study == cohort
        values = pred[rows]
        keep = np.isfinite(values).all(0)
        z = values[:, keep]
        if scale == "rank":
            z = rankdata(z, axis=0)
        elif scale != "z":
            raise ValueError("Unknown seed ensemble normalization")
        z = (z - z.mean(0)) / z.std(0).clip(1e-8)
        result[np.ix_(rows, keep)] = z
    return result


def fit_predict(fit, y, query, *, registry, parents, arms, strategy, device, seeds=SEEDS,
                scale="rank", grids=None, progress=None):
    disjoint(fit, query)
    y = validate_labels(fit, y)
    if len(parents) != len(fit.targets) or not arms or not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Missing or inconsistent FluxRankNet targets, arms, or seeds")
    torch.use_deterministic_algorithms(True)
    splits = list(inner_splits(fit, strategy))
    predictions, scores, selected, sizes = {}, {}, {}, {}
    if len(set(arms)) != len(arms) or not set(arms) <= set(ARMS):
        raise ValueError("Invalid or duplicate FluxRankNet arms")
    prepared = [(fit.take(train), fit.take(val), y[train], y[val]) for train, val in splits]
    matched = None
    order = sorted(arms, key=lambda arm: arm != "fluxrank")
    for arm in order:
        anchor = matched
        configs = grids[arm] if grids is not None else options(arm, anchor)
        scores[arm], usable = [], []
        for i, config in enumerate(configs):
            checkpoints = validation_checkpoints(config)
            if arm == "residual" and config.gain == 0:
                checkpoints = checkpoints[:1]
            cells = {step: [] for step in checkpoints}
            for a, b, y_train, y_val in prepared:
                if not support(y_train, a.donor).any():
                    for row in cells.values():
                        row.append(None)
                    continue
                path, _ = train_checkpoints(a, y_train, b, config=config, arm=arm, registry=registry,
                                            parents=parents, seed=seeds[0], device=device, checkpoints=checkpoints)
                for step, pred in path.items():
                    rho = target_rhos(y_val, pred, b.donor, b.study, minimum=4)
                    cells[step].append(float(available_mean(rho)) if np.isfinite(rho).any() else None)
            for step, row in cells.items():
                scores[arm].append({"config": asdict(config), "checkpoint": step, "fold_rho": row})
                if None not in row:
                    usable.append((np.mean(row), -step, -i))
            if progress is not None:
                progress(f"{arm} configuration {i + 1}/{len(configs)} scored")
        if not usable:
            raise ValueError(f"No {arm} candidate can be scored in every fitting inner fold")
        _, neg_step, neg_index = max(usable)
        step, config = -neg_step, configs[-neg_index]
        if arm == "fluxrank":
            matched = config
        forecasts = []
        for seed in seeds:
            pred, detail = train_once(fit, y, query, config=config, checkpoint=step, arm=arm, registry=registry,
                                      parents=parents, seed=seed, device=device)
            forecasts.append(standardize_predictions(pred, query.study, scale))
        predictions[arm] = np.mean(forecasts, axis=0)
        selected[arm] = asdict(config) | detail | {"checkpoint": step}
        if progress is not None:
            progress(f"{arm} sealed in memory at checkpoint {step}")
        sizes[arm] = detail["trainable_params"]
    return predictions, {"inner_cv_scores": scores, "selected_hyperparams": selected,
                         "trainable_params": sizes, "ensemble_scale": scale,
                         "selection_seed": seeds[0]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fit", "query", "registry", "target-map", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--strategy", choices=("study", "donor"), required=True)
    parser.add_argument("--arms", choices=ARMS, nargs="+", default=list(ARMS))
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--ensemble-scale", choices=("rank", "z", "none"), default="rank")
    args = parser.parse_args()
    start = perf_counter()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(4)
    a, y = read_packet(args.fit, fitting=True)
    b = read_packet(args.query, fitting=False)
    registry = json.loads(args.registry.read_text())
    mapping = json.loads(args.target_map.read_text())
    if list(a.targets) != [str(r["target"]) for r in mapping]:
        raise ValueError("Target mapping differs from the ordered input target axis")
    with threadpool_limits(4):
        predictions, info = fit_predict(
            a, y, b, registry=registry, parents=[r["parent"] for r in mapping], arms=args.arms,
            strategy=args.strategy, seeds=tuple(args.seeds), scale=args.ensemble_scale, device=args.device,
        )
    seal(args.out, b, predictions, info | {
        "seed": list(args.seeds), "git_sha": source_sha(),
        "gpu_model": torch.cuda.get_device_name() if args.device == "cuda" else "CPU",
        "query_outcomes_read": 0, "wall_seconds": perf_counter() - start,
    })


if __name__ == "__main__":
    main()
