"""Frozen Human-GEM token attention and fold-local top-layer BulkFormer LoRA."""
import argparse
from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch
from torch.utils.checkpoint import checkpoint

from data_pipeline.download import file_digest
from data_pipeline.human_gem import stable_gene
from metacompass import v8_upstream
from metacompass.nextgen_adaptive_metaridge import AdaptiveMetaRidge
from metacompass.nextgen_benchmark import V12Inputs, renal_training_inputs, selected_assay
from metacompass.nextgen_data import (
    available_mean, disjoint, inner_splits, new_output, read_packet, seal, source_sha,
    support, target_rhos, validate_labels,
)
from metacompass.nextgen_fluxrank import donor_blocks, standardize_predictions
from metacompass.nextgen_losses import coral_loss, masked_huber, within_cohort_pearson_loss
from models.metabolic_bulkformer_mettoken import BulkFormerMetToken, MetabolicContext, MetTokenReadout, masked_mean


@dataclass(frozen=True)
class Settings:
    checkpoints: tuple = (20, 40, 60)
    width: int = 64
    block: int = 16
    batch: int = 1
    lr: float = .001
    decay: tuple = (.05, .10)
    coral: float = .05
    rank: int = 8
    last: int = 2
    projections: str = "attention"

    def __post_init__(self):
        if (not self.checkpoints or tuple(sorted(set(self.checkpoints))) != self.checkpoints
                or self.checkpoints[0] < 1 or min(self.width, self.block, self.batch, self.rank, self.last) < 1
                or self.lr <= 0 or not self.decay or min(self.decay) < 0 or self.coral < 0):
            raise ValueError("Invalid MetToken schedule or dimensions")


def source_axis(genes, vocabulary, gene_map):
    lookup = {}
    vocab = set(map(stable_gene, vocabulary))
    for i, gene in enumerate(genes):
        name = stable_gene(gene)
        stable = name if name in vocab else gene_map.get(name)
        if stable is not None:
            lookup.setdefault(stable, []).append(i)
    return np.array([indices[0] if len(indices := lookup.get(stable_gene(gene), ())) == 1 else -1
                     for gene in vocabulary], dtype=np.intp)


def symbol_map(path):
    if path is None:
        return {}
    rows = pd.read_csv(path, dtype=str, usecols=["ensid", "gene_name"]).dropna()
    pairs = rows.assign(ensid=rows.ensid.map(stable_gene), gene_name=rows.gene_name.map(stable_gene))
    return {symbol: stable.iloc[0] for symbol, stable in pairs.groupby("gene_name").ensid
            if len(set(stable)) == 1}


def metabolic_positions(vocabulary, registry):
    genes = {stable_gene(gene) for gene in registry["genes"]}
    return np.asarray([i for i, gene in enumerate(vocabulary) if stable_gene(gene) in genes], dtype=np.intp)


def aligned_expression(profile, vocabulary, mapping, unit):
    indices = source_axis(profile.genes, vocabulary, mapping)
    if len(vocabulary) > 1000 and np.mean(indices >= 0) < .5:
        raise ValueError("Supply a fixed gene map for the RNA axis; fewer than half of BulkFormer genes align")
    if unit not in {"log2", "log1p"}:
        raise ValueError("RNA unit must be log2 or log1p")
    x = profile.x if unit == "log2" else profile.x / np.log(2)
    return torch.from_numpy(v8_upstream.align_log_expression(x, indices))


def load_checked(weights, device, mode, config):
    return v8_upstream.load(weights, str(device), mode=mode, rank=config.rank,
                            last=config.last, targets=config.projections)


@dataclass(frozen=True)
class FrozenTokens:
    context: torch.Tensor
    observed: torch.Tensor
    pooled: np.ndarray
    global_mean: np.ndarray


def pathway_groups(pathways, genes):
    by_gene = {stable_gene(str(gene)): i for i, gene in enumerate(genes)}
    return [sorted({by_gene[name] for gene in pathways[key] if (name := stable_gene(gene)) in by_gene})
            for key in sorted(pathways)]


def autocast(device, precision):
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                          enabled=precision == "bf16")


@torch.no_grad()
def extract(backbone, expression, positions, *, device, precision, batch, groups=()):
    backbone.eval()
    positions = torch.as_tensor(positions, device=device, dtype=torch.long)
    if not len(positions):
        raise ValueError("The metabolic token subset is empty")
    context, observed, pooled, global_mean = [], [], [], []
    for slab in expression.split(batch):
        slab = slab.to(device)
        with autocast(device, precision):
            full = v8_upstream.latest_context(backbone, slab)
        keep = slab.index_select(1, positions) >= 0
        gene_tokens = full.index_select(1, positions).masked_fill(~keep[..., None], 0.)
        global_mean.append(masked_mean(full.float(), slab >= 0).cpu().numpy())
        means = [masked_mean(gene_tokens.float(), keep)]
        for group in groups:
            if group:
                means.append(masked_mean(gene_tokens[:, group].float(), keep[:, group]))
        context.append(gene_tokens.to(device="cpu", dtype=torch.float16))
        observed.append(keep.cpu())
        pooled.append(torch.cat(means, dim=-1).cpu().numpy())
    return FrozenTokens(torch.cat(context), torch.cat(observed), np.vstack(pooled), np.vstack(global_mean))


def cohort_donors(data, block, rng):
    batches = []
    for cohort in np.unique(data.study):
        available = np.flatnonzero(data.study == cohort)
        ordered = rng.permutation(available)
        _, distinct = np.unique(data.donor[ordered], return_index=True)
        batches.append(ordered[np.sort(distinct)[:block]])
    return np.concatenate(batches)


def _score_path(fit, y, source, fit_idx, query_idx, *, build, config, weight_decay, checkpoints, seed,
                device, precision, end_to_end):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = build().to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=config.lr, weight_decay=weight_decay)
    observed_y = np.isfinite(y)
    count = observed_y.sum(0).clip(1)
    center = np.where(observed_y, y, 0).sum(0) / count
    spread = np.sqrt(np.where(observed_y, (y - center) ** 2, 0).sum(0) / count).clip(1e-4)
    valid_targets = support(y, fit.donor)
    if not valid_targets.any():
        raise ValueError("Insufficient training donor support")
    normalized = (y - center) / spread
    normalized[:, ~valid_targets] = np.nan
    target = torch.as_tensor(normalized, dtype=torch.float32, device=device)
    studies = torch.as_tensor(np.unique(fit.study, return_inverse=True)[1], device=device)
    donors = torch.as_tensor(np.unique(fit.donor, return_inverse=True)[1], device=device)

    def forward(indices, training):
        outputs = []
        for chunk in np.array_split(indices, (len(indices) + config.batch - 1) // config.batch):
            with autocast(device, precision):
                if end_to_end:
                    x = source[chunk].to(device)
                    result = checkpoint(model, x, use_reentrant=False) if training else model(x)
                else:
                    result = model(source.context[chunk].to(device, dtype=torch.float32),
                                   source.observed[chunk].to(device))
            outputs.append(tuple(item.float() for item in result))
        return tuple(torch.cat(z) for z in zip(*outputs, strict=True))

    paths = {}
    for step in range(1, max(checkpoints) + 1):
        model.train()
        local = cohort_donors(fit, config.block, rng)
        rows = torch.as_tensor(local, device=device)
        pred, latent = forward(fit_idx[local], True)
        a, b, z, c = donor_blocks(pred, target[rows], latent, studies[rows], donors[rows])
        loss = within_cohort_pearson_loss(a, b, c) + .075 * masked_huber(a, b, c) + config.coral * coral_loss(z, c)
        if not torch.isfinite(loss):
            raise FloatingPointError("MetToken optimization is nonfinite")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 5., error_if_nonfinite=True)
        optimizer.step()
        if step in checkpoints:
            model.eval()
            with torch.no_grad():
                pred = forward(query_idx, False)[0].cpu().numpy() * spread + center
            if not np.isfinite(pred).all():
                raise FloatingPointError("MetToken forecast is nonfinite")
            pred[:, ~valid_targets] = np.nan
            paths[step] = pred
    return paths, sum(p.numel() for p in params)


def fit_models(fit, y, query, *, weights, registry, mapping, unit, mode, config, strategy, seeds, device,
               precision, pathways=None):
    disjoint(fit, query)
    y = validate_labels(fit, y)
    if mode not in {"kernel", "frozen", "lora"} or not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Invalid MetToken fit mode or seeds")
    initial = "lora" if mode == "lora" else "frozen"
    torch.manual_seed(seeds[0])
    backbone, vocabulary, receipt = load_checked(weights, device, initial, config)
    pos = metabolic_positions(vocabulary, registry)
    if not len(pos):
        raise ValueError("Registry has no gene in the BulkFormer vocabulary")
    expression = torch.cat((aligned_expression(fit, vocabulary, mapping, unit),
                            aligned_expression(query, vocabulary, mapping, unit)))
    n = len(fit.x)
    width = backbone.config.dim
    groups = pathway_groups(pathways or {}, np.asarray(vocabulary)[pos])
    source = expression
    if mode != "lora":
        source = extract(backbone, expression, pos, device=device, precision=precision, batch=config.batch, groups=groups)
    del backbone
    if mode == "kernel":
        values, summaries = {}, {}
        metabolic = [gene for gene in fit.genes if mapping.get(stable_gene(gene), stable_gene(gene)) in registry["genes"]]
        for name, view in (("mettoken_kernel", source.pooled), ("bulkformer_global_kernel", source.global_mean)):
            result, detail = AdaptiveMetaRidge(views=("rank", "rbf", "metabolic", "bulkformer"),
                                               metabolic_genes=metabolic).fit_predict(
                replace(fit, tokens=view[:n]), y, replace(query, tokens=view[n:]), strategy=strategy)
            values[name], summaries[name] = result["predictions"], detail
        return values, {"inner_cv_scores": {k: v["inner_cv_scores"] for k, v in summaries.items()},
                        "selected_hyperparams": {k: v["selected_hyperparams"] for k, v in summaries.items()},
                        "trainable_params": 0, "backbone": receipt, "metabolic_genes": len(pos)}

    def build():
        if mode == "frozen":
            return MetTokenReadout(width, len(fit.targets), config.width)
        base, axis, provenance = load_checked(weights, device, "lora", config)
        if axis != vocabulary or provenance != receipt:
            raise ValueError("BulkFormer checkpoint or layer registration changed")
        return BulkFormerMetToken(MetabolicContext(base, pos), MetTokenReadout(width, len(fit.targets), config.width))

    def model_path(a, y_a, rows_a, rows_b, decay, steps, seed):
        return _score_path(a, y_a, source, rows_a, rows_b, build=build, config=config,
                           weight_decay=decay, checkpoints=steps, seed=seed, device=device,
                           precision=precision, end_to_end=mode == "lora")

    scores, usable = [], []
    folds = list(inner_splits(fit, strategy))
    for weight in config.decay:
        cells = {step: [] for step in config.checkpoints}
        for train, val in folds:
            a, b = fit.take(train), fit.take(val)
            disjoint(a, b)
            path, _ = model_path(a, y[train], np.flatnonzero(train), np.flatnonzero(val),
                                 weight, config.checkpoints, seeds[0])
            for step, pred in path.items():
                rho = available_mean(target_rhos(y[val], pred, b.donor, b.study, minimum=4))
                cells[step].append(float(rho) if np.isfinite(rho) else None)
        for step, row in cells.items():
            scores.append({"weight_decay": weight, "checkpoint": step, "fold_rho": row})
            if all(v is not None for v in row):
                usable.append((np.mean(row), -step, weight))
    if not usable:
        raise ValueError("No MetToken checkpoint scored in every fitting fold")
    _, neg_step, decay = max(usable)
    step = -neg_step
    predictions = []
    for seed in seeds:
        path, params = model_path(fit, y, np.arange(n), np.arange(n, len(expression)),
                                  decay, (step,), seed)
        pred = standardize_predictions(path[step], query.study, "rank") if len(seeds) > 1 else path[step]
        predictions.append(pred)
    method = "mettoken_lora" if mode == "lora" else "mettoken_frozen"
    return {method: np.mean(predictions, axis=0)}, {
        "inner_cv_scores": scores, "selected_hyperparams": {"weight_decay": decay, "checkpoint": step,
        "rank": config.rank, "last": config.last, "targets": config.projections, "precision": precision},
        "trainable_params": params, "backbone": receipt, "metabolic_genes": len(pos),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="benchmark", required=True)
    for name in ("packet", "renal", "v12", "extract"):
        cmd = sub.add_parser(name)
        for option in ("weights", "registry", "out"):
            cmd.add_argument(f"--{option}", type=Path, required=True)
        for option in ("gene-map", "pathways"):
            cmd.add_argument(f"--{option}", type=Path)
        cmd.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
        cmd.add_argument("--precision", choices=("auto", "float32", "bf16"), default="auto")
        cmd.add_argument("--rna-unit", choices=("log1p", "log2"), default="log2" if name == "v12" else "log1p")
        cmd.add_argument("--batch", type=int, default=1)
        if name != "extract":
            cmd.add_argument("--mode", choices=("kernel", "frozen", "lora"), required=True)
            cmd.add_argument("--rank", type=int, choices=(4, 8), default=8)
            cmd.add_argument("--last", type=int, choices=(2, 4), default=2)
            cmd.add_argument("--lora-targets", choices=("qv", "attention"), default="attention")
            cmd.add_argument("--seeds", type=int, nargs="+", default=(3019,))
            cmd.add_argument("--block", type=int, default=16)
            cmd.add_argument("--checkpoints", type=int, nargs="+", default=(20, 40, 60))
        if name in ("packet", "extract"):
            cmd.add_argument("--query", type=Path, required=True, help="RNA-only NPZ")
        if name == "packet":
            cmd.add_argument("--fit", type=Path, required=True)
            cmd.add_argument("--strategy", choices=("study", "donor"), required=True)
        if name == "renal":
            for path in ("inputs", "assays", "author-map", "target-map"):
                cmd.add_argument(f"--{path}", type=Path, required=True)
            cmd.add_argument("--scope", choices=("paper_specimen", "strict_donor"), required=True)
            cmd.add_argument("--query", choices=("CPTAC", "CPTAC_val", "RC18", "RC20"), required=True)
        if name == "v12":
            for path in ("release", "scope", "target-map"):
                cmd.add_argument(f"--{path}", type=Path, required=True)
            cmd.add_argument("--outer", choices=range(3), type=int, required=True)
            cmd.add_argument("--panel", required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    os.umask(0o077)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(4)
    device = torch.device(args.device)
    can_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    precision = ("bf16" if can_bf16 else "float32") if args.precision == "auto" else args.precision
    if precision == "bf16" and not can_bf16:
        raise ValueError("Selected GPU cannot run bf16")
    started = perf_counter()
    if file_digest(args.weights / "model.pt") != v8_upstream.WEIGHTS:
        raise ValueError("BulkFormer Latest checkpoint SHA-256 differs")
    registry = json.loads(args.registry.read_text())
    mapping = symbol_map(args.gene_map)
    pathways = json.loads(args.pathways.read_text()) if args.pathways else {}
    config = Settings(batch=args.batch, rank=getattr(args, "rank", 8), last=getattr(args, "last", 2),
                      projections=getattr(args, "lora_targets", "attention"), block=getattr(args, "block", 16),
                      checkpoints=tuple(getattr(args, "checkpoints", (20, 40, 60))))
    with threadpool_limits(4):
        if args.benchmark == "extract":
            query = read_packet(args.query, fitting=False)
            base, vocabulary, provenance = load_checked(args.weights, device, "frozen", config)
            pos = metabolic_positions(vocabulary, registry)
            genes = np.asarray(vocabulary)[pos]
            expression = aligned_expression(query, vocabulary, mapping, args.rna_unit)
            result = extract(base, expression, pos, device=device, precision=precision, batch=config.batch,
                             groups=pathway_groups(pathways, genes))
            out = new_output(args.out)
            np.save(out / "context.npy", result.context.numpy(), allow_pickle=False)
            np.save(out / "observed.npy", result.observed.numpy(), allow_pickle=False)
            np.savez_compressed(out / "kernel_features.npz", sample=query.sample, donor=query.donor,
                                study=query.study, genes=genes, tokens=result.pooled, global_mean=result.global_mean)
            receipt = provenance | {"query_outcomes_read": 0, "git_sha": source_sha(),
                "sha256": {name: file_digest(out / name) for name in ("context.npy", "observed.npy", "kernel_features.npz")}}
            with (out / "fit.json").open("x") as stream:
                json.dump(receipt, stream, indent=2)
            return
        query_support = None
        if args.benchmark == "renal":
            a, y, b, _, query_support = renal_training_inputs(args)
            strategy = "study"
        elif args.benchmark == "v12":
            source = V12Inputs.open(args.release, args.scope, args.target_map)
            path, rows, targets = source.panel(args.panel)
            train, held = source.fit_role(rows, args.outer)
            a, b = source.profile(args.panel, rows[train], targets), source.profile(args.panel, rows[held], targets)
            disjoint(a, b)
            y, strategy = selected_assay(path, train, targets), "donor"
        else:
            a, y = read_packet(args.fit, fitting=True)
            b, strategy = read_packet(args.query, fitting=False), args.strategy
        predictions, info = fit_models(
            a, y, b, weights=args.weights, registry=registry, mapping=mapping, unit=args.rna_unit,
            mode=args.mode, config=config, strategy=strategy, seeds=args.seeds, device=device,
            precision=precision, pathways=pathways,
        )
    if query_support is not None:
        for matrix in predictions.values():
            matrix[:, ~query_support] = np.nan
    seal(args.out, b, predictions, info | {
        "git_sha": source_sha(), "seed": list(args.seeds), "query_outcomes_read": 0,
        "gpu_model": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "wall_seconds": perf_counter() - started,
    })


if __name__ == "__main__":
    main()
