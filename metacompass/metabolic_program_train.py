"""Train ProgramHub and OmniPLE on matching donor and target schedules."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import time

import numpy as np
import torch
from torch.nn import functional as F

from data_pipeline.download import file_digest
from metacompass.metabolic_formal_baselines import score
from metacompass.metabolic_formal_residual import choose_ridge, linear_paths
from metacompass.metabolic_program_data import (
    DESCRIPTOR_DIM, FAMILY, GROUP, METABOLIC, ProgramData, Tape,
    p0_rows, stable_seed, target_scale,
)
from metacompass.v71_data import json_write
from metacompass.v71_train import atomic_save
from metacompass.v8_train import autocast, selection_scores, sync
from models.metabolic_omniple import OmniPLE
from models.metabolic_programhub import ProgramHub
from models.metabolic_raw_capacity import RawCapacity


@dataclass(frozen=True)
class Settings:
    width: int = 96
    gene_width: int = 32
    heads: int = 4
    layers: int = 3
    expert_layers: int = 2
    expert_ratio: int = 2
    registers: int = 4
    rank: int = 16
    dropout: float = .1
    batch: int = 16
    targets: int = 128
    nmf_components: int = 32
    learning_rate: float = .0003
    head_rate: float = .001
    warmup: float = .05
    weight_decay: float = .01
    ranking_weight: float = .15
    skip_dropout: float = 0.
    target_identity: bool = True
    ablation: str = "none"


def source_receipt():
    paths = ("metacompass/metabolic_program_data.py", "metacompass/metabolic_program_train.py",
             "metacompass/metabolic_formal_baselines.py", "metacompass/metabolic_formal_residual.py",
             "metacompass/v8_train.py", "metacompass/v6_baselines.py",
             "models/metabolic_programhub.py", "models/metabolic_omniple.py",
             "models/metabolic_raw_capacity.py")
    root = Path(__file__).resolve().parent.parent
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root,
                                         stderr=subprocess.DEVNULL, text=True).strip()
    except subprocess.CalledProcessError:
        commit = os.environ.get("METACOMPASS_BASE_SHA")
    return {"base_commit": commit, "file_sha256": {p: file_digest(root / p) for p in paths}}


def build_model(data, settings, architecture, regime, device):
    if not isinstance(settings.expert_ratio, int) or settings.expert_ratio < 1:
        raise ValueError("Expert FFN expansion must be a positive integer")
    groups = ("met",) if regime == "met" else ("met", "protein", "rppa", "drug_dependency")
    trunk = (OmniPLE(width=settings.width, heads=settings.heads, layers=settings.expert_layers,
                     private_ffn_ratio=settings.expert_ratio, dropout=settings.dropout, active_groups=groups)
             if architecture == "omniple" else None)
    model = ProgramHub(data.torch_members(device), torch.as_tensor(data.mean, device=device),
                      torch.as_tensor(data.std, device=device), DESCRIPTOR_DIM, width=settings.width,
                      gene_width=settings.gene_width, heads=settings.heads, layers=settings.layers,
                      registers=settings.registers, rank=settings.rank, dropout=settings.dropout,
                      panels=data.n_panels, targets=data.count_anonymous if settings.target_identity else 0,
                      trunk=trunk, target_identity=settings.target_identity,
                      ablation="none" if settings.ablation=="raw-only" else settings.ablation)
    if settings.ablation=="raw-only":
        model=RawCapacity(model.fit_mean,model.fit_std,DESCRIPTOR_DIM,settings.rank,
                          sum(p.numel() for p in model.parameters()),data.n_panels,
                          data.count_anonymous,settings.dropout)
    return model.to(device)


def apply_skip_dropout(model, probability):
    if not 0 <= probability < 1:
        raise ValueError("Continuous RNA skip dropout must be in [0, 1)")
    if not probability:
        return

    def drop_sample_skip(branch, inputs, output):
        if not branch.training:
            return output
        retained = torch.rand((len(output), 1), device=output.device) >= probability
        return output * retained.to(output.dtype) / (1. - probability)

    model.global_skip.register_forward_hook(drop_sample_skip)


def masked_objective(prediction, truth, weights, rank_weight, rank_prediction=None, rank_truth=None):
    prediction = prediction.float()
    valid = torch.isfinite(truth)
    safe = torch.where(valid, truth, 0.)
    weighted = weights[:, None] * valid
    denom = weighted.sum(0)
    point = F.huber_loss(prediction, safe, reduction="none")
    point = (point * weighted).sum(0) / denom.clamp_min(1e-6)
    point = point.sum() / (denom > 0).sum().clamp_min(1)
    ranking = point.new_zeros(())
    rank_targets = point.new_zeros(())
    if rank_weight and len(truth) >= 4:
        ranked = prediction if rank_prediction is None else rank_prediction.float()
        rank_values = safe if rank_truth is None else torch.where(valid, rank_truth, 0.)
        i, j = torch.triu_indices(len(truth), len(truth), offset=1, device=truth.device)
        outcome = rank_values[i] - rank_values[j]
        ok = valid[i] & valid[j] & (outcome != 0.) & (valid.sum(0) >= 4)
        pair_loss = F.softplus(-outcome.sign() * (ranked[i] - ranked[j]))
        count = ok.sum(0)
        ranking = ((pair_loss * ok).sum(0) / count.clamp_min(1)).sum() / (count > 0).sum().clamp_min(1)
        rank_targets = (count > 0).sum()
    return point + rank_weight * ranking, point.detach(), rank_targets.detach()


def batch_mask(data, observed, seed, step, mask_mode, target_budget):
    rng = np.random.default_rng(stable_seed("rna-mask", seed, step))
    if mask_mode == "program":
        program = rng.integers(data.edges.shape[0])
        masked = data.edges[program].indices
        if not (len(masked) and observed[:, masked].any()):
            masked = rng.choice(observed.shape[1], max(1, observed.shape[1] // 8), replace=False)
    else:
        masked = rng.choice(observed.shape[1], max(1, observed.shape[1] // 8), replace=False)
    effective = masked[observed[:, masked].any(0)]
    chosen = np.sort(rng.choice(effective, min(target_budget, len(effective)), replace=False))
    hidden = np.zeros(observed.shape, bool)
    hidden[:, masked] = observed[:, masked]
    return hidden, chosen


def p0_loss(model, data, rows, settings, device, seed, step, mask_mode):
    raw = data.x[rows]
    present = np.isfinite(raw)
    hidden, targets = batch_mask(data, present, seed, step, mask_mode, settings.targets)
    if not len(targets):
        return None
    x, valid = data.rna(rows, device)
    observed = hidden[:, targets]
    truth = np.where(observed, ((raw[:, targets] - data.mean[targets]) / data.std[targets]).clip(-8., 8.),
                     np.nan)
    with autocast(device):
        output = model.reconstruct(x, valid, torch.as_tensor(targets, device=device),
                                   hidden=torch.as_tensor(hidden, device=device))
    objective, point, _ = masked_objective(output, torch.as_tensor(truth, device=device),
                                            torch.ones(len(x), device=device), 0.)
    actual_mask = np.flatnonzero(hidden.any(0))
    return objective, point, int(observed.sum()), actual_mask, targets


def predict_batch(model, data, panel, positions, targets, device):
    x, seen = data.rna(panel.rows[positions], device)
    with autocast(device):
        return model(x, seen, **data.targets(panel, targets, device), group=GROUP[panel.task])


def predict_panel(model, data, panel, rows, columns, settings, device, key):
    values = []
    for part in np.array_split(rows, max(1, math.ceil(len(rows)/settings.batch))):
        if not len(part):
            break
        x, seen = data.rna(panel.rows[part], device)
        with autocast(device):
            state = model.encode(x, seen, group=GROUP[panel.task])
            chunks = [model.decode(state, **data.targets(panel, cols, device))[key].float().cpu().numpy()
                      for cols in np.array_split(columns, max(1, math.ceil(len(columns)/settings.targets)))]
        values.append(np.concatenate(chunks, axis=1))
    return np.concatenate(values) if values else np.empty((0, len(columns)), dtype=np.float32)


def cohort_axis(panel, rows, cols):
    raw = panel.y[np.ix_(rows, cols)]
    return np.isfinite(raw).sum(0) >= 8


def anchor_outputs(data, panel, fit, query, cols):
    x = data.x[panel.rows[fit]]
    donors = data.donor[panel.rows[fit]]
    raw = panel.raw[np.ix_(fit, cols)]
    view, penalty = choose_ridge(x, raw, donors, panel.inherited)[0]
    center, spread = target_scale(raw, panel.inherited)
    y = (raw - center) / spread
    if panel.inherited:
        y = y.clip(-8., 8.)
    estimate = linear_paths(x, data.x[panel.rows[query]], y, donors, view, (penalty,))[penalty]
    return estimate, center, spread, [view, penalty]


def final_anchor_rows(panel):
    return np.sort(np.r_[panel.fit, panel.calibration, panel.encoder_dev])


def anchors(data, panels):
    external, calibration = {}, {}
    for panel in panels:
        columns = panel.probes
        fit = final_anchor_rows(panel)
        query = np.r_[panel.monitor, panel.historical]
        pred, center, spread, setting = anchor_outputs(data, panel, fit, query, columns)
        external[panel.label] = pred, center, spread, setting
        if data.arm != "full":
            oof, c, s, option = anchor_outputs(data, panel, panel.fit, panel.calibration, columns)
            if not np.allclose(c, panel.centers[columns], rtol=1e-6) or not np.allclose(
                    s, panel.spreads[columns], rtol=1e-6):
                raise ValueError("Cross-fit anchor and residual truth use differing assay scales")
            calibration[panel.label] = oof, option
    return external, calibration


@torch.inference_mode()
def evaluate(model, data, settings, device, mode, directory, step, split, external=None, regime="multi"):
    model.eval()
    output = {}
    endpoints = defaultdict(list)
    dest = directory / "predictions" / split
    dest.mkdir(parents=True, exist_ok=True)
    for label, panel in data.assays.items():
        rows = getattr(panel, split)
        if not len(rows) or not len(panel.probes) or (
                (mode == "residual" or regime == "met") and panel.task not in METABOLIC):
            continue
        columns = panel.probes
        predicted = predict_panel(model, data, panel, rows, columns, settings, device, mode)
        truth = panel.y[np.ix_(rows, columns)]
        center, spread = panel.centers[columns], panel.spreads[columns]
        reference = None
        if mode == "residual":
            anchor, center, spread, _ = external[label]
            reference = anchor[:len(panel.monitor)] if split == "monitor" else anchor[len(panel.monitor):]
            predicted = reference + predicted * panel.spreads[columns] / spread
            truth = (panel.raw[np.ix_(rows, columns)] - center) / spread
            if panel.inherited:
                truth = truth.clip(-8., 8.)
        supported = np.isfinite(predicted).all(axis=0) & cohort_axis(panel, rows, columns)
        estimates = score(truth[:, supported], predicted[:, supported], panel.identity[supported])[0]
        output[label] = estimates | {"task": panel.task, "donors": len(set(data.donor[panel.rows[rows]])),
                                      "common_target_support": int(supported.sum())}
        if estimates["rho"] is not None and (panel.task not in METABOLIC or
                                             label in data.contract["metabolism_development_panels"]):
            endpoints[panel.task].append(estimates["rho"])
        save = dest / f"{step:06d}-{label}.npz"
        staging = save.with_suffix(".tmp.npz")
        arrays = dict(donor=data.donor[panel.rows[rows]], profile_row=panel.rows[rows], target=columns,
                      identity=panel.identity, truth=truth, predicted=predicted, supported=supported,
                      target_center=center, target_spread=spread, truth_clip=np.asarray(panel.inherited))
        if reference is not None:
            arrays["ridge"] = reference
        np.savez_compressed(staging, **arrays)
        staging.replace(save)
    return {"panels": output, "selection": selection_scores({k: float(np.mean(v)) for k, v in endpoints.items()})}


def calibration_panels(data, references):
    candidates = []
    for label in data.contract["metabolism_development_panels"]:
        panel = data.assays[label]
        reference, _ = references[label]
        labels = panel.y[np.ix_(panel.calibration, panel.probes)]
        feasible = np.isfinite(reference) & np.isfinite(labels)
        positions = np.flatnonzero(feasible.any(1))
        donors = data.donor[panel.rows[panel.calibration[positions]]]
        groups = [positions[donors == d] for d in np.unique(donors)]
        if len(groups) >= 4:
            candidates.append((panel, reference, groups))
    if not candidates:
        raise ValueError("No assay has four calibration donors with usable residual labels")
    return candidates


def calibration_batch(candidates, seed, step, settings):
    sweep, idx = divmod(step, len(candidates))
    panel, reference, groups = candidates[idx]
    ids = p0_rows(np.arange(len(groups)), stable_seed(seed, panel.label), sweep, settings.batch)
    rows = np.array([groups[i][(sweep // math.ceil(len(groups)/settings.batch)) % len(groups[i])] for i in ids])
    probes = panel.probes
    positions = panel.calibration[rows]
    usable = np.isfinite(reference[rows]).all(0) & np.isfinite(panel.y[np.ix_(positions, probes)]).any(0)
    cols = np.flatnonzero(usable)
    rng = np.random.default_rng(stable_seed("calibration-cols", seed, step))
    target = np.sort(rng.choice(cols, min(settings.targets, len(cols)), replace=False))
    return panel, positions, probes[target], reference[np.ix_(rows, target)]


def optimizer_for(model, settings, stage, fine_tune):
    if stage == "fine-tune":
        model.requires_grad_(False)
        model.residual_heads.requires_grad_(True)
        if fine_tune == "last":
            model.trunk.layers[-1].requires_grad_(True)
    core, heads = [], []
    for name, p in model.named_parameters():
        if p.requires_grad:
            (core if name.startswith(("trunk.", "gene", "program", "rna.")) else heads).append(p)
    lr = settings.learning_rate / (10 if stage == "fine-tune" else 1)
    groups = [{"params": p, "lr": rate} for p, rate in ((core, lr), (heads, settings.head_rate)) if p]
    return torch.optim.AdamW(groups, weight_decay=settings.weight_decay)


def schedule_for(optimizer, planned, fraction):
    ramp = max(1, int(planned * fraction))
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: min(1., (step + 1) / ramp)
        if step < ramp else .1 + .9 * .5 * (1. + math.cos(math.pi * (step-ramp) / max(1, planned-ramp))))


def selected_updates(model):
    return {name: {"parameters": p.numel(),
                   "gradient_rms": float(p.grad.float().square().mean().sqrt().item())}
            for name, p in model.named_parameters() if p.grad is not None}


def training_stats():
    return {"observed_labels": Counter(), "profiles": Counter(), "gradient_updates": Counter(),
            "donors": defaultdict(set), "targets": defaultdict(Counter), "best": None}


def write_stats(state):
    exposure = {}
    for key, count in state["observed_labels"].items():
        target_count = list(state["targets"][key].values())
        exposure[key] = {"labels": count, "profiles": state["profiles"][key], "donors": len(state["donors"][key]),
                         "targets": len(target_count), "target_exposure_quantiles": (
                             np.quantile(target_count, [0., .1, .5, .9, 1.]).tolist() if target_count else [])}
    return exposure


def tape_record(stage, counter, rows, targets, n, panel=None, masked=None):
    record = {"stage": stage, "step": counter, "profile_rows": rows.tolist(),
              "targets": targets.tolist(), "observed_labels": n}
    if panel is not None:
        record["panel"] = panel.label
        record["family"] = panel.task
    if masked is not None:
        record["masked_genes"] = masked.tolist()
    return record


def run_sanity(model, data, settings, device, out):
    sanity_path = out / "small-batch-sanity.json"
    if sanity_path.exists():
        return
    panel = max(data.by_task["abundance"], key=lambda p: len(p.fit))
    rows = panel.fit[:min(8, len(panel.fit))]
    probes = panel.eligible[np.isfinite(panel.y[np.ix_(rows, panel.eligible)]).sum(0) >= 4][:16]
    if not len(probes):
        raise ValueError("No observed labels for small-batch test")
    truth = torch.as_tensor(panel.y[np.ix_(rows, probes)], device=device)
    weights = torch.ones(len(rows), device=device)
    state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    opt = torch.optim.AdamW(model.parameters(), lr=.001)
    model.eval()  # isolate optimizer capacity from dropout in the sanity fit
    losses = []
    try:
        for _ in range(100):
            opt.zero_grad(set_to_none=True)
            predicted = predict_batch(model, data, panel, rows, probes, device)["absolute"]
            objective, point, _ = masked_objective(predicted, truth, weights, 0.)
            objective.backward()
            opt.step()
            losses.append(float(point))
        if not np.isfinite(losses).all() or losses[-1] >= .80 * losses[0]:
            raise RuntimeError("Small-batch overfit test failed")
        json_write(sanity_path, {"panel": panel.label, "observations": int(torch.isfinite(truth).sum()),
                                 "objective": "Huber", "losses": losses})
    finally:
        model.load_state_dict(state)
        model.train()


def donor_digest(data):
    return hashlib.sha256("\n".join(sorted(set(data.donor[data.support]))).encode()).hexdigest()


@torch.inference_mode()
def encoder_validation_loss(model, data, settings, device):
    model.eval()
    losses = defaultdict(list)
    for name in data.contract["metabolism_development_panels"]:
        panel = data.assays[name]
        if not len(panel.encoder_dev):
            continue
        truth = panel.y[np.ix_(panel.encoder_dev,panel.probes)]
        valid = np.isfinite(truth)
        if not valid.any():
            continue
        pred = predict_panel(model,data,panel,panel.encoder_dev,panel.probes,settings,device,"absolute")
        error = np.abs(truth[valid]-pred[valid])
        losses[panel.task].append(float(np.where(error<1,.5*error**2,error-.5).mean()))
    model.train()
    if not losses:
        raise ValueError("No measured targets on the encoder internal validation set")
    return {key:float(np.mean(values)) for key,values in losses.items()}


def encoder_selection_score(loss):
    weights = {"abundance": .7, "lipid": .3}
    return -sum(weights[k]*value for k,value in loss.items()) / sum(weights[k] for k in loss)


def run(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    settings = Settings(**json.loads(args.model_config.read_text()))
    started = time.monotonic()
    nested = tuple(args.nested) if args.nested is not None else None
    if nested is not None and (args.report_historical or args.stage == "fine-tune" or not args.fixed_checkpoint):
        raise ValueError("Nested encoder jobs use fixed checkpoints and a separate residual evaluator")
    data = ProgramData(args.release, args.scope, args.gem, args.arm, settings.nmf_components, nested=nested,
                       encoder_validation=args.encoder_validation)
    model = build_model(data, settings, args.architecture, args.regime, device)
    stage = args.stage
    if stage == "posttrain":
        apply_skip_dropout(model, settings.skip_dropout)
    if stage == "fine-tune" and args.arm == "full":
        raise ValueError("Ridge-anchored fine-tuning requires a support/calibration arm")
    if args.init:
        prior = torch.load(args.init, map_location=device, weights_only=False)
        if prior["contract"]["data"] != data.input_sha or prior["contract"]["arm"] != args.arm:
            raise ValueError("Initialization belongs to another donor assignment or assay set")
        if prior["contract"]["arch"] != args.architecture:
            raise ValueError("Initialization belongs to another architecture")
        if prior["contract"].get("nested") != nested or prior["contract"]["fit_donor_sha256"] != donor_digest(data):
            raise ValueError("Initialization donor membership differs")
        model.load_state_dict(prior["model"])
    external, calibration = ({}, {}) if stage != "fine-tune" else anchors(
        data, [p for p in data.assays.values() if p.task in METABOLIC])
    calibration_data = calibration_panels(data, calibration) if stage == "fine-tune" else None
    source = source_receipt()
    membership = hashlib.sha256(data.edges.indices.tobytes() + data.edges.indptr.tobytes()
                                + data.edges.data.tobytes()).hexdigest()
    contract = {"data": data.input_sha, "sources": source, "settings": asdict(settings),
                "arch": args.architecture, "regime": args.regime, "stage": stage, "seed": args.seed,
                "tape_seed": args.tape_seed,
                "budget": args.schedule_updates, "eval_every": args.eval_every, "arm": args.arm,
                "mask_mode": args.mask_mode, "fine_tune": args.fine_tune, "program_sha256": membership,
                "programs": int(data.edges.shape[0]), "program_edges": int(data.edges.nnz),
                "fit_donor_sha256": donor_digest(data), "nested": nested, "fixed_checkpoint": args.fixed_checkpoint,
                "encoder_validation": args.encoder_validation,
                "encoder_validation_donors": len(set(data.donor[data.encoder_dev])),
                "monitor_donors": len(set(data.donor[data.monitor])),
                "init": file_digest(args.init) if args.init else None}
    json_write(out / "configuration.json", contract)
    dtype = torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor()
    pcount = Counter()
    for name, tensor in model.named_parameters():
        pcount[name.split(".")[0]] += tensor.numel()
    environment = {"torch": str(torch.__version__), "numpy": np.__version__,
                   "device": dtype, "precision": ("bf16" if device.type == "cuda"
                                                  and torch.cuda.is_bf16_supported() else "fp32"),
                   "slurm_job": os.environ.get("SLURM_JOB_ID"), "parameters": dict(pcount),
                   "total_parameters": sum(pcount.values()), "data_setup_seconds": time.monotonic() - started}
    if args.sanity:
        run_sanity(model, data, settings, device, out)
    opt = optimizer_for(model, settings, stage, args.fine_tune)
    sched = schedule_for(opt, args.schedule_updates, settings.warmup)
    environment["trainable_parameters"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    tape = Tape(data, settings.batch, settings.targets, args.regime, args.tape_seed)
    checkpoint = out / "state.pt"
    history, start, phase_seconds, tape_bytes = [], 0, 0., 0
    stats = training_stats()
    if checkpoint.exists():
        old = torch.load(checkpoint, map_location=device, weights_only=False)
        if old["contract"] != contract:
            raise ValueError("Checkpoint and configuration differ")
        model.load_state_dict(old["model"])
        opt.load_state_dict(old["optimizer"])
        sched.load_state_dict(old["scheduler"])
        torch.set_rng_state(old["rng"].cpu())
        if device.type == "cuda":
            torch.cuda.set_rng_state(old["device_rng"].cpu(), device=device)
        start, history, stats = old["step"], old["history"], old["state"]
        phase_seconds, tape_bytes = old["phase_seconds"], old["tape_bytes"]
    if args.updates <= start and not args.report_historical:
        return
    model.train()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    stage_start = time.monotonic()
    window = Counter()
    epochs = {}
    with (out / "sampling.jsonl").open("a+b") as trace:
        trace.seek(0, os.SEEK_END)
        if trace.tell() < tape_bytes:
            raise ValueError("Saved sample tape is shorter than checkpoint")
        trace.truncate(tape_bytes)
        for step in range(start, args.updates):
            stamp = time.monotonic()
            opt.zero_grad(set_to_none=True)
            if stage == "pretrain":
                rows = p0_rows(data.rows, args.tape_seed, step, settings.batch)
                items = p0_loss(model, data, rows, settings, device, args.tape_seed, step, args.mask_mode)
                if items is None:
                    raise ValueError("Pretraining batch lacks any masked observed value")
                objective, point, n, masked, columns = items
                key, rank_targets = "rna", 0
                record = tape_record(stage, step, rows, columns, n, masked=masked)
                observed_per_target = np.sum(np.isfinite(data.x[np.ix_(rows, columns)]), axis=0)
            else:
                if stage == "fine-tune":
                    panel, positions, columns, base = calibration_batch(calibration_data, args.tape_seed, step, settings)
                else:
                    panel, positions, columns = tape.get(step)
                    base = None
                rows, key = panel.rows[positions], panel.task
                values = panel.y[np.ix_(positions, columns)]
                observed_per_target = np.isfinite(values).sum(0)
                n = int(observed_per_target.sum())
                if not n:
                    raise ValueError("Deterministic sampling produced no measured target")
                predicted = predict_batch(model, data, panel, positions, columns, device)
                truth = torch.as_tensor(values, device=device)
                # Each sampled row comes from a distinct donor in the batch.
                weights = torch.ones(len(rows), device=device)
                ranking = settings.ranking_weight if key in METABOLIC or key == "dependency" else 0.
                if base is None:
                    objective, point, rank_targets = masked_objective(predicted["absolute"], truth, weights, ranking)
                else:
                    anchor = torch.as_tensor(base, device=device)
                    delta = predicted["residual"]
                    objective, point, rank_targets = masked_objective(
                        delta, truth-anchor, weights, ranking, anchor+delta, truth)
                record = tape_record(stage, step, rows, columns, n, panel=panel)
                epochs.setdefault(panel.label, set()).update(data.donor[rows])
            if not torch.isfinite(objective):
                raise FloatingPointError("Nonfinite training objective")
            objective.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            if step == start:
                grads = selected_updates(model)
                json_write(out / f"gradients-{step+1:06d}.json",
                           {"objective": float(objective.detach()), "modules": grads})
            opt.step()
            sched.step()
            stats["observed_labels"][key] += n
            stats["profiles"][key] += len(rows)
            stats["gradient_updates"][key] += 1
            stats["donors"][key].update(data.donor[rows].tolist())
            stats["targets"][key].update({(record.get("panel"), int(c)): int(nobs)
                                          for c, nobs in zip(columns, observed_per_target, strict=True)})
            trace.write((json.dumps(record) + "\n").encode())
            sync(device)
            window["seconds"] += time.monotonic() - stamp
            window["profiles"] += len(rows)
            window["point"] += float(point)
            window["rank_targets"] += int(rank_targets)
            window["updates"] += 1
            if step + 1 == start + 20:
                window.clear()
            if step + 1 == start + 120:
                json_write(out / f"profile-{step+1:06d}.json", dict(window) | {
                    "profiles_per_second": window["profiles"] / window["seconds"],
                    "peak_cuda_allocated": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None})
            if (step+1) % args.eval_every and step+1 != args.updates:
                continue
            mark = time.monotonic()
            monitored = {}
            if args.encoder_validation and stage=="posttrain":
                loss = encoder_validation_loss(model,data,settings,device)
                objective_score = encoder_selection_score(loss)
                monitored = {"encoder_internal_huber":loss, "encoder_selection_endpoints":sorted(loss)}
            elif args.fixed_checkpoint:
                objective_score = step + 1
            elif stage != "pretrain":
                mode = "residual" if stage == "fine-tune" else "absolute"
                monitored = evaluate(model, data, settings, device, mode, out, step+1, "monitor",
                                     external, args.regime)
                objective_score = monitored["selection"]["metabolism"]
            else:
                model.eval()
                with torch.no_grad():
                    groups = np.flatnonzero(data.monitor)
                    measured = [p0_loss(model, data, part, settings, device,
                                        args.tape_seed, 20_000_000+i, args.mask_mode)
                                for i, part in enumerate(np.array_split(groups[:settings.batch*16], 16)) if len(part)]
                mean_loss = float(np.mean([float(value[1]) for value in measured if value is not None]))
                monitored = {"rna_huber": mean_loss, "observed_masked_values": sum(v[2] for v in measured if v)}
                objective_score = -mean_loss
            model.train()
            if objective_score is not None and (stats["best"] is None or objective_score > stats["best"][0]):
                stats["best"] = (objective_score, step+1)
            history.append({"step": step+1, "train_huber": window["point"] / max(window["updates"], 1),
                            "rank_targets_per_update": window["rank_targets"] / max(window["updates"], 1),
                            "measured_profiles_per_second": window["profiles"] / max(window["seconds"], 1e-8),
                            "seconds_cumulative": phase_seconds+time.monotonic()-stage_start,
                            "seconds_validation": time.monotonic()-mark, "exposure": write_stats(stats),
                            "peak_cuda_allocated": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
                            "monitor": monitored})
            print(json.dumps({"stage": stage, "step": step+1, "train_huber": history[-1]["train_huber"],
                              "monitor": monitored.get("selection", monitored), "best": stats["best"]}), flush=True)
            trace.flush()
            os.fsync(trace.fileno())
            saved = {"contract": contract, "model": model.state_dict(),
                     "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                     "rng": torch.get_rng_state(), "step": step+1, "state": stats, "history": history,
                     "tape_bytes": trace.tell(), "phase_seconds": history[-1]["seconds_cumulative"],
                     "device_rng": torch.cuda.get_rng_state(device=device) if device.type == "cuda" else None}
            atomic_save(saved, checkpoint)
            if stats["best"] and stats["best"][1] == step+1:
                atomic_save({k: saved[k] for k in ("contract", "model", "step")}, out / "best.pt")
            json_write(out / "learning.json", {"environment": environment, "best": stats["best"], "history": history})
            window.clear()
            if args.encoder_validation and stage=="posttrain" and len(history)>=5 and step+1>=1200:
                values = [encoder_selection_score(h["monitor"]["encoder_internal_huber"]) for h in history]
                if max(values[-4:]) <= max(values[:-4]) + .002:
                    json_write(out/"early-stop.json",{"reason":"internal validation Huber plateau",
                               "stop_step":step+1,"best_step":stats["best"][1]})
                    break
    if args.report_historical and stage != "pretrain":
        mode = "residual" if stage == "fine-tune" else "absolute"
        best = torch.load(out / "best.pt", map_location=device, weights_only=False)
        model.load_state_dict(best["model"])
        held = evaluate(model, data, settings, device, mode, out, best["step"], "historical",
                        external, args.regime)
        json_write(out / "historical_development.json", held)


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pretrain", "posttrain", "fine-tune"))
    for name in ("release", "scope", "gem", "model-config", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--architecture", choices=("programhub", "omniple"), required=True)
    parser.add_argument("--regime", choices=("met", "multi"), required=True)
    parser.add_argument("--arm", choices=("full", "0", "1", "2"), default="full")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=3019)
    parser.add_argument("--tape-seed", type=int, default=3019)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--updates", type=int, required=True)
    parser.add_argument("--schedule-updates", type=int, required=True)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--init", type=Path)
    parser.add_argument("--sanity", action="store_true")
    parser.add_argument("--nested", type=int, nargs=4, metavar=("OUTER", "ARMS", "ARM", "PARTITION_SEED"))
    parser.add_argument("--fixed-checkpoint", action="store_true")
    parser.add_argument("--encoder-validation", action="store_true")
    parser.add_argument("--report-historical", action="store_true")
    parser.add_argument("--mask-mode", choices=("program", "random"), default="program")
    parser.add_argument("--fine-tune", choices=("frozen", "last"), default="frozen")
    args = parser.parse_args()
    if not 0 < args.updates <= args.schedule_updates or args.eval_every < 1:
        parser.error("Expected positive update counts within the fixed schedule")
    if args.arm == "2" and args.nested is None:
        parser.error("Arm 2 requires a three-arm nested split")
    if args.nested is not None and (args.arm != str(args.nested[2]) or args.nested[2] not in range(args.nested[1])):
        parser.error("--arm must match the nested split arm")
    run(args)


if __name__ == "__main__":
    cli()
