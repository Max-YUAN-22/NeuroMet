"""Donor-disjoint v7.1 calibration, metabolic post-training, and frozen transfer."""
import argparse
from contextlib import nullcontext
from dataclasses import dataclass, asdict
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy.sparse import csr_matrix
from scipy.stats import rankdata
import torch
from torch.nn import functional as F

from data_pipeline.download import file_digest
from metacompass.v71_data import json_write, rna_contract
from metacompass.v71_network import load_graph
from models.metabolic_v71 import CONFIGURATIONS, MetabolicV71


def atomic_save(value, path):
    path = Path(path)
    staging = path.with_suffix(".tmp")
    torch.save(value, staging)
    staging.replace(path)


def scale_fit(y):
    observed = np.isfinite(y)
    count = observed.sum(0).clip(1)
    filled = np.where(observed, y, 0.)
    center = filled.sum(0, dtype=np.float64) / count
    spread = (np.where(observed, (filled-center)**2, 0.).sum(0) / count)**.5
    return center.astype(np.float32), np.where(spread > 1e-5, spread, 1.).astype(np.float32)


def correlation(y, p, selected=None, minimum=8):
    if selected is not None:
        y, p = y[:, selected], p[:, selected]
    valid = np.isfinite(y) & np.isfinite(p)
    keep = valid.sum(0) >= minimum
    if not keep.any():
        return {"rho": None, "targets": 0, "observations": 0}
    y, p, valid = y[:, keep], p[:, keep], valid[:, keep]
    yr = rankdata(np.where(valid, y, np.nan), axis=0, nan_policy="omit")
    pr = rankdata(np.where(valid, p, np.nan), axis=0, nan_policy="omit")
    yr = np.where(valid, yr-np.nanmean(yr, axis=0), 0.)
    pr = np.where(valid, pr-np.nanmean(pr, axis=0), 0.)
    denominator = (np.square(yr).sum(0)*np.square(pr).sum(0))**.5
    # A constant predictor contributes zero correlation to the identical panel.
    rho = np.divide((yr*pr).sum(0), denominator, out=np.zeros_like(denominator), where=denominator > 0)
    return {"rho": float(rho.mean()), "targets": len(rho), "observations": int(valid.sum())}


@dataclass
class Panel:
    name: str
    task: str
    row: np.ndarray
    targets: np.ndarray
    fit: np.ndarray
    query: np.ndarray
    domain: int


class Dataset:
    def __init__(self, directory, cache, raw_only=False, stage_c=False):
        self.root = Path(directory)
        self.receipt = json.loads((self.root / "manifest.json").read_text())
        self.digest = file_digest(self.root / "manifest.json")
        self.x = np.load(self.root / "gem.npy", mmap_mode="r")
        self.hidden = None
        if not raw_only:
            cache = Path(cache)
            contract = json.loads((cache / "contract.json").read_text())
            self.hidden = np.load(cache / "context.npy", mmap_mode="r")
            done = np.load(cache / "done.npy")
            expected = (len(self.x), len(self.receipt["genes"]), 256)
            matched = contract.get("rna") == rna_contract(self.receipt) or contract.get("manifest") == self.digest
            if (not matched or self.hidden.shape != expected
                    or contract["shape"] != list(expected) or done.shape != (len(self.x),) or not done.all()):
                raise ValueError("Frozen-context cache is incomplete or belongs to a different input")
            self.cache_contract = contract
        else:
            self.cache_contract = None
        for name in ("gem.npy", "split.npz"):
            if file_digest(self.root / name) != self.receipt["sha256"][name]:
                raise ValueError(f"Prepared input checksum mismatch for {name}")
        with np.load(self.root / "split.npz", allow_pickle=False) as split:
            self.held = split["held"]
            self.donors = split["donor"]
        if set(self.donors[self.held]).intersection(self.donors[~self.held]):
            raise ValueError("A donor occurred in both folds")
        abundance = sorted(k for k in self.receipt["sources"] if k.endswith("__abundance"))
        self.domains = {key: i for i, key in enumerate(abundance)}
        self.panels = {}
        for name, entry in self.receipt["sources"].items():
            task = entry["task"]
            if task == "transfer" and not stage_c:
                continue
            path = self.root / f"{name}.npz"
            if file_digest(path) != self.receipt["sha256"][path.name]:
                raise ValueError(f"Prepared label checksum mismatch for {name}")
            with np.load(path, allow_pickle=False) as values:
                row, y = values["rows"], values["targets"]
            fit = np.flatnonzero(~self.held[row])
            query = np.flatnonzero(self.held[row])
            if task != "transfer":
                location, scale = scale_fit(y[fit])
                y = np.clip((y-location)/scale, -8., 8.)
            self.panels[name] = Panel(name, task, row, y, fit, query, self.domains.get(name, -1))
        dep = next(p for p in self.panels.values() if p.task == "dependency")
        seed = self.receipt["seed"]
        genes = self.receipt["genes"]
        self.dependency_transfer = np.array(
            [hashlib.sha256(f"v71-new-dependency/{seed}/{gene}".encode()).digest()[0] < 25 for gene in genes]
        ) & (np.isfinite(dep.targets[dep.fit]).sum(0) >= 24)
        self.task_indices = {
            "dependency": np.flatnonzero(np.isfinite(dep.targets[dep.fit]).any(0) & ~self.dependency_transfer),
            "protein": np.flatnonzero(np.logical_or.reduce([
                np.isfinite(p.targets[p.fit]).any(0) for p in self.panels.values() if p.task == "protein"
            ])),
        }
        self.status = np.array([self.receipt["assay_status"][key] for key in self.receipt["assay_keys"]])
        self.norm = None

    def fit_normalizer(self):
        fit_rows = np.unique(np.concatenate([p.row[p.fit] for p in self.panels.values() if p.task != "transfer"]))
        location, scale = scale_fit(self.x[fit_rows])
        center = np.zeros(self.x.shape[1], dtype=np.float32)
        if self.hidden is not None:
            numer = np.zeros(self.hidden.shape[1:], np.float64)
            denom = np.zeros(self.hidden.shape[1], np.int64)
            for group in np.array_split(fit_rows, math.ceil(len(fit_rows)/24)):
                h = self.hidden[group].astype(np.float32)
                if not np.isfinite(h).all():
                    raise ValueError("Nonfinite frozen contexts in the fitting rows")
                numer += h.sum(0, dtype=np.float64)
                denom += np.any(h != 0, axis=-1).sum(0)
            center = (numer / denom.clip(1)[:, None]).astype(np.float32)
        return {"raw_location": location, "raw_scale": scale, "hidden_location": center}

    def inputs(self, rows, device):
        if self.norm is None:
            raise RuntimeError("Assign a fitting-only normalizer before reading inputs")
        raw = self.x[rows]
        seen = np.isfinite(raw)
        expression = (raw-self.norm["raw_location"])/self.norm["raw_scale"]
        expression = np.where(seen, expression, 0.).clip(-6., 6.)
        context = None
        if self.hidden is not None:
            h = self.hidden[rows].astype(np.float32)
            if not np.isfinite(h).all():
                raise ValueError("Nonfinite frozen contexts")
            mask = np.any(h != 0, axis=-1)
            context = np.where(mask[:, :, None], h-self.norm["hidden_location"], 0.)
            context = torch.from_numpy(context).to(device)
        return torch.from_numpy(expression).to(device), torch.from_numpy(seen).to(device), context


def model_for(data, graph, name, backend):
    p = graph.physical
    if tuple(data.receipt["genes"]) != p.genes or data.receipt["physical_sha256"] != p.physical_sha256:
        raise ValueError("Data and network axes differ")
    key_index = {k: i for i, k in enumerate(data.receipt["assay_keys"])}
    species_index = {k: i for i, k in enumerate(p.species)}
    row, col, values = [], [], []
    for assay, matches in data.receipt["assay_mapping"].items():
        for species in matches:
            row.append(key_index[assay])
            col.append(species_index[species])
            values.append(1/len(matches))
    mapping = csr_matrix((np.asarray(values, np.float32), (row, col)), shape=(len(key_index), len(p.species)))
    return MetabolicV71(graph, mapping, len(data.domains), CONFIGURATIONS[name], backend)


def batch_order(panels, ordinal, batch, advances, seed):
    """Block-shuffle within sources and interleave sources by their batch counts."""
    schedule = [(p, start) for p in panels for start in range(0, len(p.fit), batch)]
    epoch, within_epoch = divmod(ordinal, len(schedule))
    epoch_seed = seed + 104729*epoch + advances
    rng = np.random.default_rng(epoch_seed)
    panel, offset = schedule[rng.permutation(len(schedule))[within_epoch]]
    order = np.random.default_rng(epoch_seed + sum(map(ord, panel.name))).permutation(panel.fit)
    return panel, order[offset:offset+batch], epoch


def loss_on_prediction(pred, y):
    mask = torch.isfinite(y)
    error = pred.float() - torch.where(mask, y, 0.)
    return F.smooth_l1_loss(error, torch.zeros_like(error), reduction="none").mul(mask).sum() / mask.sum().clamp_min(1)


def autocast(device):
    native_bf16 = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8
    return torch.autocast("cuda", dtype=torch.bfloat16) if native_bf16 else nullcontext()


def output(model, args, task, idx, domain, return_state=False):
    if task == "protein":
        gene, _, scalar = model.backbone.gene(*args)
        return model.backbone.gene.protein_prediction(gene, scalar, idx), scalar.index_select(1, idx)
    state = model.backbone(*args)
    pred = model.predict(state, task, domain=domain, targets=idx)
    return (pred, state) if return_state else pred


def counts(model):
    groups = {"gene_and_protein": model.backbone.gene, "gpr": model.backbone.gpr,
              "interaction_blocks": model.backbone.blocks, "bus": model.backbone.bus,
              "hierarchy": model.backbone.scales, "observation_heads": model.heads}
    value = {k: sum(p.numel() for p in module.parameters()) if module else 0 for k, module in groups.items()}
    value["total"] = sum(p.numel() for p in model.parameters())
    value["other_backbone"] = value["total"]-sum(v for k, v in value.items() if k != "total")
    return value


@torch.inference_mode()
def evaluate(data, model, tasks, batch, device, components=False):
    model.eval()
    metrics, track = {}, {}
    for panel in data.panels.values():
        task = panel.task
        if task not in tasks or not len(panel.query):
            continue
        idx = data.task_indices.get(task)
        index = None if idx is None else torch.as_tensor(idx, device=device)
        buffer = []
        for part in np.array_split(panel.query, math.ceil(len(panel.query)/batch)):
            domain = torch.full((len(part),), panel.domain, dtype=torch.long, device=device)
            with autocast(device):
                direct, graph = output(model, data.inputs(panel.row[part], device), task, index, domain)
            items = (direct, graph) if components else (direct,) if task == "protein" else (direct+graph,)
            buffer.append(np.stack([item.float().cpu().numpy() for item in items]))
        values = np.concatenate(buffer, axis=1)
        target = panel.targets[panel.query]
        if idx is not None:
            target = target[:, idx]
        prediction = values.sum(0) if components and task != "protein" else values[0]
        score = correlation(target, prediction)
        entry = {"overall": score}
        if task == "abundance":
            entry.update({status: correlation(target, prediction, data.status == status)
                          for status in ("mapped", "unmapped", "ambiguous")})
        if components and task != "protein":
            entry["direct"] = correlation(target, values[0])
            entry["graph"] = correlation(target, values[1]) if model.spec.blocks else None
            if task == "abundance":
                selected = data.status == "mapped"
                entry["mapped_components"] = {"direct": correlation(target, values[0], selected),
                                              "graph": correlation(target, values[1], selected) if model.spec.blocks else None}
        metrics[panel.name] = entry
        if score["rho"] is not None:
            track.setdefault(task, []).append(score["rho"])
    model.train()
    macro = {task: float(np.mean(sources)) for task, sources in track.items()}
    return {"source": metrics, "task_macro": macro,
            "selection": float(np.mean(list(macro.values()))) if macro else None}


def fit(data, model, out, cfg, device, stage, budget, tasks, resume=False):
    directory = out / stage
    directory.mkdir(parents=True, exist_ok=True)
    index = {key: torch.as_tensor(value, device=device) for key, value in data.task_indices.items()}
    groups = {task: [p for p in data.panels.values() if p.task == task] for task in tasks}
    module = model.backbone.gene if stage == "A" else model
    trained = [p for p in module.parameters() if p.requires_grad]
    learning_rate = cfg.lr_a if stage == "A" else cfg.lr_b
    opt = torch.optim.AdamW(trained, lr=learning_rate, weight_decay=.02)
    latest, best = directory / "resume.pt", directory / "best.pt"
    starting, selection, stale, history = 0, -np.inf, 0, []
    visits = {p.name: 0 for panels in groups.values() for p in panels}
    measured = dict.fromkeys(visits, 0)
    epochs = dict.fromkeys(tasks, 0)
    donors_seen = {task: set() for task in tasks}
    labels_seen = {p.name: set() for panels in groups.values() for p in panels}
    contract = {"stage": stage, "budget": budget, "tasks": list(tasks), "batch": cfg.batch,
                "eval_every": cfg.eval_every, "patience": cfg.patience, "learning_rate": learning_rate,
                "seed": cfg.seed, "data": data.digest, "graph": model.backbone.graph_sha256,
                "config": cfg.config, "frozen": data.cache_contract}
    if cfg.warmup_updates is not None:
        contract["warmup_updates"] = cfg.warmup_updates
    if resume and latest.exists():
        state = torch.load(latest, map_location=device, weights_only=False)
        if state["contract"] != contract:
            raise ValueError("Resume contract differs. Start a new output or resume with the same arguments.")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        starting, selection, stale = state["step"], state["selection"], state["stale"]
        history, visits, measured, epochs = (state[key] for key in ("history", "visits", "measured", "epochs"))
        donors_seen, labels_seen = state["donors_seen"], state["labels_seen"]
    elif latest.exists():
        raise FileExistsError(f"Existing training state in {directory}. Use --resume or another output.")
    dtype = torch.float32
    wall_start, load_seconds, train_seconds, loss_total = time.monotonic(), 0., 0., 0.
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    stopped_early = False
    steps_between = 0
    minimum_updates = min(1500 if stage == "B" else 250, budget)
    if stale >= cfg.patience and starting >= minimum_updates:
        stopped_early = True
    for step in range(starting, budget if not stopped_early else starting):
        task = tasks[step % len(tasks)]
        # Keep each task's data sequence invariant when other objectives are absent.
        panel, rows, epoch = batch_order(groups[task], step//len(tasks), cfg.batch,
                                         int(task == "dependency"), cfg.seed)
        before = time.monotonic()
        args = data.inputs(panel.row[rows], device)
        idx = data.task_indices.get(task)
        selected = panel.targets[rows] if idx is None else panel.targets[np.ix_(rows, idx)]
        y = torch.as_tensor(selected, dtype=dtype, device=device)
        domain = torch.full((len(rows),), panel.domain, device=device, dtype=torch.long)
        load_seconds += time.monotonic()-before
        warmup = cfg.warmup_updates or min(75, max(1, budget//12))
        slope = min(1., (step+1)/warmup)
        progress = max(0., (step+1-warmup)/max(1, budget-warmup))
        opt.param_groups[0]["lr"] = learning_rate * slope * (.18+.82*(1+math.cos(math.pi*progress))/2)
        before = time.monotonic()
        opt.zero_grad(set_to_none=True)
        with autocast(device):
            direct, auxiliary = output(model, args, task, index.get(task), domain)
            objective = (loss_on_prediction(direct, y) + .5*loss_on_prediction(auxiliary, y)
                         if stage == "A" else loss_on_prediction(direct+auxiliary, y))
        objective.backward()
        norm = torch.nn.utils.clip_grad_norm_(trained, 2., error_if_nonfinite=True)
        opt.step()
        loss_total += objective.item()
        steps_between += 1
        train_seconds += time.monotonic()-before
        visits[panel.name] += len(rows)
        measured[panel.name] += int(np.isfinite(selected).sum())
        donors_seen[task].update(set(data.donors[panel.row[rows]].tolist()))
        labels_seen[panel.name].update(np.flatnonzero(np.isfinite(selected).any(0)).tolist())
        epoch_steps = sum(math.ceil(len(p.fit)/cfg.batch) for p in groups[task])
        epochs[task] = epoch + int((step//len(tasks)+1) % epoch_steps == 0)
        if (step+1) % cfg.eval_every and step+1 < budget:
            continue
        stats = evaluate(data, model, tasks, cfg.eval_batch, device)
        score = stats["selection"]
        if score is None:
            raise RuntimeError("No measurable development endpoint")
        entry = {"step": step+1, "loss": loss_total/steps_between, "grad_norm": float(norm),
                 "lr": opt.param_groups[0]["lr"], "metrics": stats}
        history.append(entry)
        loss_total, steps_between = 0., 0
        if score > selection:
            stale = 0 if score > selection+.0005 else stale+1
            selection = score
            atomic_save({"model": model.state_dict(), "step": step+1, "selection": score}, best)
        else:
            stale += 1
        atomic_save({"contract": contract, "model": model.state_dict(), "optimizer": opt.state_dict(),
                     "step": step+1, "selection": selection, "stale": stale, "history": history,
                     "visits": visits, "measured": measured, "epochs": epochs,
                     "donors_seen": donors_seen, "labels_seen": labels_seen}, latest)
        print(json.dumps({"stage": stage, "step": step+1, "loss": entry["loss"], "development": stats["task_macro"],
                          "peak_MiB": torch.cuda.max_memory_allocated()/2**20 if device.type == "cuda" else None}), flush=True)
        if stale >= cfg.patience and step+1 >= minimum_updates:
            stopped_early = True
            break
    checkpoint = torch.load(best, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model"])
    exposures = {}
    for task, panels in groups.items():
        fit_rows = np.unique(np.concatenate([p.row[p.fit] for p in panels]))
        exposures[task] = {"eligible_profiles": len(fit_rows), "eligible_unique_donors": len(set(data.donors[fit_rows])),
                           "exposed_unique_donors": len(donors_seen[task]),
                           "completed_epochs": epochs[task], "sample_visits": sum(visits[p.name] for p in panels),
                           "label_visits": sum(measured[p.name] for p in panels)}
    report = {"history": history, "completed_updates": history[-1]["step"], "best_update": checkpoint["step"],
              "early_stop": stopped_early, "task_exposure": exposures, "source_visits": visits,
              "source_label_visits": measured, "max_batch": cfg.batch, "data_fetch_seconds": load_seconds,
              "unique_source_targets_seen": {k: len(v) for k, v in labels_seen.items()},
              "compute_seconds": train_seconds, "wall_seconds_this_run": time.monotonic()-wall_start,
              "peak_allocated_MiB": torch.cuda.max_memory_allocated()/2**20 if device.type == "cuda" else None,
              "peak_reserved_MiB": torch.cuda.max_memory_reserved()/2**20 if device.type == "cuda" else None,
              "best_metrics": evaluate(data, model, tasks, cfg.eval_batch, device, components=True)}
    json_write(directory / "results.json", report)
    return report


def _probe_fit(x, y, query, penalty=.75):
    from scipy.linalg import solve

    predictions = np.full((len(query), y.shape[1]), np.nan, np.float32)
    for target in range(y.shape[1]):
        keep = np.isfinite(y[:, target])
        if keep.sum() < 12:
            continue
        xf = x[keep, target].astype(np.float64)
        q = query[:, target].astype(np.float64)
        mean, std = xf.mean(0), xf.std(0).clip(.04)
        xf, q = (xf-mean)/std, (q-mean)/std
        z = y[keep, target]
        if xf.shape[0] < xf.shape[1]:
            gram = xf @ xf.T
            gram.flat[::len(gram)+1] += penalty
            predictions[:, target] = q @ (xf.T @ solve(gram, z-z.mean(), assume_a="pos")) + z.mean()
        else:
            gram = xf.T @ xf
            gram.flat[::len(gram)+1] += penalty
            predictions[:, target] = q @ solve(gram, xf.T@(z-z.mean()), assume_a="pos") + z.mean()
    return predictions


@torch.inference_mode()
def transfer(data, model, batch, device):
    model.eval()
    results = {}
    for panel in data.panels.values():
        if panel.task == "transfer":
            # This cohort was excluded from all representation fits and normalization.
            division = np.array([int(value[:8], 16) % 5 == 0 for value in data.donors[panel.row]])
            fit, query = np.flatnonzero(~division), np.flatnonzero(division)
            support = np.isfinite(panel.targets[fit]).sum(0)
            target = np.argsort(-support, kind="stable")[:192]
            target = target[support[target] >= 24]
            label = "new_protein_domain"
        elif panel.task == "dependency":
            fit, query = panel.fit, panel.query
            target = np.flatnonzero(data.dependency_transfer)
            label = "held_CRISPR_targets"
        else:
            continue
        target_id = torch.as_tensor(target, device=device)
        features = {}
        combined = np.r_[fit, query]
        for rows in np.array_split(combined, math.ceil(len(combined)/batch)):
            args = data.inputs(panel.row[rows], device)
            with autocast(device):
                state = model.backbone(*args)
                local = state.gene.index_select(1, target_id).float().cpu().numpy()
                mapped = {"raw_cis": args[0].index_select(1, target_id)[..., None].cpu().numpy(),
                          "gene_contextual": local}
                if model.spec.blocks:
                    reaction = model.backbone.reaction_gene(state.reaction).index_select(1, target_id)
                    routed = reaction.float().cpu().numpy()
                    mapped["reaction_only"] = routed
                    mapped["combined"] = np.concatenate([local, routed], axis=-1)
            for key, value in mapped.items():
                features.setdefault(key, []).append(value)
        y_fit = panel.targets[np.ix_(fit, target)]
        y_query = panel.targets[np.ix_(query, target)]
        probes = {}
        for key, values in features.items():
            x = np.concatenate(values)
            prediction = _probe_fit(x[:len(fit)], y_fit, x[len(fit):])
            probes[key] = correlation(y_query, prediction)
        results[label] = {"source": panel.name, "fit_donors": len(fit), "query_donors": len(query),
                          "candidate_targets": len(target), "probes": probes}
    return results


def export_backbone(model, data, out):
    path = out / "representation.pt"
    representation = {k: v.detach().cpu() for k, v in model.backbone.state_dict().items()
                      if not k.startswith("gene.protein.")}
    atomic_save({"version": 1, "model": representation, "configuration": asdict(model.spec),
                 "graph_sha256": model.backbone.graph_sha256, "physical_sha256": data.receipt["physical_sha256"],
                 "genes": list(data.receipt["genes"]), "bulk_axis": list(data.receipt["bulk_axis"]),
                 "bulk_revision": data.receipt["bulk_revision"], "bulk_weight_sha256": data.receipt["bulk_weight_sha256"],
                 "upstream": "raw-only diagnostic" if data.hidden is None else "BulkRNABert",
                 "normalization": {k: torch.from_numpy(v) for k, v in data.norm.items()}}, path)
    return file_digest(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--gem", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", choices=CONFIGURATIONS, default="core")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--backend", choices=("sparse", "index"), default="sparse")
    parser.add_argument("--a-updates", default=380, type=int)
    parser.add_argument("--b-updates", default=2200, type=int)
    parser.add_argument("--eval-every", default=250, type=int)
    parser.add_argument("--patience", default=4, type=int)
    parser.add_argument("--batch", default=8, type=int)
    parser.add_argument("--eval-batch", default=8, type=int)
    parser.add_argument("--threads", default=6, type=int)
    parser.add_argument("--seed", default=3019, type=int)
    parser.add_argument("--lr-a", default=.001, type=float)
    parser.add_argument("--lr-b", default=.001, type=float)
    parser.add_argument("--warmup-updates", type=float, help="Override the default update-matched warm-up")
    parser.add_argument("--tasks", default=("abundance", "dependency"), nargs="+", choices=("abundance", "dependency"))
    parser.add_argument("--raw-only", action="store_true", help="Explicit engineering diagnostic without a frozen encoder")
    parser.add_argument("--stage", choices=("all", "A", "B", "C"), default="all")
    parser.add_argument("--skip-transfer", action="store_true", help="For a matched development-only comparison")
    parser.add_argument("--transfer-from-stage", choices=("A", "B"), default="B")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--calibration", type=Path, help="Use an existing compatible gene-tower checkpoint for stage B")
    cfg = parser.parse_args()
    if (not cfg.cache and not cfg.raw_only) or min(cfg.a_updates, cfg.b_updates, cfg.eval_every,
            cfg.patience, cfg.batch, cfg.eval_batch, cfg.threads) < 1 or len(cfg.tasks) != len(set(cfg.tasks)):
        parser.error("Choose a frozen cache or --raw-only, positive budgets, and unique tasks")
    if cfg.transfer_from_stage == "A" and cfg.stage != "C":
        parser.error("The calibration-only transfer control requires --stage C")
    if cfg.warmup_updates is not None and cfg.warmup_updates <= 0:
        parser.error("Choose positive warm-up updates")
    torch.set_num_threads(cfg.threads)
    torch.manual_seed(cfg.seed)
    if cfg.device == "cuda":
        torch.set_float32_matmul_precision("high")
    device = torch.device(cfg.device)
    cfg.out.mkdir(parents=True, exist_ok=True)
    spec_stage_c = cfg.stage == "C"
    data = Dataset(cfg.prepared, cfg.cache, cfg.raw_only, spec_stage_c)
    contract = {"input": data.digest, "cache": data.cache_contract}
    norm_file = cfg.out / "normalizer.pt"
    if norm_file.exists():
        state = torch.load(norm_file, weights_only=True)
        if state["contract"] != contract:
            raise ValueError("Normalizer mismatch")
        data.norm = {k: v.numpy() for k, v in state["values"].items()}
    else:
        data.norm = data.fit_normalizer()
        atomic_save({"contract": contract, "values": {k: torch.from_numpy(v) for k, v in data.norm.items()}},
                    norm_file)
    graph = load_graph(cfg.gem, cfg.seed+21 if cfg.config == "rewired" else None)
    model = model_for(data, graph, cfg.config, cfg.backend).to(device)
    calibration = cfg.calibration or cfg.out / "calibrated_gene.pt"
    run = {"parameters": counts(model), "config": cfg.config, "frozen_checkpoint": not cfg.raw_only,
           "model_uses_bulk": not cfg.raw_only, "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
           "device": str(device), "graph_sha256": graph.graph_sha256, "physical_sha256": graph.physical.physical_sha256,
           "prepared_sha256": data.digest, "backend": cfg.backend, "seed": cfg.seed,
           "withheld_CRISPR_genes": int(data.dependency_transfer.sum())}
    print(json.dumps(run), flush=True)
    if cfg.stage in {"all", "A"}:
        # Shorter validation cadence for the small enzyme calibration model.
        inherited = cfg.eval_every
        cfg.eval_every = min(95, inherited)
        fit(data, model, cfg.out, cfg, device, "A", cfg.a_updates, ("protein",), cfg.resume)
        cfg.eval_every = inherited
        atomic_save({"contract": contract, "seed": cfg.seed, "width": model.spec.width,
                     "gene": model.backbone.gene.state_dict()}, calibration)
    if cfg.stage in {"all", "B"}:
        selected = torch.load(calibration, map_location=device, weights_only=True)
        if selected["contract"] != contract or selected["width"] != model.spec.width:
            raise ValueError("Protein calibration is incompatible with the input or width")
        model.backbone.gene.load_state_dict(selected["gene"])
        model.backbone.gene.requires_grad_(False)
        fit(data, model, cfg.out, cfg, device, "B", cfg.b_updates, tuple(cfg.tasks), cfg.resume)
        run["checkpoint_sha256"] = export_backbone(model, data, cfg.out)
    if cfg.stage != "C":
        json_write(cfg.out / "run.json", run)
    if cfg.stage == "C" or (cfg.stage == "all" and not cfg.skip_transfer):
        if not spec_stage_c:
            data = Dataset(cfg.prepared, cfg.cache, cfg.raw_only, stage_c=True)
            data.norm = {k: v.numpy() for k, v in torch.load(norm_file, weights_only=True)["values"].items()}
        best = torch.load(cfg.out / cfg.transfer_from_stage / "best.pt", map_location=device, weights_only=True)
        model.load_state_dict(best["model"])
        filename = "transfer-stage-a.json" if cfg.transfer_from_stage == "A" else "transfer.json"
        json_write(cfg.out / filename, transfer(data, model, cfg.eval_batch, device))


if __name__ == "__main__":
    main()
