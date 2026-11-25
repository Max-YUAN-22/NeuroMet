"""Donor-disjoint ProgramHub residual fits on the original fitting partition."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from data_pipeline.download import file_digest
from metacompass.metabolic_formal_residual import grouped_splits
from metacompass.metabolic_program_data import GROUP, ProgramData
from metacompass.metabolic_program_train import (
    Settings, anchor_outputs, build_model, donor_digest, final_anchor_rows, source_receipt,
)
from metacompass.v71_data import json_write
from metacompass.v71_train import atomic_save, correlation
from metacompass.v8_train import autocast, sync

OBJECTIVES = ("huber", "pairwise", "listwise")
SHRINK = (0., .25, .5, 1.)


def ranking(pred, truth, valid, objective):
    """A donor is represented once per batch. Lists retain tied ranks."""
    if objective == "huber":
        return pred.sum() * 0., 0, 0
    if objective not in OBJECTIVES:
        raise ValueError("Unknown residual objective")
    row, col = torch.triu_indices(len(truth), len(truth), offset=1, device=truth.device)
    delta = truth[row] - truth[col]
    good = valid[row] & valid[col] & (delta != 0) & (valid.sum(0) >= 4)
    n_pairs = good.sum(0)
    eligible = n_pairs > 0
    if objective == "pairwise":
        terms = F.softplus(-delta.sign() * (pred[row] - pred[col]))
        loss = ((terms * good).sum(0) / n_pairs.clamp_min(1)).sum() / eligible.sum().clamp_min(1)
    else:
        # Soft ordinal targets use mean ranks, so equal truth values receive
        # exactly the same probability. Each target has an independent list.
        ranks = (((truth[:, None] > truth[None, :]).float() +
                  .5 * (truth[:, None] == truth[None, :])) * valid[None]).sum(1)
        utility = 2 * ranks / valid.sum(0).clamp_min(1)
        # Keep empty columns finite while masking their contribution.
        logits = pred.masked_fill(~valid, -1e6)
        probability = utility.masked_fill(~valid, -1e6).softmax(dim=0)
        by_target = -(probability * logits.log_softmax(dim=0)).sum(0)
        loss = (by_target * eligible).sum() / eligible.sum().clamp_min(1)
    return loss, int(n_pairs.sum()), int(eligible.sum())


@dataclass
class Plate:
    label: str
    task: str
    donor: np.ndarray
    query_donor: np.ndarray
    query_rows: np.ndarray
    targets: np.ndarray
    identity: np.ndarray
    x: torch.Tensor
    q: torch.Tensor
    y: torch.Tensor
    base: torch.Tensor
    query_y: np.ndarray
    query_base: np.ndarray
    spread: np.ndarray


@torch.inference_mode()
def features(net, data, panel, rows, settings, device):
    interactions, summaries, absolute = [], [], []
    for subset in np.array_split(rows, max(1, (len(rows)+settings.batch-1)//settings.batch)):
        if not len(subset):
            break
        with autocast(device):
            state = net.encode(*data.rna(panel.rows[subset], device), group=GROUP[panel.task])
            values = net.decode(state, **data.targets(panel, panel.probes, device), return_features=True)
            interactions.append(values["interaction"].float())
            absolute.append(values["absolute"].float())
            if hasattr(state,"hub"):
                token = state.hub.float()
                mask = state.hub_visible
                average = (token * mask[..., None]).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
                summaries.append(torch.cat((average, state.global_rank.float()), 1))
            else:
                summaries.append(state.z.float())
    return (torch.cat(interactions) if interactions else torch.empty((0,len(panel.probes),settings.rank),device=device),
            torch.cat(summaries) if summaries else torch.empty((0,settings.width+settings.rank),device=device),
            torch.cat(absolute) if absolute else torch.empty((0,len(panel.probes)),device=device))


def assemble(model, data, settings, device, extra=None):
    files, views = [], {}
    for name in data.contract["metabolism_development_panels"]:
        p = data.assays[name]
        if not len(p.monitor) or not len(p.calibration):
            continue
        fit = final_anchor_rows(p)
        oof, center, spread, _ = anchor_outputs(data, p, p.fit, p.calibration, p.probes)
        query_base, qc, qs, _ = anchor_outputs(data, p, fit, p.monitor, p.probes)
        y = (p.raw[np.ix_(p.calibration, p.probes)] - center) / spread
        query_y = p.raw[np.ix_(p.monitor,p.probes)].copy()
        if p.inherited:
            y = np.clip(y, -8., 8.)
            query_y = np.clip(query_y, qc-8*qs, qc+8*qs)
        valid = np.isfinite(oof) & np.isfinite(y)
        y = np.where(valid, y, np.nan)
        # Use final assay units for cross-arm aggregation.
        query_base = query_base * qs + qc
        cx, cf, _ = features(model, data, p, p.calibration, settings, device)
        qx, qf, direct = features(model, data, p, p.monitor, settings, device)
        # inference-mode tensors cannot be used to compute gradients for head weights.
        files.append(Plate(name, p.task, data.donor[p.rows[p.calibration]], data.donor[p.rows[p.monitor]],
                           p.rows[p.monitor], p.probes, p.identity, cx.clone(), qx.clone(),
                           torch.as_tensor(y,device=device), torch.as_tensor(oof,device=device),
                           query_y, query_base, spread))
        views[name] = {"calibration": cf.cpu().numpy(), "query": qf.cpu().numpy(),
                       "direct": direct.cpu().numpy()*spread+center}
        if extra is not None:
            for token, net in extra.items():
                if net is model:
                    continue
                _, cal, _ = features(net, data, p, p.calibration, settings, device)
                _, qry, _ = features(net, data, p, p.monitor, settings, device)
                views[name][f"{token}_calibration"] = cal.cpu().numpy()
                views[name][f"{token}_query"] = qry.cpu().numpy()
    return files, views


def tape(plates, selectors, seed, updates, batch):
    panels = []
    for p in plates:
        use = selectors[p.label] & torch.isfinite(p.y).any(1).cpu().numpy()
        donor = p.donor[use]
        groups = [np.flatnonzero(use)[donor == d] for d in np.unique(donor)]
        if groups:
            panels.append((p, groups))
    if not panels:
        raise ValueError("No jointly measured calibration labels")
    for step in range(updates):
        panel, groups = panels[step % len(panels)]
        rng = np.random.default_rng(np.random.SeedSequence([seed, step]))
        rows = np.array([rng.choice(groups[g]) for g in rng.choice(len(groups), min(batch,len(groups)), replace=False)])
        yield panel, rows


def linear_rank_calibration(plate, keep):
    """Spearman-calibrated linear slope, shrunk toward the original Ridge."""
    x = plate.base.cpu().numpy()
    y = plate.y.cpu().numpy()
    rho = np.full(len(plate.targets), 0.)
    slope = np.ones(len(rho))
    for t in range(len(slope)):
        use = keep & np.isfinite(x[:,t]) & np.isfinite(y[:,t])
        if use.sum() < 8 or np.ptp(x[use,t]) < 1e-8:
            continue
        rho[t] = correlation(y[use,t,None], x[use,t,None])["rho"]
        # A positive rescaling has exactly the same within-target rank.
        # This control can only reverse a reliably negative relationship.
        if rho[t] <= -.5 and use.sum() >= 12:
            slope[t] = -1.
    return slope


def inner_select(plates, results, generations, family):
    summary = {}
    for step in generations:
        for eta in SHRINK:
            values = defaultdict(list)
            for plate in plates:
                pred = results[step][plate.label]
                target = plate.y.cpu().numpy()
                base = plate.base.cpu().numpy()
                metric = correlation(target, base + eta*pred, minimum=6)["rho"]
                if metric is not None and (family == "global" or plate.task == family):
                    values[plate.task].append(metric)
            if family == "global" and set(values) == {"abundance", "lipid"}:
                summary[step,eta] = float(.7*np.mean(values["abundance"])+.3*np.mean(values["lipid"]))
            elif family != "global" and values[family]:
                summary[step,eta] = float(np.mean(values[family]))
    if not summary:
        return generations[-1], 0., {}
    step, eta = max(summary, key=lambda item: (summary[item], -item[1], -item[0]))
    return step, eta, {f"{k[0]}/{k[1]}":v for k,v in summary.items()}


def head_delta(plate, values, weights, rank):
    if isinstance(weights, torch.Tensor):
        return values @ weights[int(plate.task == "lipid")] / rank**.5
    return weights(plate, values)


def train_head(plates, selectors, settings, device, mode, seed, generations, factory=None):
    end = max(generations)
    weights = (torch.zeros((2,settings.rank), device=device, requires_grad=True) if factory is None
               else factory(selectors))
    parameters = [weights] if isinstance(weights, torch.Tensor) else list(weights.parameters())
    opt = torch.optim.AdamW(parameters,lr=settings.head_rate,weight_decay=settings.weight_decay)
    history, checkpoints = [], {}
    counts = defaultdict(float)
    contract = hashlib.sha256()
    for step, (p, rows) in enumerate(tape(plates,selectors,seed,end,settings.batch), 1):
        label = p.y[rows]
        base = torch.nan_to_num(p.base[rows],nan=0.)
        valid = torch.isfinite(label)
        safe = torch.where(valid,label,0.)
        delta = head_delta(p, p.x[rows], weights, settings.rank)
        count = valid.sum(0)
        point = (F.huber_loss(delta,safe-base,reduction="none")*valid).sum(0)/count.clamp_min(1)
        point = point.sum()/(count > 0).sum().clamp_min(1)
        rank_loss, pairs, targets = ranking(base+delta, safe, valid, mode)
        loss = point + settings.ranking_weight * rank_loss
        if factory is not None:
            loss = loss + weights.penalty(p)
        opt.zero_grad(set_to_none=True)
        if pairs and counts["pairs"] == 0:
            grads = torch.autograd.grad(rank_loss,parameters,retain_graph=True,allow_unused=True)
            counts["first_ranking_gradient_norm"] = float(torch.stack(
                [g.square().sum() for g in grads if g is not None]).sum().sqrt())
        loss.backward()
        counts["gradient_norm_sum"] += float(torch.stack(
            [p.grad.square().sum() for p in parameters if p.grad is not None]).sum().sqrt())
        counts["huber_sum"] += float(point.detach())
        counts["rank_loss_sum"] += float(rank_loss.detach())
        counts["pairs"] += pairs
        counts["eligible_target_lists"] += targets
        counts["fit_labels"] += int(valid.sum())
        counts[p.task+"_fit_labels"] += int(valid.sum())
        contract.update(f"{p.label}:{','.join(map(str,rows))}\n".encode())
        opt.step()
        if step in generations:
            if factory is None:
                checkpoints[step] = weights.detach().clone()
            else:
                from copy import deepcopy
                checkpoints[step] = deepcopy(weights).requires_grad_(False)
            history.append({"step": step,"metabolic_tape_sha256":contract.hexdigest(), **counts})
    return checkpoints, history


def evaluate_head(plates, settings, device, seed, generations, mode, factory=None, report_grid=False):
    oof = {step:{p.label:np.full(tuple(p.y.shape),np.nan,dtype=np.float32) for p in plates}
           for step in generations}
    universe = np.unique(np.concatenate([p.donor for p in plates]))
    partition = [universe[val] for _,val in grouped_splits(universe,f"round2-head/{seed}",count=2)]
    clock = time.monotonic()
    for i in range(2):
        training = {p.label: ~np.isin(p.donor, partition[i]) for p in plates}
        paths, _ = train_head(plates,training,settings,device,mode,seed,generations,factory)
        for p in plates:
            validation = ~training[p.label]
            for step, weights in paths.items():
                correction = head_delta(p, p.x[validation], weights, settings.rank)
                oof[step][p.label][validation] = correction.cpu().numpy()
    decisions = {f:inner_select(plates,oof,generations,f) for f in ("global","abundance","lipid")}
    paths, history = train_head(plates,{p.label:np.ones(len(p.donor),bool) for p in plates},
                                settings,device,mode,seed,generations,factory)
    forecasts = {}
    for p in plates:
        adjustments = {step:head_delta(p, p.q, w, settings.rank).cpu().numpy()*p.spread
                       for step,w in paths.items()}
        fixed = adjustments[generations[-1]]
        gs, ge, _ = decisions["global"]
        fs, fe, _ = decisions[p.task]
        forecasts[p.label] = {"fixed": p.query_base + fixed,
                              "selected_global": p.query_base + ge*adjustments[gs],
                              "selected_family": p.query_base + fe*adjustments[fs]}
        if report_grid:
            forecasts[p.label].update({f"step{step}": p.query_base+a for step,a in adjustments.items()})
    sync(device)
    return forecasts, {"head_seconds":time.monotonic()-clock,
                       "inner_choices": decisions, "learning": history}, paths


def run(args):
    os.umask(0o077)
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    snapshot = torch.load(args.checkpoint, map_location=device, weights_only=False)
    saved = snapshot["contract"]
    nested = tuple(saved["nested"])
    settings = Settings(**saved["settings"])
    directory = args.out
    directory.mkdir(parents=True,exist_ok=True)
    setup = time.monotonic()
    data = ProgramData(args.release,args.scope,args.gem,str(nested[2]),settings.nmf_components,nested=nested,
                       encoder_validation=saved.get("encoder_validation",False))
    if (saved["fit_donor_sha256"] != donor_digest(data) or saved["data"] != data.input_sha or
            not saved["fixed_checkpoint"] or saved["stage"]!="posttrain"):
        raise ValueError("Frozen checkpoint is outside the registered support fold")
    if not set(data.donor[data.support]).isdisjoint(data.donor[data.calibration|data.monitor]):
        raise ValueError("Leaked donors")
    fingerprint = hashlib.sha256(data.edges.indices.tobytes()+data.edges.indptr.tobytes()
                                 +data.edges.data.tobytes()).hexdigest()
    if fingerprint != saved["program_sha256"]:
        raise ValueError("Program graph does not match checkpoint")
    torch.manual_seed(saved["seed"])
    model = build_model(data,settings,saved["arch"],saved["regime"],device).eval()
    randomized = build_model(data,settings,saved["arch"],saved["regime"],device).eval()
    model.load_state_dict(snapshot["model"])
    if any(torch.count_nonzero(w) for w in model.residual_heads.parameters()):
        raise ValueError("Source residual head was no longer zero")
    plates, views = assemble(model,data,settings,device,{"random": randomized})
    if not plates:
        raise ValueError("No development panels overlap this fold")
    setup_seconds = time.monotonic()-setup
    outputs = {p.label: {"ridge":p.query_base, "truth":p.query_y, "donor":p.query_donor,
                         "rows":p.query_rows,"targets":p.targets,"identity":p.identity} for p in plates}
    for p in plates:
        original = data.assays[p.label]
        v=views[p.label]
        np.savez_compressed(directory/f"{p.label}.features.npz", **v,
                            calibration_rows=original.rows[original.calibration],query_rows=p.query_rows)
        outputs[p.label]["absolute"] = v["direct"]
        slope = linear_rank_calibration(p,np.ones(len(p.donor),bool))
        # Evaluate the calibration of ordering without estimating a centre
        # from the query cohort.
        q = p.query_base
        outputs[p.label]["rank_calibration"] = q*slope
    receipts = {}
    for mode in OBJECTIVES:
        forecasts, receipt, heads = evaluate_head(plates,settings,device,saved["seed"],
                                                 tuple(sorted({100,200,400,args.steps})),mode)
        for panel, methods in forecasts.items():
            outputs[panel].update({f"{mode}_{key}":a for key,a in methods.items()})
        atomic_save({str(k): v.cpu() for k,v in heads.items()},directory/f"{mode}.pt")
        receipts[mode]=receipt
        print(mode, receipt["learning"][-1],flush=True)
    if len({v["learning"][-1]["metabolic_tape_sha256"] for v in receipts.values()}) != 1:
        raise ValueError("Objective comparisons used different calibration tapes")
    for panel, columns in outputs.items():
        np.savez_compressed(directory/f"{panel}.npz",**columns)
    json_write(directory/"residual.json", {"encoder":saved,"sources":source_receipt(),
               "residual_source_sha256":file_digest(Path(__file__)),
               "encoder_sha256":file_digest(args.checkpoint),"setup_seconds":setup_seconds,
               "device":torch.cuda.get_device_name(device) if device.type=="cuda" else "cpu",
               "peak_gpu_bytes":torch.cuda.max_memory_allocated(device) if device.type=="cuda" else 0,
               "calibration_stats":receipts,
               "zero_initialization_is_exact_ridge":True,
               "private_stages":{"head_files":"{huber,pairwise,listwise}.pt","predictions":"panel-name.npz"}})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("release","scope","gem","checkpoint","out"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    parser.add_argument("--threads",type=int,default=4)
    parser.add_argument("--steps",type=int,default=800)
    parser.add_argument("--device",default="cuda")
    args=parser.parse_args()
    if args.steps < 400:
        parser.error("--steps must be at least 400")
    run(args)


if __name__=="__main__":
    main()
