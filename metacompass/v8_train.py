"""Train a masked multimodal teacher and MetaQuery on donor-disjoint development data."""
import argparse
from collections import Counter
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy.stats import rankdata
import torch
import torch.nn.functional as F

from data_pipeline.download import file_digest
from metacompass.v71_data import json_write
from metacompass.v71_network import load_graph
from metacompass.v71_train import Dataset, atomic_save, correlation
from metacompass.v71_train import scale_fit
from metacompass.v8_optimization import BatchTiming, TrainingOptions, gradient_balance, internal_donor_mask, sample_batch, sample_targets, sample_donor_rows
from models.metabolic_v8 import MetaQuery, PrivilegedTeacher, V8Config

KINDS = {"protein": 0, "reaction": 1, "abundance": 2, "dependency": 3, "drug": 4,
         "phosphosite": 5, "lipid": 6, "rppa": 7}
ASSAY_TASKS = {"phosphosite_abundance": "phosphosite", "lipid_abundance": "lipid", "RPPA_antibody_signal": "rppa"}


@dataclass
class Slice:
    label: str
    task: str
    domain: int
    global_rows: np.ndarray
    train: np.ndarray
    dev: np.ndarray
    y: np.ndarray
    targets: np.ndarray
    anchors: np.ndarray


def scope_prior(prepared, gem):
    if gem is None:
        return None
    graph = load_graph(gem).physical
    lookup = {g: j for j, g in enumerate(prepared.receipt["bulk_axis"])}
    gene_r = graph.gene_reaction
    matrix = (graph.module_reaction.sign() @ gene_r.T).tocsr()
    eligible = []
    for m in range(matrix.shape[0]):
        genes = [lookup[graph.genes[j]] for j in matrix[m].indices if graph.genes[j] in lookup]
        if len(genes) > 2:
            eligible.append(genes)
    width = max(map(len, eligible))
    result = np.full((len(eligible), width), -1, dtype=np.int64)
    for i, genes in enumerate(eligible):
        result[i, :len(genes)] = genes
    return result


class Study:
    def __init__(self,prepared,gem,seed,evaluation_targets,contextual=None,added=None,max_genes=None,split="outer",
                 *, separate_assays=False, panel_scope=None, joint_donor_teacher=False):
        self.prepared = Dataset(prepared, None, raw_only=True)
        self.joint_donor_teacher = joint_donor_teacher
        self.panel_scope = panel_scope
        self.evaluation_scope = None
        def in_scope(name):
            return panel_scope is None or name in panel_scope
        self.axis = self.prepared.receipt["bulk_axis"]
        self.input_axis = self.axis
        self.x = np.load(Path(prepared)/"bulk.npy", mmap_mode="r")
        self.split=split
        outer=self.prepared.held
        inner=internal_donor_mask(self.prepared.donors,outer)
        self.fit_mask=~(outer|inner) if split=="inner" else ~outer
        self.validation_mask=inner if split=="inner" else outer
        if file_digest(Path(prepared)/"bulk.npy") != self.prepared.receipt["sha256"]["bulk.npy"]:
            raise ValueError("Prepared bulk expression checksum mismatch")
        self.prior = scope_prior(self.prepared, gem)
        locations = {g: k for k, g in enumerate(self.axis)}
        gene_anchor = np.array([locations.get(g, -1) for g in self.prepared.receipt["genes"]])
        self.slices, self.probes, self.total = [], {}, 0
        self.added_sha256 = {}
        self.unavailable_panels = {}
        graph = load_graph(gem).physical if gem else None
        if graph:
            species_index = {s: i for i, s in enumerate(graph.species)}
            positions = []
            route = abs(graph.stoichiometry.sign()) @ graph.gene_reaction.T
            for key in self.prepared.receipt["assay_keys"]:
                species = self.prepared.receipt["assay_mapping"].get(key, [])
                gathered = sorted({gene_anchor[j] for sp in species
                                   for j in route[species_index[sp]].indices if gene_anchor[j] >= 0})
                positions.append(gathered[:48])
            assay_anchor = np.full((len(positions), max(map(len, positions)) or 1), -1, dtype=np.int64)
            for i, indices in enumerate(positions):
                assay_anchor[i, :len(indices)] = indices
        else:
            assay_anchor = np.full((len(self.prepared.receipt["assay_keys"]), 1), -1, dtype=np.int64)
        for name, panel in self.prepared.panels.items():
            if not in_scope(name):
                continue
            train,dev,y=panel.fit,panel.query,panel.targets
            if split=="inner":
                train=np.flatnonzero(self.fit_mask[panel.row])
                dev=np.flatnonzero(self.validation_mask[panel.row])
                with np.load(Path(prepared)/f"{name}.npz",allow_pickle=False) as source:
                    raw=source["targets"]
                center,spread=scale_fit(raw[train])
                y=np.clip((raw-center)/spread,-8.,8.)
            self._append(name, panel.task, panel.row, train, dev, y,
                         assay_anchor if panel.task == "abundance" else gene_anchor[:, None], seed, evaluation_targets)
        if added is not None and Path(added).is_dir():
            entries=[p for p in sorted(Path(added).glob("*.npz")) if in_scope(p.stem)]
            if entries:
                ledger=json.loads((Path(added)/"coverage.json").read_text())
                if ledger["prepared_rna_sha256"]!=self.prepared.digest:
                    raise ValueError("Additional panels do not match prepared RNA row order")
            for path in entries:
                self.added_sha256[path.name] = file_digest(path)
                with np.load(path, allow_pickle=False) as source:
                    task = str(source["task"])
                    if separate_assays:
                        endpoint = ledger.get("panels", {}).get(path.stem, {}).get("provenance", {}).get("endpoint")
                        task = ASSAY_TASKS.get(endpoint, task)
                    rows, y = source["rows"], source["targets"]
                    if (rows.ndim!=1 or len(y)!=len(rows) or len(np.unique(rows))!=len(rows)
                            or np.any((rows<0)|(rows>=len(self.x)))):
                        raise ValueError(f"Invalid RNA row mapping in {path.name}")
                    train=np.flatnonzero(self.fit_mask[rows])
                    dev=np.flatnonzero(self.validation_mask[rows])
                    expanded = self.prepared.receipt.get("expanded_corpus_version") in {"v1.1", "v1.2"}
                    if not len(train) or (not expanded and not len(dev)):
                        self.unavailable_panels[path.stem] = "missing fitting or development partition"
                        continue
                    selected = np.flatnonzero(np.isfinite(y[train]).sum(0) >= 8)
                    if expanded and len(selected) < 2:
                        self.unavailable_panels[path.stem] = "fewer than two targets with eight measured fitting values"
                        continue
                    center = np.zeros(y.shape[1])
                    spread = np.ones(y.shape[1])
                    for j in selected:
                        vals = y[train, j]
                        center[j] = np.nanmean(vals)
                        spread[j] = max(np.nanstd(vals), .0001)
                    anchor = source["gene_anchor"] if "gene_anchor" in source else np.full((y.shape[1], 1), -1)
                    self._append(path.stem, task, rows, train, dev, ((y-center)/spread).astype(np.float32),
                                 anchor, seed, evaluation_targets)
        if panel_scope is not None and not set(panel_scope) <= {s.label for s in self.slices}:
            missing = set(panel_scope) - {s.label for s in self.slices}
            raise ValueError(f"Frozen panels unavailable: {sorted(missing)}")
        self.rows = np.array(sorted(set(np.concatenate([s.global_rows[s.train] for s in self.slices]))))
        self.membership = {}
        for p in self.slices:
            for i, row in enumerate(p.global_rows):
                self.membership.setdefault(int(row), []).append((p, i))
        self.donor_membership = {}
        if self.joint_donor_teacher:
            for panel in self.slices:
                for partition, positions in (("fitting", panel.train), ("validation", panel.dev)):
                    for pos in positions:
                        donor = self.prepared.donors[panel.global_rows[pos]]
                        self.donor_membership.setdefault((partition, donor), {}).setdefault(panel.domain, []).append((panel,pos))
        self.context = None
        self.context_contract = None
        self.width = 1
        if contextual is not None:
            from metacompass.v8_upstream import read_cache
            self.context, self.context_positions = read_cache(contextual, self.prepared.receipt)
            self.context_contract=json.loads((Path(contextual)/"contract.json").read_text())
            self.width = self.context.shape[-1]
        self.keep = np.arange(len(self.axis))
        if max_genes is not None and max_genes < len(self.axis):
            rng = np.random.default_rng(seed)
            invariant = np.flatnonzero(np.isin(self.axis, self.prepared.receipt["genes"]))
            if max_genes < len(invariant):
                raise ValueError("The local engineering view must retain all available GEM genes")
            extra = np.setdiff1d(self.keep, invariant)
            chosen = rng.choice(extra, max_genes-len(invariant), replace=False)
            self.keep = np.sort(np.r_[invariant, chosen])
            # Identity remains on the complete vocabulary.
        self.position = np.full(len(self.axis),-1,np.int64)
        self.position[self.keep] = np.arange(len(self.keep))
        self.quantiles = self._fit_quantiles()
        self.rank_cache = np.full((len(self.x), len(self.keep)), -2., dtype=np.float16)
        self.across_cache = np.full((len(self.x), len(self.keep)), -2., dtype=np.float16)

    def _append(self, name, task, rows, train, dev, y, anchors, seed, evaluation_targets):
        counts = np.isfinite(y[train]).sum(0)
        usable = counts >= 8
        if task == "dependency" and len(usable) == len(self.prepared.dependency_transfer):
            use_held = self.prepared.dependency_transfer & usable
        else:
            use_held = np.zeros_like(usable)
        ids = np.arange(self.total, self.total+len(usable))
        self.total += len(usable)
        panel = Slice(name, task, len(self.slices), rows, train, dev, y, ids, anchors)
        self.slices.append(panel)
        rng = np.random.default_rng(seed+sum(map(ord,name)))
        fit_ids = np.flatnonzero(usable & ~use_held)
        if len(fit_ids) < 2:
            raise ValueError(f"Insufficient fitting targets for {name}")
        rng.shuffle(fit_ids)
        held_ids = np.flatnonzero(use_held)
        rng.shuffle(held_ids)
        self.probes[name] = (fit_ids, fit_ids[:evaluation_targets], held_ids[:evaluation_targets])

    def _fit_quantiles(self):
        quantiles = np.empty((9, len(self.keep)), np.float32)
        for group in np.array_split(np.arange(len(self.keep)), math.ceil(len(self.keep)/256)):
            subset = self.x[np.ix_(self.rows, self.keep[group])]
            measured = np.isfinite(subset).any(0)
            quantiles[:, group] = 0.
            quantiles[:, group[measured]] = np.nanquantile(subset[:, measured], np.linspace(.1,.9,9), axis=0)
        return quantiles

    def input(self, row, device):
        raw = self.x[np.ix_(row, self.keep)]
        valid = np.isfinite(raw)
        new = self.rank_cache[row, 0] == -2
        if new.any():
            values = raw[new]
            rank = rankdata(values, axis=1, nan_policy="omit")/(valid[new].sum(1, keepdims=True).clip(1)+1)
            low = (values[None] > self.quantiles[:, None]).sum(0)
            ties = (values[None] == self.quantiles[:, None]).sum(0)
            self.rank_cache[row[new]] = np.nan_to_num(2*rank-1)
            self.across_cache[row[new]] = np.where(valid[new], (low+.5*ties)/5-0.9, 0.)
        ctx = None
        if self.context is not None:
            ctx = np.zeros((len(row), len(self.keep), self.width), np.float32)
            index = self.context_positions[self.keep]
            subset = index >= 0
            ctx[:, subset] = self.context[np.ix_(row, index[subset])]
        values = (np.nan_to_num(raw), self.rank_cache[row].astype(np.float32),
                  self.across_cache[row].astype(np.float32), valid, ctx)
        return tuple(torch.as_tensor(v, device=device) if v is not None else None for v in values)

    def tensors(self, panel, pos, rng, tokens, device, deny_mask=None):
        ids, domains, values = [], [], []
        for row in pos:
            keyed = []
            sources = self.membership.get(int(row), ())
            if self.joint_donor_teacher:
                partition = "fitting" if self.fit_mask[row] else "validation"
                candidates = self.donor_membership.get((partition,self.prepared.donors[row]),{})
                sources = [group[rng.integers(len(group))] for group in candidates.values()]
            for source, i in sources:
                available = self.probes[source.label][0]
                eligible = available[np.isfinite(source.y[i, available])]
                share = max(1, tokens//len(sources))
                chosen = rng.choice(eligible, min(len(eligible), share), replace=False)
                keyed.extend(zip(source.targets[chosen], np.full(len(chosen), source.domain), source.y[i,chosen]))
            if deny_mask is not None:
                keyed = [record for record in keyed if record[0] not in deny_mask]
            use = min(len(keyed), tokens)
            ix = rng.permutation(len(keyed))[:use]
            subset = [keyed[k] for k in ix]
            ident, study, val = zip(*subset) if use else ([], [], [])
            pad = tokens-use
            ids.append(list(ident)+[0]*pad)
            domains.append(list(study)+[panel.domain]*pad)
            values.append(list(val)+[np.nan]*pad)
        return tuple(torch.as_tensor(x, device=device, dtype=t)
                     for x,t in zip((ids, domains, values), (torch.long, torch.long, torch.float32), strict=True))


def loss(prediction, scale, target, rank_weight=.15, balanced=False, rank_min_observations=8):
    mask = torch.isfinite(target)
    y = torch.where(mask, target, 0.).float()
    pred = prediction.float()
    s = scale.float()
    robust = F.smooth_l1_loss(pred, y, reduction="none")*torch.exp(-s)+.5*s
    if balanced:
        coverage = mask.sum(dim=1)
        point = ((robust*mask).sum(dim=1)/coverage.clamp_min(1)).sum()/coverage.gt(0).sum().clamp_min(1)
    else:
        point = (robust*mask).sum()/mask.sum().clamp_min(1)
    n = len(pred)
    row, col = torch.triu_indices(n, n, 1, device=pred.device)
    da = y[row]-y[col]
    use = (mask[row]&mask[col]) & (mask.sum(0)>=rank_min_observations) & da.ne(0)
    pairs = F.softplus(-(pred[row]-pred[col])*da.sign())*use
    if balanced:
        coverage = use.sum(dim=0)
        rank = (pairs.sum(dim=0)/coverage.clamp_min(1)).sum()/coverage.gt(0).sum().clamp_min(1)
    else:
        rank = pairs.sum()/use.sum().clamp_min(1)
    return point+rank_weight*rank


def optimizer(module):
    return torch.optim.AdamW(module.parameters(), lr=.0005, weight_decay=.02)


def autocast(device):
    if device.type == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False):
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


def sync(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def selection(study, seed, validation=False):
    rng = np.random.default_rng(seed)
    batch = []
    for panel in study.slices:
        if validation and study.evaluation_scope is not None and panel.label not in study.evaluation_scope:
            continue
        rows = panel.dev if validation else panel.train
        available = rows if validation else rng.permutation(rows)
        if len(available):
            batch.append((panel, available))
    return batch


def selection_scores(task_metrics):
    finite = {name: value for name, value in task_metrics.items() if math.isfinite(value)}
    abundance, lipid = finite.get("abundance"), finite.get("lipid")
    return {"metabolite": abundance, "lipid": lipid,
            "metabolism": .7*abundance + .3*lipid if abundance is not None and lipid is not None else None,
            "overall": float(np.mean(list(finite.values()))) if finite else None}


def get_query(net, panel, ix, batch, device, known=True):
    ids = torch.as_tensor(panel.targets[ix], device=device)
    kinds = torch.full_like(ids, KINDS[panel.task])
    domains = torch.full((batch,), panel.domain, device=device, dtype=torch.long)
    anchors = torch.as_tensor(panel.anchors[ix], device=device)
    use_identity = torch.full_like(ids, known, dtype=torch.bool)
    return net.query(ids, kinds, domains, net.gene.identities, anchors, use_identity)


def get_inputs(net,study,rows,device,timing=None):
    with timing.phase("data_load") if timing else nullcontext():
        inputs=study.input(rows,device)
    if getattr(net,"upstream_adapter",None) is not None:
        with timing.phase("bulkformer_forward") if timing else nullcontext():
            hidden=net.upstream_adapter(study.x[rows],inputs[3])
        return (*inputs[:-1],hidden)
    return inputs


def cis_evidence(study,panel,ix,inputs,device):
    anchor=panel.anchors[ix]
    local=np.where(anchor>=0,study.position[anchor.clip(0)],-1)
    index=torch.as_tensor(local.clip(0),device=device)
    valid=inputs[3][:,index]&torch.as_tensor(local>=0,device=device)
    norm=valid.sum(-1).clamp_min(1)
    features=[((x[:,index]*valid).sum(-1)/norm) for x in inputs[:3]]
    features[0]=features[0]/8
    return torch.stack((*features,valid.any(-1)),dim=-1)


@torch.inference_mode()
def teacher_score(study, teacher, device, batches, size, seed):
    rng = np.random.default_rng(seed)
    measured, error, mismatch = 0, 0., 0.
    for panel, pos in batches:
        if len(pos) < 2:
            continue
        rows = panel.global_rows[pos[:size]]
        ids, domains, values = study.tensors(panel, rows, rng, 96, device)
        target = values[:, 64:]
        valid = torch.isfinite(target)
        inputs = torch.isfinite(values[:, :64])
        y = torch.where(valid, target, 0.)
        with autocast(device):
            f = teacher(ids[:, :64], values[:, :64], domains[:, :64], inputs, ids[:, 64:], domains[:, 64:])
            f0 = teacher(ids[:, :64].roll(1, 0), values[:, :64].roll(1, 0), domains[:, :64].roll(1, 0),
                         inputs.roll(1, 0), ids[:, 64:], domains[:, 64:])
        error += float(((f.float()-y).square()*valid).sum())
        mismatch += float(((f0.float()-y).square()*valid).sum())
        measured += int(valid.sum())
    return {"observations": measured, "mse": error/max(measured,1), "mismatched_donor_mse": mismatch/max(measured,1)}


@torch.inference_mode()
def evaluate(net, study, cfg, spec, mode, device, seed):
    net.eval()
    gen = np.random.default_rng(seed)
    results = {}
    prior = None if study.prior is None else torch.as_tensor(study.prior[:spec.latents//2], device=device)
    index = torch.as_tensor(study.keep, device=device)
    for panel, dev in selection(study, seed, validation=True):
        if cfg.eval_rows and len(dev)>cfg.eval_rows:
            rng = gen
            if getattr(cfg, "selection_metric", "overall") != "overall":
                rng = np.random.default_rng(fold_seed(seed, panel.label))
            dev = np.sort(rng.choice(dev,cfg.eval_rows,replace=False))
        groups = [(key, targets) for key, targets in zip(("seen","held_target"),study.probes[panel.label][1:],strict=True)
                  if len(targets)]
        preds = {(key, route): [] for key, _ in groups
                 for route in (("gene",) if mode=="direct" else ("combined","gene","latent"))}
        for part in np.array_split(dev, math.ceil(len(dev)/cfg.batch)):
            with autocast(device):
                args = get_inputs(net,study,panel.global_rows[part],device)
                genes, z = net.representations(*args, prior_indices=prior, skip_latent=mode=="direct", indices=index)
                keys = net.direct.key_value(genes)
                state = net.latent.key_value(z) if z is not None else None
                linear=net.full_expression(args[2],args[3],index)
                for name, ix in groups:
                    query = get_query(net,panel,ix,len(part),device,name=="seen")
                    cis=cis_evidence(study,panel,ix,args,device)
                    for route in (("gene",) if z is None else ("combined","gene","latent")):
                        output,_=net.retrieve(query,genes,z,args[3],gene_kv=keys,state_kv=state,
                                               expression=linear,cis=cis,route=route)
                        preds[name,route].append(output.float().cpu().numpy())
        results[panel.label]={}
        for name,ix in groups:
            y=panel.y[np.ix_(dev,ix)]
            results[panel.label][name]={}
            for label,route in preds:
                if label==name:
                    predicted=np.concatenate(preds[name,route])
                    score=correlation(y,predicted)
                    if cfg.optimization:
                        score["donor_target_residual_rho"]=residual_correlation(y,predicted)
                    strata = getattr(cfg, "target_strata", {}).get(panel.label, {})
                    if strata:
                        score["target_strata"] = {}
                        for group, positions in strata.items():
                            keep = np.isin(ix, positions)
                            if keep.any():
                                score["target_strata"][group] = correlation(y[:,keep], predicted[:,keep])
                    results[panel.label][name][route]=score
    net.train()
    return results


def residual_correlation(y,p):
    present=np.isfinite(y)&np.isfinite(p)
    def residual(x):
        x=np.where(present,x,0.)
        for axis in (0,1):
            center=x.sum(axis=axis,keepdims=True)/present.sum(axis=axis,keepdims=True).clip(1)
            x=np.where(present,x-center,0.)
        return np.where(present,x,np.nan)
    return correlation(residual(y),residual(p))["rho"]


def fold_seed(seed, panel):
    return int.from_bytes(hashlib.sha256(f"v12-eval/{seed}/{panel}".encode()).digest()[:8], "little")


@torch.inference_mode()
def reserved_protein_transfer(net,study,args,spec,device):
    """One predeclared transfer check using gene anchors and fold-fitted RNA transforms."""
    name=study.prepared.receipt["held_protein_study"]+"__transfer"
    path=study.prepared.root/f"{name}.npz"
    if file_digest(path)!=study.prepared.receipt["sha256"][path.name]:
        raise ValueError("Reserved transfer checksum mismatch")
    with np.load(path,allow_pickle=False) as raw:
        rows,y=raw["rows"],raw["targets"]
    if set(study.prepared.donors[rows])&set(study.prepared.donors[study.rows]):
        raise ValueError("Reserved protein study donor overlapped a fitting donor")
    reference=[p for p in study.slices if p.label in study.prepared.panels and p.task=="protein"]
    support=np.logical_or.reduce([np.isfinite(p.y[p.train]).sum(0)>=8 for p in reference])
    chosen=np.random.default_rng(args.eval_seed+710).permutation(np.flatnonzero(support))[:args.eval_targets]
    panel=Slice(name,"protein",-1,rows,np.array([],dtype=int),np.arange(len(rows)),y,
                np.zeros(y.shape[1],dtype=int),reference[0].anchors)
    index=torch.as_tensor(study.keep,device=device)
    prior=None if study.prior is None else torch.as_tensor(study.prior[:spec.latents//2],device=device)
    preds=[]
    net.eval()
    for offset in range(0,len(rows),args.batch):
        part=rows[offset:offset+args.batch]
        with autocast(device):
            x=get_inputs(net,study,part,device)
            genes,z=net.representations(*x,prior_indices=prior,skip_latent=args.mode=="direct",indices=index)
            q=get_query(net,panel,chosen,len(part),device,known=False)
            pred,_=net.retrieve(q,genes,z,x[3],expression=net.full_expression(x[2],x[3],index),
                                cis=cis_evidence(study,panel,chosen,x,device),route="gene" if z is None else "combined")
        preds.append(pred.float().cpu().numpy())
    predicted=np.concatenate(preds)
    targets=y[:,chosen]
    return {"source":name,"seen_target_identity":False,"known_assay_identity":False,
            "donors":len(set(study.prepared.donors[rows])),"requested_targets":len(chosen),
            "target_panel_sha256":hashlib.sha256(chosen.astype("<i8").tobytes()).hexdigest(),
            **correlation(targets,predicted),"donor_target_residual_rho":residual_correlation(targets,predicted)}


def reconstruct_teacher(teacher, ids, domains, values):
    observed=torch.isfinite(values[:,:64])
    target=values[:,64:]
    prediction=teacher(ids[:,:64],values[:,:64],domains[:,:64],observed,ids[:,64:],domains[:,64:])
    mask=torch.isfinite(target)
    value=F.smooth_l1_loss(prediction.float(),torch.where(mask,target,0.),reduction="none")
    return (value*mask).sum()/mask.sum().clamp_min(1)


def fit_teacher(study, teacher, args, device):
    opt=optimizer(teacher)
    rng=np.random.default_rng(args.seed+17)
    history=[]
    steps=[]
    for step in range(args.teacher_updates):
        if not steps:
            if args.optimization and args.optimization.donor_balanced:
                rows=sample_donor_rows(study.prepared.donors,study.rows,rng)
            else:
                rows=rng.permutation(study.rows)
            steps=list(reversed([rows[i:i+args.batch] for i in range(0,len(rows),args.batch)]))
        row=steps.pop()
        panel=study.membership[int(row[0])][0][0]
        ids, domains, values=study.tensors(panel,row,rng,96,device)
        opt.zero_grad(set_to_none=True)
        with autocast(device):
            objective=reconstruct_teacher(teacher,ids,domains,values)
        objective.backward()
        torch.nn.utils.clip_grad_norm_(teacher.parameters(),2.,error_if_nonfinite=True)
        opt.step()
        if (step+1)%100==0 or step+1==args.teacher_updates:
            record={"step":step+1,**teacher_score(study,teacher,device,selection(study,args.eval_seed,True),args.batch,args.eval_seed)}
            print("teacher",record,flush=True)
            history.append(record)
    teacher.eval().requires_grad_(False)
    atomic_save({"model":{k:v.cpu() for k,v in teacher.state_dict().items()},"history":history},
                args.out/"teacher.pt")
    return history


def train(study, args, spec, device):
    options=args.optimization or TrainingOptions()
    timing=BatchTiming(device)
    started=time.monotonic()
    if args.inline_weights is not None:
        from metacompass.v8_upstream import InlineBulkFormer
        inline=InlineBulkFormer(args.inline_weights,device,args.adaptation,args.lora_rank,
                               args.adapt_layers,study.axis,study.keep,args.context_projection,
                               args.lora_gain,args.lora_targets)
        study.width=inline.width
    else:
        inline=None
    net=MetaQuery(len(study.axis),study.total,len(study.slices),study.width,spec,
                  direct_blocks=spec.latent_blocks if args.optimization and args.mode=="direct" else 0,
                  target_types=max(5,1+max(KINDS[p.task] for p in study.slices))).to(device)
    net.upstream_adapter=inline
    if args.optimization and args.mode=="direct":
        for unused in (net.states,net.latent,net.predict_teacher,net.teacher_read):
            unused.requires_grad_(False)
        net.teacher_queries.requires_grad_(False)
    task_indices={name:i for i,name in enumerate(dict.fromkeys(panel.task for panel in study.slices))}
    if options.weighting=="uncertainty":
        net.register_parameter("task_uncertainty",torch.nn.Parameter(torch.zeros(len(task_indices),device=device)))
    teacher=PrivilegedTeacher(study.total,len(study.slices),spec).to(device) if args.mode=="jepa" and options.jepa_weight>0 else None
    if teacher and args.resume and (args.out/"teacher.pt").exists():
        saved_teacher=torch.load(args.out/"teacher.pt",map_location=device,weights_only=True)
        teacher.load_state_dict(saved_teacher["model"])
        teacher.eval().requires_grad_(False)
        teacher_curve=saved_teacher["history"]
    else:
        teacher_curve=fit_teacher(study,teacher,args,device) if teacher else []
    online=deepcopy(teacher).train().requires_grad_(True) if teacher and options.teacher_strategy=="online-ema" else None
    teacher_optimizer=optimizer(online) if online else None
    if args.initialize is not None:
        saved=torch.load(args.initialize,map_location="cpu",weights_only=True)
        if saved["axis"]!=list(study.axis) or V8Config(**saved["config"])!=spec:
            raise ValueError("Perturbation checkpoint axis or architecture mismatch")
        if args.matched_sampling and saved.get("downstream_prepared_sha256")!=study.prepared.digest:
            raise ValueError("Perturbation checkpoint lacks the matched downstream donor exclusion contract")
        if study.split=="inner" and saved.get("downstream_exclusion")!="inner-and-outer":
            raise ValueError("Perturbation checkpoint must exclude both inner and outer validation donors")
        net.states.load_state_dict(saved["latent"],strict=True)
        transferred={k:v for k,v in saved["gene"].items() if not k.startswith("upstream.")}
        net.gene.load_state_dict(transferred,strict=False)
    main=[p for name,p in net.named_parameters() if not name.startswith("upstream_adapter.") and p.requires_grad]
    groups=[{"params":main,"scale":1.}]
    if inline is not None and any(p.requires_grad for p in inline.parameters()):
        groups.append({"params":[p for p in inline.parameters() if p.requires_grad],
                       "scale":options.lora_lr/args.lr if options.lora_lr is not None else .3})
    opt=torch.optim.AdamW(groups,lr=args.lr,weight_decay=options.weight_decay)
    rng=np.random.default_rng(args.seed+39)
    teacher_rng=np.random.default_rng(args.seed+53) if args.matched_sampling else rng
    tasks={}
    for panel in study.slices:
        tasks.setdefault(panel.task, []).append(panel)
    queues, training, metrics, visited={},[],[],set()
    index=torch.as_tensor(study.keep,device=device)
    prior=None if study.prior is None else torch.as_tensor(study.prior[:spec.latents//2],device=device)
    start=time.monotonic()
    if device.type=="cuda":
        torch.cuda.reset_peak_memory_stats()
    contract={"corpus":study.prepared.digest,"width":asdict(spec),"mode":args.mode,
              "inputs":study.keep.tolist(),"domains":[p.label for p in study.slices],"added":study.added_sha256,
              "upstream":inline.statistics if inline is not None else None,
              "context":study.context_contract,"lr":args.lr,
              "seed":args.seed,"batch":args.batch,"targets":args.targets,"schedule":args.schedule_updates}
    if args.matched_sampling:
        contract["matched_sampling"]=True
    if study.evaluation_scope is not None:
        contract["evaluation_scope"] = sorted(study.evaluation_scope)
    selection_metric = getattr(args, "selection_metric", "overall")
    if selection_metric != "overall":
        contract["selection_metric"] = selection_metric
    if getattr(args, "target_strata", None):
        contract["target_strata_sha256"] = hashlib.sha256(
            json.dumps(args.target_strata, sort_keys=True).encode()).hexdigest()
    if args.initialize is not None:
        contract["perturbation_initialization_sha256"]=file_digest(args.initialize)
    if args.optimization is not None:
        contract.update({"optimization":asdict(options),"teacher_updates":args.teacher_updates,"split":study.split,
                         "evaluation_seed":args.eval_seed,"eval_targets":args.eval_targets,
                         "validation_mask":hashlib.sha256(study.validation_mask.tobytes()).hexdigest()})
    start_step=0
    destination=args.out/"student.pt"
    best_path=args.out/"best-student.pt"
    best_score=-np.inf
    stale=0
    n_seen=0
    n_labels=0
    task_profiles, task_labels = Counter(), Counter()
    run_seconds=0.
    balance={}
    task_best={}
    task_gradients={}
    compute_seconds=0.
    adapter_names={n for n,p in inline.named_parameters() if p.requires_grad} if inline is not None else set()

    def model_state():
        prefix="upstream_adapter."
        return {k:v.detach().cpu() for k,v in net.state_dict().items()
                if not k.startswith(prefix) or k[len(prefix):] in adapter_names}

    def restore(state):
        result=net.load_state_dict(state,strict=False)
        expected_missing={k for k in net.state_dict() if k.startswith("upstream_adapter.")
                          and k.removeprefix("upstream_adapter.") not in adapter_names}
        if result.unexpected_keys or set(result.missing_keys)!=expected_missing:
            raise ValueError("Checkpoint is incompatible with model")

    def write_learning():
        peaks = [row["model_cuda_peak_mib"] for row in metrics if row.get("model_cuda_peak_mib") is not None]
        json_write(args.out/"learning.json",{"teacher":teacher_curve,"student":metrics,
                   "contextual":study.context is not None or inline is not None,"device":str(device),"seed":args.seed,
                   "mode":args.mode,"parameters":module_counts(net,teacher),
                   "cache_feature_width":study.width,"active_gene_tokens":len(study.keep),
                   "complete_input_genes":len(study.axis),"upstream":inline.statistics if inline is not None else None,
                   "architecture":asdict(spec),"optimization":asdict(options),"split":study.split,
                   "validation_groups":len(set(study.prepared.donors[study.validation_mask])),
                   "best_tasks":task_best,"split_manifest":study.prepared.digest,"selection_metric":selection_metric,
                   "best_selection":best_score,"cuda_device":torch.cuda.get_device_name() if device.type=="cuda" else None,
                   "model_cuda_peak_mib":max(peaks,default=None)})

    if args.resume and destination.exists():
        state=torch.load(destination,map_location="cpu",weights_only=True)
        old_contract=dict(state["contract"])
        old_contract["width"]=asdict(V8Config(**old_contract["width"]))
        if "optimization" in old_contract:
            old_contract["optimization"] = asdict(TrainingOptions(**old_contract["optimization"]))
        if old_contract!=contract:
            raise ValueError("Resume checkpoint differs from the active run contract")
        restore(state["model"])
        opt.load_state_dict(state["optimizer"])
        rng.bit_generator.state=state["rng"]
        if args.matched_sampling:
            teacher_rng.bit_generator.state=state["teacher_rng"]
        queues={task:[(study.slices[domain],np.asarray(rows)) for domain,rows in remaining]
                for task,remaining in state["queues"].items()}
        start_step=state["updates"]
        visited=set(state["visited"])
        metrics=state["history"]
        best_score=state["best_score"]
        stale=state["stale"]
        n_seen=state.get("profiles_processed",0)
        n_labels=state.get("observed_target_labels",0)
        task_profiles.update(state.get("task_profiles",{}))
        task_labels.update(state.get("task_labels",{}))
        run_seconds=state.get("run_seconds",0.)
        balance=state.get("gradient_balance",{})
        task_best=state.get("task_best",{})
        compute_seconds=state.get("compute_seconds",0.)
        if args.optimization and "torch_rng" in state:
            torch.set_rng_state(state["torch_rng"])
            if device.type=="cuda":
                torch.cuda.set_rng_state(state["cuda_rng"],device)
        if online:
            online.load_state_dict(state["online_teacher"])
            teacher.load_state_dict(state["ema_teacher"])
            teacher_optimizer.load_state_dict(state["teacher_optimizer"])
        # Recover the progress receipt if the worker exited after the atomic
        # student checkpoint and before the corresponding learning curve write.
        if start_step >= args.updates and metrics:
            write_learning()
    for step in range(start_step,args.updates):
        begin=time.monotonic()
        timing.enabled=step<options.timing_updates
        timing.updates+=int(timing.enabled)
        opt.zero_grad(set_to_none=True)
        for group in opt.param_groups:
            group["lr"]=group["scale"]*args.lr*options.lr_factor(step,args.schedule_updates)
        for micro in range(options.accumulation):
            with timing.phase("target_sampling"):
                panel,pos=sample_batch(study,tasks,queues,rng,options,step*options.accumulation+micro,args.batch)
                row=panel.global_rows[pos]
                ix=study.probes[panel.label][0]
                size=max(1,round(args.targets*options.target_weights.get(panel.task,1.)))
                ix=sample_targets(ix,panel.y,pos,size,rng,options.observed_targets_only)
                observed=panel.y[np.ix_(pos,ix)]
                seen_labels = int(np.isfinite(observed).sum())
                n_labels += seen_labels
                task_labels[panel.task] += seen_labels
                y=torch.as_tensor(observed,device=device)
            with autocast(device):
                x=get_inputs(net,study,row,device,timing)
                with timing.phase("student_forward"):
                    g,z=net.representations(*x,prior_indices=prior,skip_latent=args.mode=="direct",indices=index)
                    q=get_query(net,panel,ix,len(row),device)
                    pred,sigma=net.retrieve(q,g,z,x[3],expression=net.full_expression(x[2],x[3],index),
                        cis=cis_evidence(study,panel,ix,x,device),route="gene" if z is None else "combined")
                    supervised=loss(pred,sigma,y,rank_weight=options.rank_weight,balanced=options.balanced_loss,
                                    rank_min_observations=options.rank_min_observations)
                    if z is not None:
                        lp,ls=net.retrieve(q,g,z,x[3],route="latent")
                        supervised=supervised+.35*loss(lp,ls,y,0.,balanced=options.balanced_loss)
                weight=options.task_weights.get(panel.task,1.)
                penalty=0.
                if timing.enabled or options.weighting=="gradnorm":
                    grad,=torch.autograd.grad(supervised,net.head[1].weight,retain_graph=True)
                    if timing.enabled:
                        task_gradients[panel.task]=F.normalize(grad.detach().flatten().float(),dim=0).cpu()
                if options.weighting=="uncertainty":
                    uncertainty=net.task_uncertainty[task_indices[panel.task]].clamp(-3.,3.)
                    weight=weight*torch.exp(-uncertainty)
                    penalty=.5*uncertainty
                elif options.weighting=="gradnorm":
                    weight*=gradient_balance(panel.task,float(F.softplus(supervised.detach())),
                                             float(grad.float().norm()),balance)
                objective=supervised*weight+penalty
                if teacher is not None and options.jepa_weight>0:
                    with timing.phase("teacher_token_sampling"):
                        ids,domains,values=study.tensors(panel,row,teacher_rng,96,device)
                        eligible=torch.isfinite(values)
                    with timing.phase("teacher_forward"),torch.no_grad():
                        target=teacher.encode(ids,values,domains,eligible).float()
                    with timing.phase("student_alignment"):
                        student=net.aligned(z).float()
                        valid=eligible.any(1)
                        alignment=(1-F.cosine_similarity(student,target,dim=-1)).mean(1)
                        variance=student.mean(1).std(0,unbiased=False)
                        objective=objective+options.jepa_weight*(alignment*valid).sum()/valid.sum().clamp_min(1)
                        objective=objective+.02*F.relu(.15-variance).mean()
            with timing.phase("backward"):
                (objective/options.accumulation).backward()
            if online and micro==0 and options.jepa_weight>0:
                with timing.phase("teacher_update"):
                    teacher_optimizer.zero_grad(set_to_none=True)
                    with autocast(device):
                        teacher_loss=reconstruct_teacher(online,ids,domains,values)
                    teacher_loss.backward()
                    torch.nn.utils.clip_grad_norm_(online.parameters(),options.gradient_clip,error_if_nonfinite=True)
                    teacher_optimizer.step()
                    with torch.no_grad():
                        for shadow,current in zip(teacher.parameters(),online.parameters(),strict=True):
                            shadow.lerp_(current,1-options.ema_decay)
            training.append(float(objective.detach()))
            n_seen+=len(row)
            task_profiles[panel.task] += len(row)
            visited.update(int(k) for k in row)
        with timing.phase("optimizer"):
            torch.nn.utils.clip_grad_norm_(net.parameters(),options.gradient_clip,error_if_nonfinite=True)
            opt.step()
        compute_seconds+=time.monotonic()-begin
        if (step+1)%args.eval_every==0 or step+1==args.updates:
            sync(device)
            entry={"step":step+1,"mean_loss":float(np.mean(training)),
                   "fit_profiles_seen":len(visited),"seconds":time.monotonic()-start,
                   "rna_profiles":n_seen,"observed_target_labels":n_labels,
                   "task_profiles":dict(task_profiles),"task_labels":dict(task_labels),
                   "unique_donors":len(set(study.prepared.donors[list(visited)])),
                   "sampled_phases_seconds":timing.seconds.copy(),"timed_updates":timing.updates,
                   "sampled_task_gradient_cosines":{f"{a}/{b}":float(u@v) for a,u in task_gradients.items()
                                                      for b,v in task_gradients.items() if a<b},
                   "batch_pipeline_profiles_per_second":n_seen/max(compute_seconds,1e-8),
                   "model_cuda_peak_mib":torch.cuda.max_memory_allocated()/2**20 if device.type=="cuda" else None,
                   "adapter_gradients":{k:float(v.grad.float().norm()) for k,v in inline.named_parameters()
                                       if v.grad is not None and k in adapter_names} if inline is not None else {}}
            training.clear()
            entry["validation"]=evaluate(net,study,args,spec,args.mode,device,args.eval_seed)
            primary="gene" if args.mode=="direct" else "combined"
            grouped={}
            for panel in study.slices:
                score=entry["validation"].get(panel.label,{}).get("seen",{}).get(primary,{}).get("rho")
                if score is not None:
                    grouped.setdefault(panel.task,[]).append(score)
            entry["validation_macro"]={k:float(np.mean(q)) for k,q in grouped.items()}
            entry["gpu_hours"]=(run_seconds+time.monotonic()-started)/3600 if device.type=="cuda" else None
            if args.optimization and z is not None:
                entry["latent_diagnostics"]={"mean_donor_variation":float(z.detach().float().mean(1).std(0,unbiased=False).mean()),
                                              "mean_slot_variation":float(z.detach().float().std(1,unbiased=False).mean())}
            scores = selection_scores(entry["validation_macro"])
            entry["selection_scores"] = scores
            selection_score = scores[selection_metric]
            if selection_score is None:
                raise ValueError(f"No finite development score for {selection_metric}")
            if selection_score>best_score:
                stale=0 if selection_score-best_score>.0005 else stale+1
                best_score=selection_score
                atomic_save({"model":model_state(),"axis":list(study.axis),"config":asdict(spec),"step":step+1,
                             "selection":selection_score,"contract":contract},best_path)
            else:
                stale+=1
            if options.task_checkpoints:
                for task,score in entry["validation_macro"].items():
                    if score>task_best.get(task,{}).get("score",-np.inf):
                        path=args.out/f"best-{task}.pt"
                        task_best[task]={"score":score,"step":step+1,"checkpoint":path.name}
                        atomic_save({"model":model_state(),"axis":list(study.axis),"config":asdict(spec),
                                     "step":step+1,"selection":score,"contract":contract},path)
            metrics.append(entry)
            print("student",entry["step"],entry["mean_loss"],entry["fit_profiles_seen"],entry["seconds"],flush=True)
            saved={"model":model_state(),"optimizer":opt.state_dict(),
                         "axis":list(study.axis),"gene_view":study.keep.tolist(),"updates":step+1,"config":asdict(spec),
                         "contract":contract,"rng":rng.bit_generator.state,"visited":sorted(visited),"history":metrics,
                         "teacher_rng":teacher_rng.bit_generator.state,"profiles_processed":n_seen,
                         "task_profiles":dict(task_profiles),"task_labels":dict(task_labels),
                         "compute_seconds":compute_seconds,
                         "observed_target_labels":n_labels,"run_seconds":run_seconds+time.monotonic()-started,
                         "gradient_balance":balance,"task_best":task_best,
                         "torch_rng":torch.get_rng_state(),
                         "cuda_rng":torch.cuda.get_rng_state(device) if device.type=="cuda" else None,
                         "best_score":best_score,"stale":stale,
                         "queues":{task:[(p.domain,i.tolist()) for p,i in queue] for task,queue in queues.items()}}
            if online:
                saved.update({"online_teacher":online.state_dict(),"ema_teacher":teacher.state_dict(),
                              "teacher_optimizer":teacher_optimizer.state_dict()})
            atomic_save(saved,destination)
            write_learning()
            if args.patience and stale>=args.patience and step+1>=args.minimum_updates:
                break
    if best_path.is_file():
        restore(torch.load(best_path,map_location="cpu",weights_only=True)["model"])
    if args.reserved_transfer and not (args.out/"transfer.json").is_file():
        json_write(args.out/"transfer.json",reserved_protein_transfer(net,study,args,spec,device))
    atomic_save({"axis":list(study.axis),"config":asdict(spec),"active_gene_tokens":study.keep.tolist(),
                 "quantiles":torch.from_numpy(study.quantiles),
                 "subsystem_members":torch.from_numpy(study.prior[:spec.latents//2]) if study.prior is not None else None,
                 "contextual":study.context is not None or inline is not None,
                 "upstream":inline.statistics if inline is not None else None,
                 "upstream_delta":{k:v.detach().cpu() for k,v in inline.named_parameters() if v.requires_grad}
                                  if inline is not None else None,
                 "gene":{k:v.cpu() for k,v in net.gene.state_dict().items()},
                 "latent":{k:v.cpu() for k,v in net.states.state_dict().items()}},args.out/"representation.pt")


def module_counts(net, teacher):
    return {"student":sum(p.numel() for p in net.parameters()),"student_trainable":sum(p.numel() for p in net.parameters() if p.requires_grad),
            "teacher":sum(p.numel() for p in teacher.parameters()) if teacher else 0,
            **{name:sum(p.numel() for p in module.parameters()) for name,module in net.named_children()}}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for label in ("prepared","out"):
        p.add_argument("--"+label,type=Path,required=True)
    for label in ("gem","initialize","context","added"):
        p.add_argument("--"+label,type=Path)
    p.add_argument("--inline-weights",type=Path)
    p.add_argument("--context-projection",type=int)
    p.add_argument("--adaptation",choices=("frozen","lora","partial","full"),default="lora")
    p.add_argument("--lora-rank",type=int,default=8)
    p.add_argument("--lora-gain",type=float,default=2.)
    p.add_argument("--lora-targets",choices=("qv","attention","attention-ffn"),default="qv")
    p.add_argument("--adapt-layers",type=int,default=2)
    p.add_argument("--device",default="cpu")
    p.add_argument("--mode",choices=("jepa","direct","latent"),default="jepa")
    p.add_argument("--width",type=int,default=192)
    p.add_argument("--heads",type=int,default=6)
    p.add_argument("--latents",type=int,default=96)
    p.add_argument("--blocks",type=int,default=4)
    p.add_argument("--ffn-ratio",type=int,default=4)
    p.add_argument("--dropout",type=float,default=0.)
    p.add_argument("--optimization",type=Path)
    p.add_argument("--split",choices=("inner","outer"),default="outer")
    p.add_argument("--eval-seed",type=int)
    p.add_argument("--reserved-transfer",action="store_true")
    p.add_argument("--separate-assays",action="store_true")
    p.add_argument("--panel-scope",type=Path,help="JSON array of frozen panel names")
    p.add_argument("--evaluation-scope",type=Path,help="JSON array of frozen development panel names")
    p.add_argument("--selection-metric", choices=("overall","metabolite","lipid","metabolism"), default="overall")
    p.add_argument("--target-strata", type=Path)
    p.add_argument("--max-genes",type=int)
    p.add_argument("--batch",type=int,default=12)
    p.add_argument("--targets",type=int,default=48)
    p.add_argument("--updates",type=int,default=1800)
    p.add_argument("--schedule-updates",type=int)
    p.add_argument("--minimum-updates",type=int,default=0)
    p.add_argument("--patience",type=int,default=0)
    p.add_argument("--matched-sampling",action="store_true",
                   help="Keep data/target draws identical across direct and teacher-guided arms")
    p.add_argument("--lr",type=float,default=.0005)
    p.add_argument("--teacher-updates",type=int,default=700)
    p.add_argument("--eval-every",type=int,default=450)
    p.add_argument("--eval-rows",type=int)
    p.add_argument("--eval-targets",type=int,default=128)
    p.add_argument("--threads",type=int,default=6)
    p.add_argument("--seed",type=int,default=3019)
    p.add_argument("--resume",action="store_true")
    args=p.parse_args()
    if args.context is not None and args.inline_weights is not None:
        p.error("Choose either a frozen cache or inline BulkFormer")
    if args.reserved_transfer and (args.split!="outer" or args.eval_every<args.updates or args.patience):
        p.error("Reserved transfer requires a locked outer confirmation schedule")
    if args.optimization is not None:
        args.optimization=TrainingOptions(**json.loads(args.optimization.read_text()))
    args.target_strata = json.loads(args.target_strata.read_text()) if args.target_strata else {}
    args.eval_seed=args.seed if args.eval_seed is None else args.eval_seed
    args.schedule_updates=args.schedule_updates or args.updates
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True,exist_ok=True)
    spec=V8Config(args.width,args.latents,args.heads,2,args.blocks,ffn_ratio=args.ffn_ratio,dropout=args.dropout)
    panel_scope=json.loads(args.panel_scope.read_text()) if args.panel_scope else None
    data=Study(args.prepared,args.gem,args.eval_seed,args.eval_targets,args.context,args.added,args.max_genes,args.split,
               separate_assays=args.separate_assays,panel_scope=panel_scope,
               joint_donor_teacher=bool(args.optimization and args.optimization.joint_donor_teacher))
    if args.evaluation_scope:
        data.evaluation_scope = set(json.loads(args.evaluation_scope.read_text()))
        if not data.evaluation_scope or not data.evaluation_scope <= {p.label for p in data.slices if len(p.dev)}:
            p.error("Evaluation scope must identify eligible loaded panels")
    print("V8 development",len(data.slices),len(data.rows),asdict(spec),flush=True)
    train(data,args,spec,torch.device(args.device))


if __name__=="__main__":
    main()
