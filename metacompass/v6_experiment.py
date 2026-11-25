"""Train and lock standalone metabolic predictors on complete study passes."""
import argparse
import hashlib
import json
import os
import resource
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from metacompass.v5_data import CAMP_DEVELOPMENT, CAMP_EXTERNAL, V5Data, rank_expression
from metacompass.v5_experiment import _support, correlations
from models.metabolic_v6 import MetabolicPredictor, reaction_ports


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def hash_axis(labels):
    return hashlib.sha256("\0".join(map(str, labels)).encode()).hexdigest()


def aligned(cohort, keys):
    indices = {k: j for j, k in enumerate(keys)}
    y = np.full((len(cohort.x), len(keys)), np.nan, np.float32)
    if cohort.y is not None:
        for j, k in enumerate(cohort.target_keys):
            if k in indices:
                y[:, indices[k]] = cohort.y[:, j]
    return y


def cohorts(data, extra):
    base = [data.camp(s, load_labels=True) for s in CAMP_DEVELOPMENT] + [data.ccle()]
    if extra:
        from metacompass.v6_corpus import load_extra
        base.extend(load_extra(data))
    samples = [str(i) for c in base for i in c.sample_ids]
    if len(set(samples)) != len(samples):
        raise ValueError("Duplicated development sample identifier")
    return base


def scored_targets(y, prediction):
    if not np.isfinite(prediction).all():
        raise ValueError("Non-finite prediction")
    seen = np.isfinite(y)
    variable = np.max(np.where(seen, y, -np.inf), axis=0) > np.min(np.where(seen, y, np.inf), axis=0)
    valid = (seen.sum(0) >= 8) & variable
    scores = correlations(y, prediction)
    return np.where(valid, np.nan_to_num(scores), np.nan)


def historical_queries(data, scoring=False):
    from metacompass.v6_gbm import cohort
    historical = [data.camp(name, load_labels=scoring, scoring=scoring) for name in CAMP_EXTERNAL]
    return [c for c in historical if len(c.x)] + [cohort(data, scoring=scoring)]


def view(x, kind):
    if kind == "rank":
        return rank_expression(x)[0]
    if kind == "robust":
        median = np.nanmedian(x, axis=1, keepdims=True)
        mad = np.nanmedian(np.abs(x - median), axis=1, keepdims=True)
        return np.clip((x - median) / np.maximum(mad * 1.4826, .01), -8, 8)
    raise ValueError(kind)


def fit_scale(values):
    measured = np.isfinite(values)
    n = measured.sum(0)
    center = np.nansum(values, axis=0) / n.clip(1)
    variance = np.nansum(np.square(values - center), axis=0) / n.clip(1)
    keep = (n >= .60 * len(values)) & (variance > 1e-7)
    return center.astype("f"), np.maximum(np.sqrt(variance), .02).astype("f"), keep


def apply_scale(x, scale):
    center, spread, keep = scale
    return np.where(keep & np.isfinite(x), np.clip((x-center)/spread, -6, 6), 0).astype("f")


def batches(source, batch_size, rng, balance=False):
    blocks = []
    for name in np.unique(source):
        indices = np.flatnonzero(source == name)
        rows = rng.permutation(indices)
        if balance:
            target = int(np.sqrt(len(indices) * max(np.unique(source, return_counts=True)[1])))
            rows = np.concatenate([rows, rng.choice(indices, target - len(rows), replace=True)])
        blocks.extend(np.array_split(rows, int(np.ceil(len(rows)/batch_size))))
    return [blocks[i] for i in rng.permutation(len(blocks))]


def masked_loss(pred, targets):
    seen = torch.isfinite(targets)
    y = torch.nan_to_num(targets - .5)
    n = seen.sum(0).clamp_min(1)
    p = (pred - (pred * seen).sum(0)/n) * seen
    y = (y - y.sum(0)/n) * seen
    covariance = (p*y).sum(0)
    scale = (p.square().sum(0) + .015).sqrt() * (y.square().sum(0) + .015).sqrt()
    enough = (n >= 4) & (y.square().sum(0) > 1e-5)
    corr = (covariance / scale * enough).sum() / enough.sum().clamp_min(1)
    return (p-y).square().sum() / seen.sum().clamp_min(1) - .075 * corr


def move(model, x, px, pm, rows, device, return_state=False, expert=0):
    return model(x[rows].to(device), px[rows].to(device) if px is not None else None,
                 pm[rows].to(device) if pm is not None else None, return_state=return_state, expert=expert)


def train(args, config, data, fit, queries, keys, mode, seed, epochs, out):
    fold = queries[0].name if args.stage == "develop" else "all"
    tag = f"{mode}-{args.view}-{fold}-{seed}"
    progress = out / (tag + ".pt")
    table = out / (tag + ".csv")
    preds = out / (tag + ".npz")
    start = time.perf_counter()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    raw = np.concatenate([c.x for c in fit])
    qraw = np.concatenate([c.x for c in queries])
    pre_raw, pre_query = raw, qraw
    genes = list(data.axis["genes"])
    if "wide" in mode:
        from metacompass.v6_baselines import wide_inputs
        wide = wide_inputs(data, fit + queries)
        vocabulary = sorted(set(data._ccle.genes) | set(genes))
        curated = set(genes)
        extra = [i for i,gene in enumerate(vocabulary) if gene not in curated]
        genes.extend(vocabulary[i] for i in extra)
        raw = np.column_stack((raw,np.concatenate([c.x[:,extra] for c in wide[:len(fit)]])))
        qraw = np.column_stack((qraw,np.concatenate([c.x[:,extra] for c in wide[len(fit):]])))
    source = np.concatenate([np.repeat(c.name, len(c.x)) for c in fit])
    y = np.concatenate([aligned(c, keys) for c in fit])
    support = _support(y, source)[0]
    observed = np.isfinite(y)
    x = view(raw, args.view)
    scale = fit_scale(x)
    experts = "experts" in mode
    sources = sorted(set(source))
    source_index = {name: i for i, name in enumerate(sources)}
    source_scales = [fit_scale(x[source == s]) for s in sources] if experts else []
    availability = np.array([observed[source == s].sum(0) >= 2 for s in sources])
    if experts:
        scaled = np.empty_like(x)
        for s, source_scale in zip(sources, source_scales):
            scaled[source == s] = apply_scale(x[source == s], source_scale)
        x = torch.from_numpy(scaled)
    else:
        x = torch.from_numpy(apply_scale(x, scale))
    qview = view(qraw, args.view)
    query_views = [torch.from_numpy(apply_scale(qview, s)) for s in (source_scales or [scale])]
    slices = np.cumsum([0, *[len(c.x) for c in queries]])
    px = pm = qpx = qpm = encoder = None
    if mode.startswith("pre"):
        from metacompass.v6_pretrain import transform, load_encoder
        encoder = load_encoder(args.pretrained, axis=data.axis)
        px, pm = map(torch.from_numpy, transform(pre_raw))
        qpx, qpm = map(torch.from_numpy, transform(pre_query))
    local = "mlp" not in mode
    ports = reaction_ports(data, keys) if local else ()
    if mode.endswith("shuffled"):
        target, gene, weight = ports
        permutation = np.random.default_rng(901).permutation(len(data.axis["genes"]))
        ports = target, permutation[gene], weight
    model = MetabolicPredictor(x.shape[1], len(keys), ports, width=args.width or config["width"],
                               pretrained=encoder, local=local, joint="joint" in mode, sources=len(sources) if experts else 0).to(args.device)
    lr = config["lr"]
    params = [p for name, p in model.named_parameters() if not name.startswith("pretrained.")]
    groups = [{"params": params, "lr": lr}]
    if encoder is not None:
        groups.append({"params": encoder.parameters(), "lr": lr * .12})
    optimizer = torch.optim.AdamW(groups, weight_decay=config["decay"])
    yt = torch.from_numpy(y)
    spec = dict(keys=hash_axis(keys), genes=hash_axis(genes),
                fit={c.name: hash_axis(c.sample_ids) for c in fit},
                labels=hashlib.sha256(y.tobytes()).hexdigest(), inputs=hashlib.sha256(raw.tobytes()).hexdigest(),
                query={c.name: hash_axis(c.sample_ids) for c in queries},
                query_input=hashlib.sha256(qraw.tobytes()).hexdigest(),
                graph=data.corpus_hashes["network"], config=config, view=args.view,
                width=args.width or config["width"], seed=seed, mode=mode, balance=args.balance,
                pretrained=digest(args.pretrained) if encoder is not None else None)
    old = None
    curve = []
    all_preds = {"keys": np.array(keys), "support": support}
    updates = 0
    elapsed = 0.
    first = 1
    if args.resume and progress.exists():
        old = torch.load(progress, map_location="cpu", weights_only=False)
        if spec != old["spec"]:
            raise ValueError(f"Input or configuration differs from checkpoint {tag}")
        model.load_state_dict(old["model"])
        optimizer.load_state_dict(old["optimizer"])
        rng.bit_generator.state = old["rng"]
        torch.set_rng_state(old["torch_rng"])
        if args.device == "cuda":
            torch.cuda.set_rng_state_all(old["device_rng"])
        if args.device == "mps":
            torch.mps.set_rng_state(old["device_rng"])
        first = old["epoch"] + 1
        curve, updates, elapsed, all_preds = old["curve"], old["updates"], old["seconds"], old["forecasts"]
    for epoch in range(first, epochs+1):
        model.train()
        losses = []
        order = batches(source, config["batch_size"], rng, args.balance)
        for rows in order:
            prediction, state = move(model, x, px, pm, rows, args.device, return_state=True, expert=source_index[source[rows[0]]] if experts else 0)
            target = yt[rows].to(args.device)
            loss = masked_loss(prediction, target)
            if model.joint:
                loss = loss + model.cross_modal_loss(state, target)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.detach()))
            updates += 1
        row = dict(fold=fold, mode=mode, seed=seed, epoch=epoch, updates=updates,
                   loss=np.mean(losses), instances=epoch*sum(map(len, order)), unique_samples=len(x),
                   feature_count=int(scale[2].sum()), parameters=sum(p.numel() for p in model.parameters()))
        if epoch in config["check_epochs"] or epoch == epochs:
            model.eval()
            with torch.no_grad():
                forecasts = []
                for j, qx in enumerate(query_views):
                    forecasts.append(np.concatenate([
                        move(model, qx, qpx, qpm, slice(i,i+64), args.device, expert=j).cpu().numpy()
                        for i in range(0,len(qx),64)]))
                if experts:
                    p = (np.asarray(forecasts) * availability[:,None,:]).sum(0) / availability.sum(0).clip(1)
                else:
                    p = forecasts[0]
                p = p.astype(np.float32)
            for j, cohort in enumerate(queries):
                pred = p[slices[j]:slices[j+1]]
                all_preds["ids__"+cohort.name] = np.array(cohort.sample_ids, dtype=str)
                key = f"e{epoch}__{cohort.name}" if args.stage=="develop" else f"{mode}__{cohort.name}"
                all_preds[key] = pred
                if cohort.y is not None:
                    scores = scored_targets(aligned(cohort, keys), pred)
                    row["spearman"] = float(np.nanmedian(scores[support]))
        curve.append(row)
        if epoch % 4 == 0 or epoch == epochs:
            seconds = elapsed+time.perf_counter()-start
            device_rng = None
            if args.device == "cuda":
                device_rng = torch.cuda.get_rng_state_all()
            if args.device == "mps":
                device_rng = torch.mps.get_rng_state()
            payload = dict(spec=spec, model=model.state_dict(), optimizer=optimizer.state_dict(),
                           epoch=epoch, updates=updates, rng=rng.bit_generator.state, torch_rng=torch.get_rng_state(),
                           device_rng=device_rng, seconds=seconds, curve=curve, forecasts=all_preds,
                           scale=scale, source_scales=source_scales, availability=availability, target_keys=keys, genes=genes)
            temp = progress.with_suffix(".pt.tmp")
            torch.save(payload, temp)
            os.replace(temp, progress)
            pd.DataFrame(curve).to_csv(table, index=False)
    np.savez_compressed(preds, **all_preds)
    audit = {"configuration":spec, "device":args.device, "seconds":elapsed+time.perf_counter()-start,
             "peak_process_rss_bytes":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
             "rss_unit_source":"bytes on Darwin, KiB on Linux", "unique_per_epoch":{c.name:len(c.x) for c in fit},
             "instances_per_epoch":{c.name: int(np.sqrt(len(c.x)*max(len(t.x) for t in fit))) if args.balance else len(c.x)
                                    for c in fit}, "observations":dict(zip(keys, observed.sum(0).tolist())), "state_sha256":digest(progress),
             "forecasts_sha256":digest(preds), "updates":updates}
    save_json(out/(tag+".json"), audit)
    print(tag, "updates",updates,"seconds",round(audit["seconds"],1),flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["develop","forecast"])
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--config",type=Path,default=Path("configs/metabolic_v6.json"))
    p.add_argument("--modes",nargs="+",choices=["mlp","gem","shuffled","pre-gem","pre-mlp","pre-shuffled","joint-gem","joint-mlp","joint-shuffled","pre-joint-gem","pre-joint-mlp","pre-joint-shuffled","experts","pre-experts","experts-mlp","pre-experts-mlp","experts-shuffled","pre-experts-shuffled","joint-experts","wide-gem","wide-mlp","wide-shuffled","pre-wide-gem","pre-wide-mlp","pre-wide-shuffled"],default=["gem"])
    p.add_argument("--view",choices=["rank","robust"],default="rank")
    p.add_argument("--epochs",type=int,default=32)
    p.add_argument("--width",type=int)
    p.add_argument("--seeds",nargs="+",type=int,default=[3019])
    p.add_argument("--folds",nargs="+",choices=CAMP_DEVELOPMENT,default=list(CAMP_DEVELOPMENT))
    p.add_argument("--initial-corpus",action="store_true",help="Use only the v5 development cohorts during initial screens")
    p.add_argument("--balance",action="store_true")
    p.add_argument("--resume",action="store_true")
    p.add_argument("--device",choices=["cpu","mps","cuda"],default="cpu")
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--pretrained",type=Path)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    config = json.loads(args.config.read_text())
    data = V5Data("data/v3")
    development = cohorts(data, not args.initial_corpus)
    keys = sorted({k for c in development for k in c.target_keys})
    args.out.mkdir(parents=True,exist_ok=True)
    trials = [([c for c in development if c.name!=s], [next(c for c in development if c.name==s)])
              for s in args.folds] if args.stage=="develop" else [
                  (development,historical_queries(data))]
    for fit, queries in trials:
        for mode in args.modes:
            for seed in args.seeds:
                train(args, config, data, fit, queries, keys, mode, seed, args.epochs, args.out)


if __name__ == "__main__":
    main()
