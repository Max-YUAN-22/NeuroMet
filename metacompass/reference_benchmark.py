"""Cancer-held-out encoder factorial with matched RNA and protein objectives."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from data_pipeline.download import file_digest
from data_pipeline.research import patient_id, read_pairs, registry_at, study_eligible
from metacompass.cancer_generalization import (anchored_ridge, cancer_partitions, pathway_rank_inputs,
                                                rna_fingerprint, validate_foundation, vector_spearman)
from metacompass.foundation import git_revision, inputs, load_foundation
from metacompass.protein import seed_everything, statistics, write_json
from metacompass.proteomic_transfer import crossfit_residual, normalize_protein
from metacompass.structured_training import module_values, optimize, panels, rna_tokens
from metacompass.training_runtime import atomic_save
from models.compass_adapter import resolve_device
from models.proteomic_transfer import masked_huber, paired_contrastive
from models.reference_metabolic import ReferenceStudent
from models.research import incidence
from models.structured_interaction import StructuredProteinTeacher, StructuredStudent, normalized_membership


def build_panels(root, registry):
    genes, paths, masks, digest = panels(root, registry)
    path = root / "configs/reaction_modules.json"
    modules = json.loads(path.read_text())["reactions"]
    reaction = incidence([entry["genes"] for entry in modules], genes)
    connections = (masks[-1] @ reaction.T == reaction.sum(1)).float()
    if not connections.any(0).all():
        raise ValueError("A reviewed reaction is outside the pathway panel")
    return genes, paths, masks, (torch.cat((masks[0], reaction)), torch.cat((masks[1], connections), 1), masks[-1]), {
        "program_sha256": digest, "reaction_sha256": file_digest(path)}


def require_same_panel(first, second):
    """Reconcile a citation correction without allowing a graph change."""
    original_sha256 = "edf3be2400367dede2aa25a2c8d533f21794a49d471f068e47f46e969b68fd44"
    verified_sha256 = "cea03cec3d0680907cf3e5ce5580058a56ab5d4e65cd103b6ea8220a450300fe"
    expected = {original_sha256, verified_sha256}
    for k, value in second.items():
        if value == first[k]:
            continue
        if k != "reaction_sha256" or {value, first[k]} != expected:
            raise ValueError(f"Reference inputs changed: {k}")


def prepare(root, output, cfg, fold, foundation_path, device, expected=None, *,
            development_only=False, with_prefix=False, include_tokens=True):
    registry, digest = registry_at(root)
    genes, paths, masks, dynamic, provenance = build_panels(root, registry)
    raw = root / "data/raw"
    studies = {n: s for n, s in study_eligible(root, raw).items() if s.patients}
    plan = json.loads((root / "configs/generalization/protein.json").read_text())
    held, reserve = plan["folds"][fold], plan["reserved"]
    ck = torch.load(foundation_path, weights_only=True, map_location="cpu")
    validate_foundation(ck, held, reserve, studies)
    tower = load_foundation(ck, registry, digest, device).eval().requires_grad_(False) if include_tokens else None
    if with_prefix and not include_tokens:
        raise ValueError("Prefix extraction requires Foundation tokens")
    studies = {n:s for n,s in studies.items() if n not in reserve}
    pairs = read_pairs(raw, studies, genes, rna_only=held if development_only else ())
    fingerprints = {rna_fingerprint(row) for n in held for row in pairs[n][0]}
    exposed = set(ck["exposed_patient_ids"])
    for n in ck["sources"]["counts"]:
        if any(patient_id(p) in exposed and rna_fingerprint(row) in fingerprints
               for p, row in zip(studies[n].patients, pairs[n][0], strict=True)):
            raise ValueError("Outer RNA profile exposed in Stage A")
    dev, outer, dup = cancer_partitions(studies, {k: v[0] for k,v in pairs.items()}, held, reserve, cfg)
    fit_rows = np.concatenate([np.log2(1 + pairs[k][0][x["train"]]) for k,x in dev.items()])
    center, scale, _ = statistics(fit_rows)
    data = {"train": {}, "validation": {}, "test": {}}
    rng = np.random.default_rng(cfg["split_seed"])
    for n, (rawrna, y) in pairs.items():
        x, seen = inputs(rawrna, torch.as_tensor(center, dtype=torch.float32), torch.as_tensor(scale, dtype=torch.float32))
        hold = torch.as_tensor(rng.random(x.shape) < cfg["mask_fraction"]) & seen
        is_dev = n in dev
        if development_only and not is_dev:
            continue
        if include_tokens:
            full = rna_tokens(tower, ck, rawrna, masks[-1], cfg["batch_size"], device, with_prefix=with_prefix)
        if is_dev:
            fit = dev[n]["train"]
            yz = normalize_protein(y[fit], y, cfg["min_protein_samples"])
            splits = dev[n]
        else:
            cis, coverage = anchored_ridge(rawrna, pairs, dev, cfg)
            yz = np.where(coverage >= cfg["min_development_studies"], y, np.nan)
            splits = {"test": outer[n]}
        if include_tokens:
            masked_raw = np.where(hold.numpy(), np.nan, rawrna)
            # Recompute the prior frozen context on the same visible genes, preventing identity shortcuts.
            masked = rna_tokens(tower, ck, masked_raw, masks[-1], cfg["batch_size"], device, with_prefix=with_prefix)
            if with_prefix:
                full, full_prefix = full
                masked, masked_prefix = masked
        for part, ix in splits.items():
            d = {"x": x[ix], "seen": seen[ix], "mask": hold[ix], "protein": torch.as_tensor(yz[ix])}
            if include_tokens:
                d.update(rna=full[ix], masked=masked[ix])
            if with_prefix:
                d.update(rna_prefix=full_prefix[ix], masked_prefix=masked_prefix[ix])
            if part == "train":
                residual = crossfit_residual(x[ix].numpy().copy(), yz[ix], cfg["split_seed"], cfg["ridge_penalty"])
                d["residual"] = torch.as_tensor(residual)
            elif part == "test":
                d["cis"] = torch.as_tensor(cis[ix], dtype=torch.float32)
            data[part][n] = d
    meta = {"cancer": fold, "foundation_sha256": file_digest(foundation_path), "registry_sha256": digest,
            **provenance, "duplicates": dup, "sources": {n: {m: s.report[m]["sha256"] for m in ("rna","protein")}
                                                         for n,s in studies.items()},
            "counts": {"train": {n: len(s["train"]) for n,s in dev.items()},
                       "validation": {n: len(s["validation"]) for n,s in dev.items()},
                       "test": {n: len(s) for n,s in outer.items()}}}
    atomic = {"center": torch.as_tensor(center, dtype=torch.float32), "scale": torch.as_tensor(scale, dtype=torch.float32), "meta": meta, "cfg": cfg}
    if expected is None:
        atomic_save(atomic, output / "preprocessing.pt")
    else:
        require_same_panel(expected["meta"], meta)
        if not all(torch.equal(atomic[k], expected[k]) for k in ("center", "scale")):
            raise ValueError("Resume changes the fitted RNA normalization")
    return data, paths, masks, dynamic, meta


def run(root, out, fold, foundation, cfg_path, device, author=None, resume=False):
    cfg = json.loads(cfg_path.read_text())
    cfg["seed"] = cfg["seeds"][0]
    device = resolve_device(device)
    seed_everything(cfg["seed"], cfg["threads"])
    out.mkdir(parents=True, exist_ok=resume)
    loaded, previous = {}, None
    if resume:
        previous = torch.load(out / "preprocessing.pt", weights_only=True, map_location="cpu")
        if previous["cfg"] != cfg or previous["meta"]["foundation_sha256"] != file_digest(foundation):
            raise ValueError("Resumed run requires the same configuration and foundation")
        loaded = json.loads((out / "model_runs.json").read_text())
    data, paths, masks, dynamic, meta = prepare(root, out, cfg, fold, foundation, device, previous)
    membership = masks[-1].to(device)
    width = cfg["width"]
    indices = {key:i for i,key in enumerate(data["train"])}
    path_width = next(iter(data["train"].values()))["rna"].shape[-1]
    teacher = StructuredProteinTeacher(*masks, width, 2).to(device)

    def teacher_loss(study, ix, d, rng, train):
        y = d["protein"][ix].to(device)
        held = torch.as_tensor(rng.random(y.shape) < cfg["mask_fraction"], device=device) & y.isfinite()
        value = masked_huber(teacher(y, y.isfinite() & ~held), y.masked_fill(~held, torch.nan))
        return value, {}

    if "teacher" in loaded:
        result = load_completed(teacher, "teacher", loaded["teacher"], out)
    else:
        result = optimize("teacher", teacher, data, teacher_loss, {**cfg, "epochs": cfg["teacher_epochs"]}, device, out)
    results = {"teacher": result}
    freeze = teacher.eval().requires_grad_(False)
    for group in ("train","validation"):
        for d in data[group].values():
            with torch.no_grad():
                rows = [freeze.encode(y.to(device), y.isfinite().to(device))
                        for y in d["protein"].split(cfg["batch_size"])]
            d["teacher"], d["teacher_mask"], d["teacher_global"] = (torch.cat(x).cpu() for x in zip(*rows, strict=True))

    aggregate, details = [], []
    for seed in cfg["seeds"]:
        seedcfg = {**cfg, "seed": seed}
        for kind in ("historical", "fixed", "sparse", "dynamic"):
            for mode in (("paired",) if kind == "historical" else ("rna", "paired")):
                seed_everything(seed, cfg["threads"])
                name = f"{kind}_{mode}_{seed}"
                net = (StructuredStudent(path_width, normalized_membership(masks[-1].T), len(indices), width, 7)
                       if kind == "historical" else ReferenceStudent(dynamic, path_width, width, cfg["layers"],
                                                                     len(indices), kind)).to(device)
                def lossfn(study, ix, d, rng, train):
                    masked = d["mask"][ix].to(device)
                    x, seen, hist = [d[key][ix].to(device) for key in ("x","seen","rna")]
                    terms = hist if kind == "historical" else net.tokens(x, seen, hist)
                    losses = {}
                    if kind != "historical":
                        h = net.tokens(x.masked_fill(masked, 0), seen & ~masked, d["masked"][ix].to(device))
                        losses["rna"] = masked_huber(net.encoder.reconstruct(h), x.masked_fill(~masked, torch.nan))
                    if mode == "rna":
                        return losses["rna"], losses
                    pred = net(terms, indices[study]) if kind == "historical" else net.predict(terms, indices[study])
                    a, r, p, z = pred
                    y = d["protein"][ix].to(device)
                    losses["abundance"] = masked_huber(a, y)
                    if train:
                        losses.update(residual=masked_huber(r, d["residual"][ix].to(device)),
                                      program=masked_huber(p, module_values(y, membership[-7:])),
                                      global_alignment=paired_contrastive(z, d["teacher_global"][ix].to(device), .2),
                                      local_alignment=masked_huber(net.protein_tokens(terms), d["teacher"][ix].to(device)
                                           .masked_fill(~d["teacher_mask"][ix].to(device)[...,None], torch.nan)))
                        value = (losses["abundance"] + .5 * losses["residual"] + .25 * losses["program"]
                                 + .1 * losses["global_alignment"] + .25 * losses["local_alignment"])
                        return value + .3 * losses.get("rna", 0), losses
                    return losses["abundance"], losses

                results[name] = (load_completed(net, name, loaded[name], out) if name in loaded
                                 else optimize(name, net, data, lossfn, seedcfg, device, out))
                align = validation_alignment(net, data, indices, kind, mode, device)
                results[name].update(align)
                if mode == "paired":
                    with torch.no_grad():
                        for study, d in data["test"].items():
                            a, r, p = predict(net, d, kind, indices, device, cfg["batch_size"])
                            score(study, name, d, a, r, p, masks[-1], paths, aggregate, details)
                write_json(out / "model_runs.json", results)
    if author:
        from metacompass.t2p_adapter import train_t2p
        for seed in cfg["seeds"]:
            a, fitted = train_t2p(data, author, {**cfg, "seed": seed}, out, device)
            name = f"official_t2p_adapter_{seed}"
            results[name] = fitted
            for n, predicted in a.items():
                # Direct prediction and its increment relative to the common cis prediction.
                d = data["test"][n]
                score(n, name, d, predicted, None, None, masks[-1], paths, aggregate, details)
    pd.DataFrame(aggregate).to_csv(out / "summary.csv", index=False)
    pd.DataFrame(details).to_csv(out / "details.csv", index=False)
    write_json(out / "model_runs.json", results)
    write_json(out / "run.json", {**meta, "config_sha256": file_digest(cfg_path), "device": device,
                                 "git": git_revision(root), "torch": str(torch.__version__),
                                 "preprocessing_sha256": file_digest(out / "preprocessing.pt")})


def load_completed(model, name, record, output):
    path = output / f"{name}.pt"
    if file_digest(path) != record["sha256"]:
        raise ValueError(f"Resumed checkpoint hash mismatch for {name}")
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    return record


@torch.no_grad()
def validation_alignment(net, data, indices, kind, mode, device):
    if mode == "rna":
        return {}
    net.eval()
    rows = []
    for n, d in data["validation"].items():
        terms = d["rna"].to(device)
        if kind != "historical":
            terms = net.tokens(d["x"].to(device), d["seen"].to(device), terms)
        output = net(terms, indices[n]) if kind == "historical" else net.predict(terms, indices[n])
        s, t = (torch.nn.functional.normalize(x, dim=-1) for x in (output[-1], d["teacher_global"].to(device)))
        sim = s @ t.T
        rows.append([float(sim.diag().mean()), float((sim.argmax(1) == torch.arange(len(sim), device=device)).float().mean()),
                     1 / len(sim)])
    return dict(zip(("paired_cosine", "top1_retrieval", "random_top1"), np.mean(rows, axis=0), strict=True))


def predict(net, d, kind, indices, device, batch):
    rows = []
    net.eval()
    for start in range(0, len(d["rna"]), batch):
        k = slice(start, start + batch)
        h = d["rna"][k].to(device)
        if kind != "historical":
            h = net.tokens(d["x"][k].to(device), d["seen"][k].to(device), h)
        vals = [net(h, j) if kind == "historical" else net.predict(h, j) for j in indices.values()]
        rows.append([torch.stack(v).mean(0).cpu() for v in list(zip(*vals, strict=True))[:3]])
    return [torch.cat(v) for v in zip(*rows, strict=True)]


def score(study, name, d, a, r, p, membership, paths, aggregate, details):
    y, cis = d["protein"].numpy(), d["cis"].numpy()
    mask = membership.numpy().astype(int)
    from scipy.stats import rankdata
    obs = np.isfinite(y)
    ranked = [rankdata(np.where(obs, h, np.nan), axis=0, nan_policy="omit") for h in (y, cis, a.numpy())]
    residual = ranked[0] - ranked[1]
    variants = {"cis": cis, "direct": a.numpy()}
    if r is not None:
        variants["cis_plus_residual"] = cis + r.numpy()
    context = {"study": study, "model": name}
    for mode, prediction in variants.items():
        gene, n = vector_spearman(y, [prediction], 10)
        inp, _ = pathway_rank_inputs(y, [prediction], mask, .5)
        path, support = vector_spearman(inp[0], inp[1:], 10)
        aggregate.append({**context, "output": mode, "gene_rho": np.nanmean(gene[0]),
                          "path_rho": np.nanmean(path[0,:-7]), "program_rho": np.nanmean(path[0,-7:]),
                          "genes_scored": np.isfinite(gene[0]).sum()})
        details.extend({**context, "output": mode, "pathway": x["id"], "rho": h, "patients": k}
                       for x,h,k in zip(paths,path[0],support,strict=True))
    res_score, support = vector_spearman(residual, [r.numpy() if r is not None else ranked[2] - ranked[1]], 10)
    aggregate.append({**context, "output": "residual_rank_probe", "gene_rho": np.nanmean(res_score[0]),
                      "genes_scored": np.isfinite(res_score[0]).sum()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("output","foundation","config"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--cancer", choices=("PDAC","GBM"), required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--author", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run(Path(__file__).resolve().parents[1], args.output, args.cancer, args.foundation, args.config, args.device, args.author, args.resume)
