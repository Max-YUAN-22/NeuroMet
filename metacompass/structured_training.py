"""Train hierarchical protein representations and label-free immunometabolic interaction."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from data_pipeline.download import file_digest
from data_pipeline.research import patient_id, read_pairs, registry_at
from data_pipeline.stage_b import split_approval
from metacompass.cancer_generalization import cancer_partitions, pathway_rank_inputs, vector_spearman
from metacompass.foundation import git_revision, inputs, load_foundation
from metacompass.protein import seed_everything, write_json
from metacompass.proteomic_transfer import (crossfit_residual, fit_cis_ridge, grouped_batches,
                                           normalize_protein, predict_cis)
from metacompass.structured_data import cptac_immune, study_pool
from metacompass.clinical_research import overlap_prior
from metacompass.training_runtime import atomic_save, memory_sample, snapshot, synchronize
from models.compass_adapter import resolve_device
from models.proteomic_transfer import ProteinTeacher, masked_huber, paired_contrastive
from models.research import incidence
from models.structured_interaction import (InteractionEncoder, StructuredProteinTeacher, StructuredStudent,
                                           count_parameters, normalized_membership)


def panels(root, registry):
    path = root / "configs/ici_metabolic_programs.json"
    programs = json.loads(path.read_text())["programs"]
    genes = list(registry["genes"])
    genes.extend(sorted({gene for p in programs for gene in p["genes"]} - set(genes)))
    pathways = registry["pathways"] + programs
    # Complete EC classes plus curated functional modules. An EC module contributes
    # only if all its members belong to the target pathway.
    modules = [members for key, members in registry["enzymes"].items() if "-" not in key]
    modules.extend(p["genes"] for p in programs)
    path_gene = incidence([p["genes"] for p in pathways], genes)
    module_gene = incidence(modules, genes)
    path_module = (path_gene @ module_gene.T == module_gene.sum(1)).float()
    return genes, pathways, (module_gene, path_module, path_gene), file_digest(path)


def module_values(x, mask):
    observed = x.isfinite()
    n = observed.float() @ mask.T
    total = torch.nan_to_num(x, nan=0.) @ mask.T
    enough = n >= (mask.sum(1) * .5).ceil().clamp_min(2)
    return (total / n.clamp_min(1)).masked_fill(~enough, torch.nan)


def rna_modules(x, membership):
    # Two channels preserve the program measurement and its RNA coverage.
    observed = x.isfinite()
    values = torch.nan_to_num(x.log1p(), nan=0.)
    n = observed.float() @ membership.T
    level = (values @ membership.T) / n.clamp_min(1)
    return torch.stack((level, n / membership.sum(1)), dim=-1)


def rna_tokens(tower, foundation, x, membership, batch, device, *, with_prefix=False):
    values, measured = inputs(x[:, :len(foundation["rna_location"])], foundation["rna_location"], foundation["rna_scale"])
    result, prefixes = [], []
    with torch.no_grad():
        for a, b in zip(values.split(batch), measured.split(batch), strict=True):
            if with_prefix:
                prefix = tower.before_final_layer(a.to(device), b.to(device))
                prefixes.append(prefix.cpu())
                result.append(tower.final_layer(prefix).cpu())
            else:
                result.append(tower.encode(a.to(device), b.to(device)).cpu())
    base = torch.cat(result)
    extra = rna_modules(torch.as_tensor(x), membership)
    # Explicit two-channel module input for all 51 tokens. New programs have no historical context token.
    tokens = torch.cat((F.pad(base, (0, 0, 0, extra.shape[1] - base.shape[1])), extra), dim=-1)
    return (tokens, torch.cat(prefixes)) if with_prefix else tokens


def prepare(root, raw, output, cfg, checkpoint, device):
    registry, digest = registry_at(root)
    genes, pathways, masks, program_hash = panels(root, registry)
    foundation = torch.load(checkpoint, weights_only=True, map_location="cpu")
    tower = load_foundation(foundation, registry, digest, device).eval().requires_grad_(False)
    studies = study_pool(root, raw)
    immune = cptac_immune(root, raw, studies, output.parent / "cptac_compass.local.pt")
    studies = {n: studies[n] for n in immune["tokens"]}
    pairs = read_pairs(raw, studies, genes)
    dev, test, excluded = cancer_partitions(studies, {k: v[0] for k, v in pairs.items()}, [cfg["heldout"]], [], cfg)
    test_name = cfg["heldout"]
    exposed = set(foundation["exposed_patient_ids"])
    external_cases = {patient_id(p) for p in studies[test_name].patients}
    if exposed & external_cases or test_name in foundation["sources"]["counts"]:
        raise ValueError("Outer study was exposed during metabolic pretraining")
    paired_gate = split_approval(
        {phase: [(name, studies[name].patients[i]) for i in ix] for phase, name, ix in (
            ("train", "PDC000125", dev["PDC000125"]["train"]),
            ("validation", "PDC000125", dev["PDC000125"]["validation"]),
            ("test", test_name, test[test_name]),
        )},
        {n: s.report for n, s in studies.items()}, "study_held_out",
        {n: s.identities for n, s in studies.items()})
    if not paired_gate["split_approved"]:
        raise ValueError(f"Unapproved held-out protein anchor: {paired_gate['reasons']}")
    results = {"train": {}, "validation": {}, "test": {}}
    for name, (x, y) in pairs.items():
        print(f"Preparing {name}", flush=True)
        feats = rna_tokens(tower, foundation, x, masks[-1], cfg["batch_size"], device)
        split = dev[name] if name in dev else {"test": test[name]}
        source = name if name in dev else "PDC000125"
        fit = dev[source]["train"]
        rnafit = np.log1p(pairs[source][0][fit])
        yfit = pairs[source][1][fit]
        yz = normalize_protein(yfit, y, cfg["min_protein_samples"])
        ridge = fit_cis_ridge(rnafit, normalize_protein(yfit, yfit, cfg["min_protein_samples"]), cfg["ridge_penalty"])
        for phase, ix in split.items():
            lx = np.log1p(x[ix])
            zr = yz[ix]
            residual = (crossfit_residual(lx, zr, cfg["seed"], cfg["ridge_penalty"])
                        if phase == "train" else zr - predict_cis(lx, ridge))
            results[phase][name] = {"rna": feats[ix], "immune": immune["tokens"][name][ix],
                                    "protein": torch.as_tensor(zr),
                                    "residual": torch.as_tensor(residual, dtype=torch.float32),
                                    "cis": torch.as_tensor(predict_cis(lx, ridge), dtype=torch.float32)}
    coverage = []
    for name, (x, y) in pairs.items():
        for p in pathways[-7:]:
            ix = [genes.index(g) for g in p["genes"]]
            for j in ix:
                coverage.append({"study": name, "program": p["id"], "gene": genes[j],
                                 "cases": len(x), "rna_measured": int(np.isfinite(x[:, j]).sum()),
                                 "protein_measured": int(np.isfinite(y[:, j]).sum()),
                                 "original_registry": genes[j] in registry["genes"]})
    pd.DataFrame(coverage).to_csv(output / "program_coverage.csv", index=False)
    prior = overlap_prior(pd.Index(immune["axis"]), pathways).T
    meta = {"foundation_sha256": file_digest(checkpoint), "program_sha256": program_hash,
            "registry_sha256": digest, "compass_sha256": immune["provider"], "immune_axis": immune["axis"],
            "rna_sources": {n: immune["sources"][n] for n in studies},
            "protein_sources": {n: s.report["protein"]["sha256"] for n, s in studies.items()},
            "excluded_studies": immune["excluded"], "duplicate_exclusions": excluded,
            "counts": {phase: {k: len(v["rna"]) for k, v in studies.items()} for phase, studies in results.items()}}
    return results, masks, prior, meta


def optimize(name, model, data, lossfn, cfg, device, output):
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"])
    schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=.5, patience=3)
    best, chosen, trace = float("inf"), 0, []
    states = None
    for epoch in range(1, cfg["epochs"] + 1):
        start = perf_counter()
        model.train()
        rng = np.random.default_rng(cfg["seed"] + epoch)
        batches, norms = [], []
        tr = data["train"]
        for study, ix in grouped_batches({k: d["rna"] for k, d in tr.items()}, cfg["batch_size"], rng):
            opt.zero_grad(set_to_none=True)
            loss, parts = lossfn(study, ix, tr[study], rng, True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 3., error_if_nonfinite=True)
            opt.step()
            batches.append(torch.stack([loss.detach(), *[v.detach() for v in parts.values()]]))
            norms.append(norm)
        model.eval()
        with torch.no_grad():
            validation = []
            for study, val in data["validation"].items():
                batches_val = [lossfn(study, ix, val, np.random.default_rng(cfg["seed"] + j), False)[0]
                               for j, ix in enumerate(np.array_split(np.arange(len(val["rna"])),
                                           int(np.ceil(len(val["rna"]) / cfg["batch_size"]))))]
                validation.append(torch.stack(batches_val).mean())
            value = float(torch.stack(validation).mean())
        if not np.isfinite(value):
            raise ValueError(f"Nonfinite validation for {name}")
        if value < best - 1e-5:
            best, chosen, states = value, epoch, snapshot(model)
        schedule.step(value)
        synchronize(device)
        means = torch.stack(batches).mean(0).tolist()
        trace.append({"epoch": epoch, "validation": value, "seconds": perf_counter() - start,
                      "gradient": float(torch.stack(norms).mean()), "updates": len(batches),
                      **dict(zip(["training", *parts], means, strict=True)), **memory_sample(device)})
        if epoch == 1 or epoch % 5 == 0:
            print(name, epoch, round(value, 5), round(trace[-1]["seconds"], 2), flush=True)
        if epoch >= cfg["minimum_epochs"] and epoch - chosen >= cfg["patience"]:
            break
    model.load_state_dict(states)
    pd.DataFrame(trace).assign(selected=lambda d: d.epoch == chosen).to_csv(output / f"{name}.csv", index=False)
    path = output / f"{name}.pt"
    atomic_save(states, path)
    return {"parameters": count_parameters(model), "selected_epoch": chosen, "epochs": len(trace),
            "validation": best, "sha256": file_digest(path)}


def sample(tensor, ix, device):
    return tensor[ix].to(device)


def train_teachers(data, masks, cfg, device, output):
    pool, summary = {}, {}
    for label, width in [(kind, w) for w in cfg["teacher_widths"] for kind in ("mlp", "structured")]:
        seed_everything(cfg["seed"], cfg["threads"])
        name = f"teacher_{label}_{width}"
        net = (ProteinTeacher(masks[-1].shape[1], width) if label == "mlp"
               else StructuredProteinTeacher(*masks, width, cfg["teacher_layers"])).to(device)

        def lossfn(study, ix, d, rng, train):
            y = sample(d["protein"], ix, device)
            observed = y.isfinite()
            hold = torch.as_tensor(rng.random(y.shape) < cfg["mask_fraction"], device=device) & observed
            reconstruct = masked_huber(net(y, observed & ~hold), y.masked_fill(~hold, torch.nan))
            return reconstruct, {}

        summary[name] = optimize(name, net, data, lossfn, cfg, device, output)
        pool[name] = net.eval().requires_grad_(False)
    return pool, summary


def train_students(data, masks, teachers, cfg, device, output):
    indices = {key: i for i, key in enumerate(data["train"])}
    path_width = next(iter(data["train"].values()))["rna"].shape[-1]
    membership = masks[-1].to(device)
    nprogram = 7
    rows, trained, summary = [], {}, {}
    for teacher_name, teacher in teachers.items():
        width = int(teacher_name.rsplit("_", 1)[1])
        structured = isinstance(teacher, StructuredProteinTeacher)
        seed_everything(cfg["seed"], cfg["threads"])
        net = StructuredStudent(path_width, normalized_membership(masks[-1].T), len(indices), width, nprogram).to(device)
        name = teacher_name.replace("teacher", "student")

        def lossfn(study, ix, d, rng, train):
            rna = sample(d["rna"], ix, device)
            y = sample(d["protein"], ix, device)
            residual = sample(d["residual"], ix, device)
            a, r, p, z = net(rna, indices[study])
            visible = y.isfinite()
            with torch.no_grad():
                if structured:
                    tokens, measured, global_target = teacher.encode(y, visible)
                else:
                    global_target = teacher.embed(y, visible)
            losses = {"abundance": masked_huber(a, y), "residual": masked_huber(r, residual),
                      "program": masked_huber(p, module_values(y, membership[-nprogram:])),
                      "global_alignment": paired_contrastive(z, global_target, .2)}
            loss = losses["abundance"] + .5 * losses["residual"] + .25 * losses["program"] + .1 * losses["global_alignment"]
            if structured:
                losses["token_distill"] = masked_huber(net.protein_tokens(rna), tokens.masked_fill(~measured[..., None], torch.nan))
                loss = loss + .25 * losses["token_distill"]
            # Shared selection criterion across teacher objectives.
            return loss if train else losses["abundance"], losses

        summary[name] = optimize(name, net, data, lossfn, cfg, device, output)
        trained[name] = net.eval().requires_grad_(False)
        with torch.no_grad():
            test = data["test"][cfg["heldout"]]
            predicted = []
            for rna in test["rna"].split(cfg["batch_size"]):
                rna = rna.to(device)
                outputs = [net(rna, j) for j in indices.values()]
                predicted.append(tuple(torch.stack(v).mean(0).cpu() for v in zip(*outputs, strict=True)))
            heads = [torch.cat(v) for v in zip(*predicted, strict=True)]
            y = test["protein"].numpy()
            gene, _ = vector_spearman(y, [test["cis"].numpy(), heads[0].numpy(), (test["cis"] + heads[1]).numpy()], 10)
            path, _ = pathway_rank_inputs(y, [test["cis"].numpy(), heads[0].numpy(),
                                                (test["cis"] + heads[1]).numpy()], masks[-1].numpy().astype(int), .5)
            rho, _ = vector_spearman(path[0], path[1:], 10)
            extra = module_values(test["protein"], masks[-1][-7:]).numpy()
            program, _ = vector_spearman(extra, [heads[2].numpy()], 10)
            for j, variant in enumerate(("cis", "direct", "cis_plus_residual")):
                rows.append({"model": name, "output": variant, "gene_rho": np.nanmean(gene[j]),
                             "path_rho": np.nanmean(rho[j, :-7]), "program_rho": np.nanmean(rho[j, -7:]),
                             "direct_program_rho": np.nanmean(program[0])})
    pd.DataFrame(rows).to_csv(output / "student_metrics.csv", index=False)
    return trained, summary, len(indices)


def train_interactions(data, masks, prior, teachers, students, cfg, device, output, tcga=None):
    records, summaries, tests = {}, [], []
    membership = masks[-1]
    teacher = teachers["teacher_structured_128"]
    student = students["student_structured_128"]
    for phase, group in data.items():
        for study, d in group.items():
            tokens, target, valid = [], [], []
            for rna, y in zip(d["rna"].split(cfg["batch_size"]), d["protein"].split(cfg["batch_size"]), strict=True):
                with torch.no_grad():
                    t, v, _ = teacher.encode(y.to(device), y.isfinite().to(device))
                    target.append(t.cpu())
                    valid.append(v.cpu())
                    tokens.append(student.protein_tokens(rna.to(device)).cpu())
            d.update(protein_tokens=torch.cat(tokens), teacher=torch.cat(target), teacher_valid=torch.cat(valid),
                     target_protein=module_values(d["protein"], membership),
                     target_rna=d["rna"][..., -2].masked_fill(d["rna"][..., -1] < .5, torch.nan))
            if len(d["rna"]) < 2:
                raise ValueError("Interaction controls require two patients per partition and study")
            rng = np.random.default_rng(cfg["seed"])
            order = rng.permutation(len(d["rna"]))
            mapping = np.empty_like(order)
            mapping[order] = np.roll(order, 1)
            d["shuffled_immune"] = d["immune"][mapping]

    for name in cfg["interaction_controls"]:
        active = slice(None, -7) if name == "reactome_only" else slice(None)
        npaths = len(prior[active])
        suffix = f"interaction_{name}"
        seed_everything(cfg["seed"], cfg["threads"])
        mask_prior = prior[active].clone()
        if name == "random_prior":
            g = torch.Generator().manual_seed(cfg["seed"])
            for row in mask_prior:
                row.copy_(row[torch.randperm(len(row), generator=g)])
        model = InteractionEncoder(data["train"][next(iter(data["train"]))]["rna"].shape[-1], 128,
                                   cfg["width"], cfg["interaction_layers"], mask_prior).to(device)
        if tcga is not None:
            if name not in {"full", "no_immune"} or not torch.equal(mask_prior, tcga["prior"]):
                raise ValueError("TCGA initialization requires matching concepts and an aligned control")
            model.load_state_dict(tcga["weights"][name])

        def lossfn(study, ix, d, rng, train):
            def paths(key):
                return sample(d[key], ix, device)[:, active]

            i = sample(d["shuffled_immune" if name == "shuffled_immune" else "immune"], ix, device)
            if name == "no_immune":
                i = torch.zeros_like(i)
            p = paths("protein_tokens")
            if name == "no_protein":
                p = torch.zeros_like(p)
            hold = torch.as_tensor(rng.random((len(ix), npaths)) < cfg["mask_fraction"], device=device)
            tokens, _ = model(i, paths("rna"), p, hold)
            x = masked_huber(model.rna_head(tokens).squeeze(-1), paths("target_rna").masked_fill(~hold, torch.nan))
            losses = {"masked_rna": x}
            if name != "no_protein":
                y = masked_huber(model.protein_head(tokens).squeeze(-1),
                                 paths("target_protein").masked_fill(~hold, torch.nan))
                z = masked_huber(model.alignment(tokens), paths("teacher").masked_fill(
                    ~(hold & paths("teacher_valid"))[..., None], torch.nan))
                losses.update(masked_protein=y, masked_alignment=z)
            return sum(losses.values()), losses

        selected = optimize(suffix, model, data, lossfn, cfg, device, output)
        records[name] = {"prior": mask_prior, "paths": npaths}
        summaries.append({"model": suffix, **selected})
        # External common diagnostics. This is a reconstruction probe; the
        # independent downstream test uses entirely unmasked inference.
        with torch.no_grad():
            for study, d in data["test"].items():
                ix = torch.arange(len(d["rna"])).numpy()
                for channel in ("masked_rna", "masked_protein", "masked_alignment"):
                    values = []
                    for j, sub in enumerate(np.array_split(ix, int(np.ceil(len(ix) / cfg["batch_size"])))):
                        _, parts = lossfn(study, sub, d, np.random.default_rng(cfg["seed"] + j + 100), False)
                        if channel in parts:
                            values.append(float(parts[channel]))
                    if values:
                        tests.append({"model": suffix, "study": study, "endpoint": channel, "loss": np.mean(values)})
                b = slice(0, cfg["batch_size"])
                x, p = (d[k][b, active].to(device) for k in ("rna", "protein_tokens"))
                i = d["immune"][b].to(device)
                if name == "no_immune":
                    i = torch.zeros_like(i)
                if name == "shuffled_immune":
                    i = d["shuffled_immune"][b].to(device)
                if name == "no_protein":
                    p = torch.zeros_like(p)
                token, weights = model(i, x, p, torch.zeros(x.shape[:2], dtype=torch.bool, device=device), True)
                attention = weights.clamp_min(1e-12)
                tests.extend({"model": suffix, "study": study, "endpoint": key, "loss": float(value)} for key, value in
                             {"attention_entropy": -(attention * attention.log()).sum(-1).mean(),
                              "between_patient_token_sd": token.std(0).mean(),
                              "prior_positive_attention_mass": (attention * (model.prior > 0)).sum(-1).mean()}.items())
    pd.DataFrame(summaries).to_csv(output / "interaction_summary.csv", index=False)
    pd.DataFrame(tests).to_csv(output / "interaction_probes.csv", index=False)
    return records


def main(root, cfg_path, checkpoint, output, device):
    output.mkdir(parents=True, exist_ok=False)
    device = resolve_device(device)
    cfg = json.loads(cfg_path.read_text())
    seed_everything(cfg["seed"], cfg["threads"])
    data, masks, prior, meta = prepare(root, root / "data/raw", output, cfg, checkpoint, device)
    teachers, teacher_info = train_teachers(data, masks, cfg, device, output)
    students, student_info, nstudies = train_students(data, masks, teachers, cfg, device, output)
    write_json(output / "stage_b.json", {"teacher": teacher_info, "student": student_info})
    info = train_interactions(data, masks, prior, teachers, students, cfg, device, output)
    atomic_save({"metadata": meta, "models": info, "config": cfg, "studies": nstudies}, output / "architecture.pt")
    write_json(output / "run.json", {**meta, "config_sha256": file_digest(cfg_path), "git": git_revision(root),
                                    "device": device, "torch": str(torch.__version__),
                                    "architecture_sha256": file_digest(output / "architecture.pt")})


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--foundation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    main(args.root, args.config, args.foundation, args.output, args.device)
