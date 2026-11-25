"""Development-only multi-fidelity search over existing MetaCOMPASS families."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from data_pipeline.download import file_digest
from data_pipeline.research import registry_at
from metacompass.cancer_generalization import vector_spearman
from metacompass.foundation import git_revision, load_foundation
from metacompass.protein import seed_everything, write_json
from metacompass.proteomic_transfer import crossfit_residual, fit_cis_ridge, grouped_batches, predict_cis
from metacompass.reference_benchmark import build_panels, prepare, require_same_panel
from metacompass.structured_training import module_values
from metacompass.training_runtime import atomic_save, memory_sample, snapshot
from models.compass_adapter import resolve_device
from models.proteomic_transfer import masked_huber, paired_contrastive
from models.routed_metabolic import RoutedStudent
from models.structured_interaction import StructuredProteinTeacher

FAMILIES = ("historical", "sparse", "dynamic")
TASKS = ("abundance", "residual", "program", "global", "local", "rna")


def candidate_plan(cfg):
    result = []
    for family in FAMILIES:
        for candidate in cfg["candidates"]:
            if family not in candidate.get("families", FAMILIES):
                continue
            settings = {**cfg["default"], **{k: v for k, v in candidate.items() if k not in {"id", "families"}}}
            if family == "historical":
                settings.update(layers=0, dropout=0.)
            result.append({"id": candidate["id"], "family": family, **settings})
    return result


def prepare_development_targets(data, membership, cfg, *, training_residual=True):
    for group in ("train", "validation"):
        for d in data[group].values():
            d["program"] = module_values(d["protein"], membership[-7:])
    for study, d in data["train"].items():
        query = data["validation"][study]
        x = d["x"].masked_fill(~d["seen"], torch.nan).numpy()
        z = query["x"].masked_fill(~query["seen"], torch.nan).numpy()
        if training_residual:
            d["residual"] = torch.from_numpy(crossfit_residual(
                x, d["protein"].numpy(), cfg["split_seed"], cfg["ridge_penalty"]))
        cis = predict_cis(z, fit_cis_ridge(x, d["protein"].numpy(), cfg["ridge_penalty"]))
        query["cis"] = torch.from_numpy(cis).float()
        query["residual"] = query["protein"] - query["cis"]


def setup(root, location, fold, reference, foundation, device, data=None):
    stored = torch.load(reference / "preprocessing.pt", weights_only=True, map_location="cpu")
    if stored["meta"]["cancer"] != fold or stored["meta"]["foundation_sha256"] != file_digest(foundation):
        raise ValueError("Search uses the original cancer-excluded CPTAC reference")
    registry, digest = registry_at(root)
    _, paths, masks, graph, evidence = build_panels(root, registry)
    require_same_panel(stored["meta"], evidence)
    if data is None:
        data, paths, masks, graph, meta = prepare(root, location, stored["cfg"], fold, foundation,
            device, stored, development_only=True, with_prefix=True)
        if data["test"] or set(data["train"]) & set(meta["counts"]["test"]):
            raise ValueError("External studies are unavailable to HPO")
        history = json.loads((reference / "model_runs.json").read_text())
        teacher_path = reference / "teacher.pt"
        if file_digest(teacher_path) != history["teacher"]["sha256"]:
            raise ValueError("Unexpected fold-local Teacher")
        teacher = StructuredProteinTeacher(*masks, 128, 2).to(device).eval().requires_grad_(False)
        teacher.load_state_dict(torch.load(teacher_path, weights_only=True, map_location="cpu"))
        with torch.no_grad():
            for group in ("train", "validation"):
                for d in data[group].values():
                    shards = [teacher.encode(x.to(device), x.isfinite().to(device)) for x in d["protein"].split(64)]
                    d["teacher"], d["teacher_mask"], d["teacher_global"] = (
                        torch.cat(t).cpu() for t in zip(*shards, strict=True))
            prepare_development_targets(data, masks[-1], stored["cfg"])
        meta.update(teacher_sha256=file_digest(teacher_path),
                    preprocessing_sha256=file_digest(reference / "preprocessing.pt"))
    else:
        meta = stored["meta"]
    ck = torch.load(foundation, weights_only=True, map_location="cpu")
    tower = load_foundation(ck, registry, digest, device).eval().requires_grad_(False)
    return data, paths, masks, graph, tower, meta


def network(graph, tower, studies, settings, masks, device):
    return RoutedStudent(graph, tower, studies, settings["family"], settings, masks[-1].shape[-1], masks[-1]).to(device)


def loss_components(net, batch, study, device, supervision):
    if supervision == "paired":
        raw = net.encode(batch, device)
        projected, local = net.features(raw)
        a, r, p, z = net.decoder.predict_projected(projected, study)
        out = {"abundance": masked_huber(a, batch["protein"].to(device)),
               "residual": masked_huber(r, batch["residual"].to(device)),
               "program": masked_huber(p, batch["program"].to(device)),
               "global": paired_contrastive(net.global_target(z), batch["teacher_global"].to(device), .2),
               "local": masked_huber(net.local_target(local), batch["teacher"].to(device).masked_fill(
                   ~batch["teacher_mask"].to(device)[..., None], torch.nan))}
    else:
        out = {}
    if net.family != "historical" or supervision == "rna":
        masked = net.encode(batch, device, masked=True)
        if net.family == "historical":
            objective = batch["rna"].to(device)
        else:
            objective = batch["x"].to(device).masked_fill(~batch["mask"].to(device), torch.nan)
        terms = []
        if net.family != "historical":
            terms.append(masked_huber(net.core.encoder.reconstruct(masked), objective))
        if supervision == "rna":
            terms.extend(masked_huber(net.reconstruct_control(r), objective) for r in net.features(masked))
        out["rna"] = torch.stack(terms).mean()
    return out


def group_norm(params):
    norms = [p.grad.detach().square().sum() for p in params if p.grad is not None]
    return float(torch.stack(norms).sum().sqrt()) if norms else 0.


def gradient_trace(net, batch, device):
    """A measured positive norm means the individual loss reaches that parameter group."""
    groups = {
        "foundation_block": net.foundation_parameters(),
        "encoder": [] if net.family == "historical" else list(net.core.encoder.parameters()),
        "adapter": list(net.decoder.adapter.parameters()),
        "shared_projection": list(net.decoder.project.parameters()),
        "local_projection": list((net.core.local_distill if net.family == "historical" else net.core.align).parameters()),
        "abundance_residual_loadings": [net.decoder.gene_loadings, net.decoder.bias],
        "study_embedding": list(net.decoder.study.parameters()),
        "program_head": list(net.decoder.contrast.parameters()),
        "contrastive_head": list(net.decoder.distill.parameters()),
    }
    rows = []
    net.eval()
    for key, loss in loss_components(net, batch, 0, device, "paired").items():
        net.zero_grad(set_to_none=True)
        loss.backward(retain_graph=True)
        rows.extend({"task": key, "group": k, "gradient_norm": group_norm(p),
                     "parameters": sum(a.numel() for a in p)} for k, p in groups.items())
    net.zero_grad(set_to_none=True)
    return rows


@torch.no_grad()
def validation(net, data, codes, device, supervision):
    net.eval()
    results = []
    for study, d in data.items():
        if supervision == "rna":
            loss = [float(loss_components(net, {k:v[i:i+64] for k,v in d.items()}, codes[study], device, "rna")["rna"])
                    for i in range(0,len(d["x"]),64)]
            results.append((-np.mean(loss),))
            continue
        chunks = []
        for i in range(0, len(d["x"]), 64):
            batch = {k:v[i:i+64] for k,v in d.items()}
            raw = net.encode(batch, device)
            chunks.append([v.cpu() for v in net.predicted(raw, codes[study])[:3]])
        a,r,p = [torch.cat(term) for term in zip(*chunks, strict=True)]
        y = d["protein"].numpy()
        preds = [a.numpy(), (d["cis"] + r).numpy(), d["cis"].numpy()]
        rho, _ = vector_spearman(y, preds, 5)
        prog, _ = vector_spearman(d["program"].numpy(), [p.numpy()], 5)
        direct, combined, cis = np.nanmean(rho, axis=1)
        program = np.nanmean(prog) if np.isfinite(prog).any() else np.nan
        huber = float(masked_huber(a, d["protein"]))
        results.append((direct, combined, cis, program, huber))
    values = np.nanmean(results, axis=0)
    if supervision == "rna":
        return {"selection": float(values[0]), "dev_rna_loss": float(-values[0])}
    direct, combined, cis, program, huber = values
    score = 0.55 * direct + 0.25 * (combined - cis) + 0.20 * program
    if not np.isfinite(values).all():
        raise ValueError("A development validation endpoint is nonfinite")
    return {"selection":float(score), "dev_direct_rho":float(direct), "dev_cis_residual_rho":float(combined),
            "dev_cis_rho":float(cis), "dev_program_rho":float(program), "dev_abundance_huber":float(huber)}


def fit_trial(dest, data, graph, masks, tower, cfg, settings, device, target, seed, supervision, final=False):
    dest.mkdir(parents=True, exist_ok=True)
    seed_everything(seed, cfg["threads"])
    codes = {n:i for i,n in enumerate(data["train"])}
    net = network(graph,tower,len(codes),settings,masks,device)
    block = net.foundation_parameters()
    block_ids = {id(p) for p in block}
    ordinary = [p for p in net.parameters() if id(p) not in block_ids]
    groups = [{"params":ordinary}]
    if block:
        groups.append({"params":block,"lr":settings["lr"]*cfg["foundation_lr_ratio"]})
    opt = torch.optim.AdamW(groups, lr=settings["lr"], weight_decay=settings["weight_decay"])
    schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", **cfg["scheduler"])
    recipe = cfg["recipes"][settings["recipe"]]
    start, best, best_epoch, best_model, rows = 1, -np.inf, 0, None, []
    last = dest / "resume.pt"
    if last.exists():
        checkpoint = torch.load(last, weights_only=True, map_location="cpu")
        if (checkpoint["seed"],checkpoint["settings"],checkpoint["supervision"]) != (seed,settings,supervision):
            raise ValueError("Cannot resume under different trial configuration")
        net.load_state_dict(checkpoint["current"])
        opt.load_state_dict(checkpoint["optimizer"])
        schedule.load_state_dict(checkpoint["scheduler"])
        start, best, best_epoch, best_model, rows = (checkpoint["epoch"]+1, checkpoint["best"], checkpoint["best_epoch"],
                                                    checkpoint["best_model"], checkpoint["history"])
        # Preserve the previously attained stopping point on a later invocation of the same phase.
        if final and checkpoint["final"]:
            return json.loads((dest/"result.json").read_text())
    for epoch in range(start, target + 1):
        net.train()
        net.configure_epoch(epoch, cfg["staged_epoch"])
        begin = perf_counter()
        rng = np.random.default_rng(seed + epoch)
        torch.manual_seed(seed + epoch)
        stats, batch_data = [], None
        for study, ix in grouped_batches({n:d["x"] for n,d in data["train"].items()}, settings["batch"], rng):
            batch_data = {k:v[ix] for k,v in data["train"][study].items()}
            opt.zero_grad(set_to_none=True)
            loss = loss_components(net,batch_data,codes[study],device,supervision)
            objective = sum(v*(recipe[k] if supervision=="paired" else 1) for k,v in loss.items())
            objective.backward()
            update = torch.nn.utils.clip_grad_norm_(net.parameters(),3.,error_if_nonfinite=True)
            stats.append(torch.stack([v.detach() for v in (*loss.values(),update)]))
            opt.step()
        # The first diagnostic is measured on real data for both active and frozen blocks.
        trace_epoch = epoch in {1,cfg["staged_epoch"]} and supervision == "paired"
        if trace_epoch:
            trace = gradient_trace(net,batch_data,device)
            pd.DataFrame(trace).assign(epoch=epoch).to_csv(dest/f"gradient_{epoch}.csv",index=False)
        val = validation(net,data["validation"],codes,device,supervision)
        improved = val["selection"] > best + cfg["min_delta"]
        if improved:
            best,best_epoch,best_model = val["selection"],epoch,snapshot(net)
        record = {"epoch":epoch,"updates":len(stats),"seconds":perf_counter()-begin,
                  "learning_rate":opt.param_groups[0]["lr"],"new_best":improved,
                  **dict(zip([*loss, "gradient_norm"],torch.stack(stats).mean(0).tolist(),strict=True)),
                  **val,**memory_sample(device)}
        rows.append(record)
        pd.DataFrame(rows).to_csv(dest / "learning.csv",index=False)
        schedule.step(val["selection"])
        print(settings["family"],settings["id"],supervision,seed,epoch,
              round(val["selection"],5),round(record["seconds"],2),flush=True)
        if final and epoch >= cfg["minimum_final_epochs"] and epoch-best_epoch >= cfg["patience"]:
            break
    stop = rows[-1]["epoch"]
    saved = dest / ("best.pt" if final else f"budget-{target}.pt")
    atomic_save(best_model,saved)
    result = {"settings":settings,"supervision":supervision,"seed":seed,"selected_epoch":best_epoch,
              "epochs":stop,"score":float(best),"sha256":file_digest(saved), "checkpoint":saved.name,
              "parameters":sum(p.numel() for p in net.parameters()),
              "foundation_parameters":sum(p.numel() for p in block), "updates":sum(r["updates"] for r in rows)}
    write_json(dest / "result.json",result)
    atomic_save({"settings":settings,"supervision":supervision,"seed":seed,"epoch":stop,
                 "best":float(best),"best_epoch":best_epoch,"best_model":best_model,"current":snapshot(net),
                 "optimizer":opt.state_dict(),"scheduler":schedule.state_dict(),"history":rows,"final":final},last)
    return result


def rank(results):
    return sorted(results,key=lambda x:(-x["score"],x["settings"]["id"]))


def run(root, fold, foundation, reference, output, config, device):
    cfg = json.loads(config.read_text())
    device = resolve_device(device)
    seed_everything(cfg["seed"],cfg["threads"])
    output.mkdir(parents=True,exist_ok=True)
    path = output / "provenance.json"
    data, paths, masks, graph, tower, meta = setup(root,output,fold,reference,foundation,device)
    provenance = {**meta,"config_sha256":file_digest(config),"device":device,"torch":str(torch.__version__),
                  "base_git":git_revision(root)}
    if path.exists():
        old = json.loads(path.read_text())
        if any(old[k]!=provenance[k] for k in ("config_sha256","device","sources","foundation_sha256")):
            raise ValueError("Search provenance changed")
    write_json(path,provenance)
    all_trials, promotion, final, foundation_checks = [], [], [], []
    for family in FAMILIES:
        specs = [s for s in candidate_plan(cfg) if s["family"]==family]
        def fit(s, budget, terminal=False, seed=cfg["seed"], supervision="paired"):
            folder = output / family / f"{s['id']}-{supervision}-{seed}"
            return fit_trial(folder,data,graph,masks,tower,cfg,s,device,budget,seed,supervision,terminal)
        screen_path = output/f"screen_{family}.json"
        if screen_path.is_file():
            screened = json.loads(screen_path.read_text())
        else:
            screened = rank([fit(s,cfg["screen_epochs"]) for s in specs])
            write_json(screen_path,screened)
        all_trials.extend(screened)
        promote_ids = {a["settings"]["id"] for a in screened[:2]}
        if family==cfg["lockstep_foundation_family"]:
            promote_ids.update(cfg["lockstep_foundation_arms"])
        middle_path = output/f"promotion_{family}.json"
        if middle_path.is_file():
            middle = json.loads(middle_path.read_text())
        else:
            middle = rank([fit(s,cfg["promotion_epochs"]) for s in specs if s["id"] in promote_ids])
            write_json(middle_path,middle)
        promotion.extend(middle)
        foundation_checks.extend(r for r in middle if family==cfg["lockstep_foundation_family"]
                                 and r["settings"]["id"] in cfg["lockstep_foundation_arms"])
        # Winner remains family-specific. Outer evaluation can read only this locked manifest.
        winner = middle[0]["settings"]
        final.append(fit(winner,cfg["maximum_epochs"],True))
        final.append(fit(winner,cfg["maximum_epochs"],True,cfg["additional_seed"]))
        for seed in (cfg["seed"],cfg["additional_seed"]):
            final.append(fit(winner,cfg["rna_control_maximum_epochs"],True,seed,"rna"))
        print(f"{fold} {family} locked {winner['id']}",flush=True)
    # Checkpoints for equal-budget foundation contrasts are retained even when a winner continued.
    write_json(output/"screening.json",all_trials)
    write_json(output/"promotion.json",promotion)
    write_json(output/"foundation_promotion.json",foundation_checks)
    write_json(output/"selected.json",final)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("foundation","reference","output","config"):
        p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--cancer",choices=("PDAC","GBM"),required=True)
    p.add_argument("--device",default="auto")
    a=p.parse_args()
    run(Path(__file__).resolve().parents[1],a.cancer,a.foundation,a.reference,a.output,a.config,a.device)
