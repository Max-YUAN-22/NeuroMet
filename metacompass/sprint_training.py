"""Development-only successive halving and matched Stage B training."""
import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from data_pipeline.download import file_digest
from metacompass.architecture_search import loss_components, network, setup, validation
from metacompass.protein import seed_everything, write_json
from metacompass.proteomic_transfer import grouped_batches
from metacompass.reference_benchmark import require_same_panel
from metacompass.training_runtime import atomic_save, memory_sample, snapshot
from models.compass_adapter import resolve_device
from models.proteomic_transfer import masked_huber, paired_contrastive
from models.sprint_decoder import initialize_residual, masked_rank_loss


def schedule_factor(epoch, warmup, horizon):
    if epoch <= warmup:
        return .2 + .8 * epoch / warmup
    progress = min(1., (epoch - warmup) / (horizon - warmup))
    return .12 + .88 * (1 + math.cos(math.pi * progress)) / 2


def paired_loss(net, batch, study, device, cfg):
    raw = net.encode(batch, device)
    projected, local = net.features(raw)
    abundance, residual, program, global_token = net.decoder.predict_projected(projected, study)
    protein = batch["protein"].to(device)
    target = batch["residual"].to(device)
    cis = torch.where(target.isfinite(), protein - target, 0)
    validated = protein.masked_fill(~target.isfinite(), torch.nan)
    local_target = batch["teacher"].to(device).masked_fill(~batch["teacher_mask"].to(device)[..., None], torch.nan)
    return {
        "direct": masked_huber(abundance, protein),
        "residual": masked_huber(residual, target),
        "rank": masked_rank_loss(cis + residual, validated),
        "program": masked_huber(program, batch["program"].to(device)),
        "local": masked_huber(net.local_target(local), local_target),
        "global": paired_contrastive(net.global_target(global_token), batch["teacher_global"].to(device), .2),
    }


def run_trial(folder, data, masks, graph, tower, cfg, settings, budget, device, init, mode="paired"):
    folder.mkdir(parents=True, exist_ok=True)
    seed_everything(cfg["seed"], cfg["threads"])
    studies = {n:i for i,n in enumerate(data["train"])}
    net = network(graph,tower,len(studies),settings,masks,device)
    encoder = list(net.core.encoder.parameters())
    encoder_ids = {id(p) for p in encoder}
    heads = [p for p in net.parameters() if id(p) not in encoder_ids]
    opt = torch.optim.AdamW([{"params":encoder}, {"params":heads}], lr=settings["lr"], weight_decay=settings["weight_decay"])
    history, best, best_epoch, start = [], -np.inf, 0, 1
    last = folder/"last.pt"
    if last.exists():
        state = torch.load(last,map_location="cpu",weights_only=True)
        if state["settings"]!=settings or state["mode"]!=mode or state["config_sha256"]!=cfg["config_sha256"]:
            raise ValueError("Attempt to resume a different training protocol")
        net.load_state_dict(state["weights"])
        opt.load_state_dict(state["optimizer"])
        history, best, best_epoch, start = state["history"], state["best"], state["selected_epoch"], state["epoch"]+1
    elif init is not None:
        initialize_residual(net, torch.load(init,weights_only=True,map_location="cpu"))
    for epoch in range(start,budget+1):
        t=perf_counter()
        torch.manual_seed(cfg["seed"]+epoch)
        net.train()
        factor=schedule_factor(epoch,cfg["warmup_epochs"],cfg["rungs"][-1])
        opt.param_groups[0]["lr"]=settings["lr"]*factor*settings["encoder_ratio"]
        opt.param_groups[1]["lr"]=settings["lr"]*factor
        records, maxima, update = [], [], 0
        for name, ix in grouped_batches({n:d["x"] for n,d in data["train"].items()},cfg["batch_size"],
                                        np.random.default_rng(cfg["seed"]+epoch)):
            d=data["train"][name]
            batch={k:v[ix] for k,v in d.items()}
            opt.zero_grad(set_to_none=True)
            auxiliary=mode=="rna" or (update+epoch)%cfg["auxiliary_interval"]==0
            if auxiliary:
                losses=loss_components(net,batch,studies[name],device,"rna")
                loss=losses["rna"]
            else:
                losses=paired_loss(net,batch,studies[name],device,cfg)
                loss=sum(v*cfg["protein_weights"][k] for k,v in losses.items())
            loss.backward()
            grad=torch.nn.utils.clip_grad_norm_(net.parameters(),3.,error_if_nonfinite=True)
            opt.step()
            records.append({k:float(v.detach()) for k,v in losses.items()})
            maxima.append(float(grad))
            update+=1
        val=validation(net,data["validation"],studies,device,mode)
        if mode=="paired":
            val["selection"]=cfg["selection_weights"]["gene"]*val["dev_cis_residual_rho"] + cfg["selection_weights"]["program"]*val["dev_program_rho"]
        value=val["selection"]
        if value>best+cfg["min_delta"]:
            best,best_epoch=value,epoch
            atomic_save(snapshot(net),folder/"best.pt")
        history.append({"epoch":epoch,"updates":update,"seconds":perf_counter()-t,"encoder_lr":opt.param_groups[0]["lr"],
                        "head_lr":opt.param_groups[1]["lr"],"gradient_median":float(np.median(maxima)),
                        **{f"fit_{k}":float(v) for k,v in pd.DataFrame(records).mean().items()},**val,**memory_sample(device)})
        pd.DataFrame(history).to_csv(folder/"learning.csv",index=False)
        print(settings["id"],mode,epoch,round(value,5),round(history[-1]["seconds"],2),flush=True)
        if epoch in cfg["rungs"] or epoch==budget or epoch%4==0:
            atomic_save({"settings":settings,"mode":mode,"config_sha256":cfg["config_sha256"],"epoch":epoch,
                         "best":best,"selected_epoch":best_epoch,"history":history,
                         "weights":snapshot(net),"optimizer":opt.state_dict()},last)
    return {"settings":settings,"supervision":mode,"seed":cfg["seed"],"epochs":len(history),"selected_epoch":best_epoch,
            "score":float(best),"checkpoint":"best.pt","sha256":file_digest(folder/"best.pt"),
            "parameters":sum(p.numel() for p in net.parameters()),"updates":sum(r["updates"] for r in history),
            "initialization_sha256":file_digest(init) if init is not None else None}


def choose(candidates, n, require_wide=False):
    ranked=sorted(candidates,key=lambda a:(-a["score"],a["settings"]["id"]))
    chosen=ranked[:n]
    if require_wide and not any(x["settings"]["width"]==384 for x in chosen):
        chosen[-1]=next(x for x in ranked if x["settings"]["width"]==384)
    return chosen


def run(root,cancer,foundation,reference,previous,output,config,device):
    cfg=json.loads(config.read_text()) | {"config_sha256":file_digest(config)}
    device=resolve_device(device)
    seed_everything(cfg["seed"],cfg["threads"])
    output.mkdir(parents=True,exist_ok=True)
    data,_,masks,graph,tower,meta=setup(root,output,cancer,reference,foundation,device)
    archive=json.loads((previous/"provenance.json").read_text())
    require_same_panel(archive,{k:v for k,v in meta.items() if k in archive and k not in {"device"}})
    src=json.loads((previous/"selected.json").read_text())
    archive_spec={v["settings"]["id"]:v for v in src}
    def init(settings,mode):
        if settings["initialization"]!="pr15":
            return None
        source="wide_adaptive" if mode=="paired" else "wide_adaptive_rna"
        wt=previous/source/archive_spec[source]["checkpoint"]
        if file_digest(wt)!=archive_spec[source]["sha256"]:
            raise ValueError("Invalid PR #15 initialization")
        return wt
    write_json(output/"provenance.json",{**meta,"device":device,"torch":str(torch.__version__),
                "config_sha256":cfg["config_sha256"],"warm_start_source":file_digest(previous/"selected.json")})
    active=[{**cfg["settings"],**c} for c in cfg["candidates"]]
    phases=[]
    for i,budget in enumerate(cfg["rungs"][:2]):
        path=output/f"rung-{budget}.json"
        if path.is_file():
            completed=json.loads(path.read_text())
        else:
            completed=[run_trial(output/s["id"],data,masks,graph,tower,cfg,s,budget,device,init(s,"paired")) for s in active]
            write_json(path,completed)
        phases.append(completed)
        active=[v["settings"] for v in choose(completed,2 if i==0 else 1,require_wide=True)]
    # Retain a long 14M schedule by design. Also keep each screened result for comparison.
    s=active[0]
    selected=run_trial(output/s["id"],data,masks,graph,tower,cfg,s,cfg["rungs"][-1],device,init(s,"paired"))
    rna=run_trial(output/(s["id"]+"-rna"),data,masks,graph,tower,cfg,s,cfg["rna_control_epochs"],device,init(s,"rna"),"rna")
    write_json(output/"selected.json",[selected,rna])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("foundation","reference","previous","output","config"):
        p.add_argument("--"+key,required=True,type=Path)
    p.add_argument("--cancer",required=True,choices=("PDAC","GBM"))
    p.add_argument("--device",default="auto")
    a=p.parse_args()
    run(Path(__file__).resolve().parents[1],a.cancer,a.foundation,a.reference,a.previous,a.output,a.config,a.device)
