"""Lock a mixture on development pairs and evaluate every comparator on the held cancer."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from data_pipeline.download import file_digest
from data_pipeline.research import registry_at
from metacompass.architecture_evaluation import load_spec
from metacompass.architecture_search import prepare_development_targets, setup
from metacompass.cancer_generalization import vector_spearman
from metacompass.protein import seed_everything, statistics, write_json
from metacompass.proteomic_transfer import fit_cis_ridge, predict_cis
from metacompass.reference_benchmark import build_panels, prepare, require_same_panel
from metacompass.sprint_tcga import projection
from metacompass.sprint_trans import gene_program, predict, score, targets
from models.compass_adapter import resolve_device


def load_local(dirpath, checkpoint, config):
    meta=json.loads((dirpath/"selected.json").read_text())
    path=dirpath/checkpoint
    if meta["config_sha256"]!=file_digest(config) or file_digest(path)!=meta["checkpoint_sha256"]:
        raise ValueError("Invalid development model manifest")
    return torch.load(path,weights_only=True,map_location="cpu"),meta


def select_local(original, refinement, checkpoint, config):
    base, first = load_local(original,checkpoint,config)
    alternate, second = load_local(refinement,checkpoint,config)
    require_same_panel(first,{k:second[k] for k in ("counts","sources","duplicates","foundation_sha256","registry_sha256")})
    declared = config.with_name("performance_sprint_refinement.json")
    if second["refinement_sha256"] != file_digest(declared):
        raise ValueError("Undeclared refinement")
    choices = {"original":first["selection"],"refinement":second["selection"]}
    winner = max(choices,key=lambda k:choices[k]["selection"])
    weights,meta = (base,first) if winner=="original" else (alternate,second)
    return weights,{**meta,"stage":winner,"development_candidates":choices}


def trained_models(search, old, source="sprint", *, track="selected"):
    root=search if source=="sprint" else old
    entries=(json.loads((root/"model_selection.json").read_text())[track]
             if source=="sprint" else json.loads((root/"selected.json").read_text()))
    specs=[]
    for result in entries:
        s=result["settings"]
        if source=="pr14" and s["family"]!="sparse":
            continue
        if source=="pr14":
            path=root/s["family"]/f"{s['id']}-{result['supervision']}-{result['seed']}"/result["checkpoint"]
        else:
            folder=s["id"]+("-rna" if result["supervision"]=="rna" else "")
            path=root/folder/result["checkpoint"]
        label = "student" if source=="sprint" else s["family"]
        specs.append({**result,"source":source,"path":path,"id":f"{label}_{result['supervision']}_{result['seed']}"})
    return specs


def archived_foundation_control(path):
    archive = json.loads((path/"foundation_promotion.json").read_text())
    record = next(t for t in archive if t["supervision"]=="paired" and t["settings"]["id"]=="matched_partial")
    s = record["settings"]
    folder = path/s["family"]/f"{s['id']}-paired-{record['seed']}"
    return {**record, "source": "pr14", "id": "pr14_partial", "path": folder/record["checkpoint"]}


def original_wide(path):
    archived = json.loads((path/"selected.json").read_text())
    record = next(r for r in archived if r["settings"]["id"] == "wide_adaptive")
    return {**record, "source": "capacity", "id": "pr15_wide_adaptive",
            "path": path/"wide_adaptive"/record["checkpoint"]}


@torch.no_grad()
def neural_outputs(model,d,device,study=None):
    append=[]
    for k in range(0,len(d["x"]),64):
        shard={a:b[k:k+64] for a,b in d.items()}
        raw=model.encode(shard,device)
        values=model.predicted(raw,study)
        append.append([t.cpu().numpy() for t in values[:3]])
    return [np.concatenate(v) for v in zip(*append,strict=True)]


def development_anchor(data, cfg):
    """Replay the inductive cis policy inside development, excluding the query study."""
    anchors = {}
    for name, d in data["train"].items():
        x = d["x"].masked_fill(~d["seen"], torch.nan).numpy()
        y = d["protein"].numpy()
        center,scale,_ = statistics(x)
        fit = fit_cis_ridge((x-center)/scale,y,cfg["ridge_penalty"])
        measured = (np.isfinite(x)&np.isfinite(y)).sum(0)>=cfg["min_protein_samples"]
        anchors[name] = center,scale,fit,measured
    for name, d in data["validation"].items():
        x = d["x"].masked_fill(~d["seen"], torch.nan).numpy()
        values,mask = [],[]
        for k,(center,scale,fit,eligible) in anchors.items():
            if k==name:
                continue
            prediction = predict_cis((x-center)/scale,fit)
            values.append(np.where(eligible,prediction,0))
            mask.append(eligible)
        d["cis"] = torch.from_numpy((np.sum(values,axis=0)/np.sum(mask,axis=0).clip(1)).astype(np.float32))


def branch_predictions(model, bank, storage, trans, tcga, metas, device, codes=None):
    coeff, indic=trans["coef"].numpy(),trans["index"].numpy()
    config=tcga["selected"]
    results={}
    for n,d in bank.items():
        directly, residual, prog=neural_outputs(model,d,device,None if codes is None else codes[n])
        sparse_r=predict(d["x"].numpy(),indic,coeff)*metas["trans"]["selection"]["scale"]
        factors=projection(d,storage,tcga["basis"])[:,:config["components"]]
        decoded=factors@tcga["coef"].numpy()
        results[n]={"cis":d["cis"].numpy(),"direct":directly,
                    "gene":{"neural":residual,"sparse":sparse_r,"tcga":config["scale"]*decoded[:,:-7]},
                    "program":{"neural":prog,"tcga":decoded[:,-7:]}}
    return results


def options(cfg):
    methods=("neural","sparse","tcga")
    weights=[]
    for method in methods:
        for amount in cfg["residual_scales"]:
            weights.append({method:amount})
    fractions=set(cfg["blend_weights"])
    fractions=sorted((fractions|{1-x for x in fractions})-{0.,1.})
    for first,second in itertools.combinations(methods,2):
        for amount in fractions:
            weights.append({first:amount, second:1-amount})
    weights.append({m:1/3 for m in methods})
    weights.append({})
    for setting in weights:
        yield {"weights":setting,"program_source":"gene","program_mix":0.}
        for source in ("neural","tcga"):
            for amount in cfg["program_head_weights"]:
                if amount==0:
                    continue
                yield {"weights":setting,"program_source":source,"program_mix":amount}


def apply(setting,d,membership):
    y=d["cis"].copy()
    for key,w in setting["weights"].items():
        y+=w*d["gene"][key]
    # The program blend yields a prospective score before any held protein is inspected.
    g=gene_program(y,membership)
    w=setting["program_mix"]
    if w:
        g=(1-w)*g+w*d["program"][setting["program_source"]]
    return y,g


def dev_select(predictions,validation,membership,cfg):
    truths={k:targets(v,membership) for k,v in validation.items()}
    rows=[]
    for setting in options(cfg):
        values=[]
        for name,d in predictions.items():
            y,p=apply(setting,d,membership)
            values.append(score(*truths[name],y,p))
        result=np.nanmean(values,axis=0)
        if not np.isfinite(result[:2]).all():
            raise ValueError("Insufficient development support to lock a protein forecast")
        rows.append({"mix":setting,"gene":float(result[0]),"program":float(result[1]),
                     "selection":float(cfg["selection_weights"]["gene"]*result[0]+cfg["selection_weights"]["program"]*result[1])})
    return sorted(rows,key=lambda r:(-r["selection"],json.dumps(r["mix"],sort_keys=True)))


def pr14_predictions(specs, test, graph, tower, masks, count, device):
    by={k:{} for k in test}
    for spec in specs:
        if spec["supervision"]!="paired":
            continue
        model=load_spec(spec,graph,tower,count,masks,device)
        for n,d in test.items():
            _,r,p=neural_outputs(model,d,device)
            by[n][f"pr14_{spec['seed']}"]=(d["cis"].numpy()+r,p)
    return by


def intervals(a):
    lo,hi=np.quantile(a,[.025,.975])
    return {"ci_lo":float(lo),"ci_hi":float(hi)}


def summarize(studies, output, cfg, features):
    rows, ci, details = [], [], []
    macros={}
    for i,(name, (targets_, models)) in enumerate(studies.items()):
        labels=list(models)
        scores0={key:score(*targets_,*val) for key,val in models.items()}
        for pos, endpoint in enumerate(("gene","program")):
            rank_target=targets_[pos]
            estimate=np.array([scores0[method][pos] for method in labels])
            by_feature, measured = vector_spearman(rank_target, [models[k][pos] for k in labels], 10)
            for method, corr in zip(labels, by_feature, strict=True):
                details.extend({"study": name, "endpoint": endpoint, "method": method, "feature": feature,
                                "spearman": float(rho), "measured": int(count)}
                               for feature, rho, count in zip(features[pos], corr, measured, strict=True))
            draws=[]
            rng=np.random.default_rng(cfg["seed"]+i)
            for rep in range(160):
                ix=rng.integers(0,len(rank_target),len(rank_target))
                rho,_=vector_spearman(rank_target[ix],[models[k][pos][ix] for k in labels],10)
                draws.append(np.nanmean(rho,axis=1))
            draws=np.stack(draws)
            macros.setdefault(endpoint,[]).append((labels,estimate,draws))
            for j,method in enumerate(labels):
                rows.append({"study":name,"endpoint":endpoint,"method":method,
                             "spearman":estimate[j],"scoreable":scores0[method][pos+2],
                             "patients":len(rank_target),**intervals(draws[:,j])})
    for endpoint,parts in macros.items():
        names=parts[0][0]
        estimate=np.mean([p[1] for p in parts],axis=0)
        draws=np.mean([p[2] for p in parts],axis=0)
        archived=[i for i,k in enumerate(names) if k.removeprefix("pr14_").isdigit()]
        comparator=draws[:,archived].mean(1)
        compare_point=estimate[archived].mean()
        rows.append({"study":"macro","endpoint":endpoint,"method":"pr14_two_seed_mean",
                     "spearman":float(compare_point),**intervals(comparator)})
        for j,key in enumerate(names):
            rows.append({"study":"macro","endpoint":endpoint,"method":key,"spearman":estimate[j],**intervals(draws[:,j])})
            ci.append({"endpoint":endpoint,"method":key,"reference":"pr14_two_seed_mean",
                       "delta":float(estimate[j]-compare_point),**intervals(draws[:,j]-comparator)})
        for control in ("pr14_partial","pr15_wide_24","cis"):
            if control not in names:
                continue
            idx = names.index(control)
            for method in ("sprint_locked","long_wide"):
                if method not in names or method == control:
                    continue
                j = names.index(method)
                ci.append({"endpoint":endpoint,"method":method,"reference":control,
                           "delta":float(estimate[j]-estimate[idx]),**intervals(draws[:,j]-draws[:,idx])})
    pd.DataFrame(rows).to_csv(output/"protein.csv",index=False)
    pd.DataFrame(ci).to_csv(output/"paired.csv",index=False)
    pd.DataFrame(details).to_csv(output/"features.csv",index=False)


def run(root,fold,foundation,reference,search,trans_dir,tcga_dir,old,previous,output,config,device):
    output.mkdir(parents=True,exist_ok=False)
    cfg=json.loads(config.read_text())
    device=resolve_device(device)
    seed_everything(cfg["seed"],cfg["threads"])
    trans,trans_meta=select_local(trans_dir,trans_dir.with_name(trans_dir.name+"-refined"),"trans.pt",config)
    tcga,tcga_meta=select_local(tcga_dir,tcga_dir.parent.with_name(tcga_dir.parent.name+"-refined")/tcga_dir.name,
                                "transfer.pt",config)
    storage=torch.load(reference/"preprocessing.pt",weights_only=True,map_location="cpu")
    expected=storage["meta"]
    require_same_panel(trans_meta,expected)
    require_same_panel(tcga_meta,expected)
    neural=json.loads((search/"provenance.json").read_text())
    require_same_panel(neural,expected)
    if neural["config_sha256"]!=file_digest(config):
        raise ValueError("Different wide optimization protocol")
    data,paths,masks,graph,meta=prepare(root,output,storage["cfg"],fold,foundation,device,storage,
                                      development_only=True,with_prefix=False)
    prepare_development_targets(data,masks[-1],storage["cfg"],training_residual=False)
    development_anchor(data,storage["cfg"])
    _,_,_,_,tower,_=setup(root,output,fold,reference,foundation,device,data=data)
    count=len(data["train"])
    members=masks[-1][-7:]
    specs=trained_models(search,old)
    paired=next(s for s in specs if s["supervision"]=="paired")
    net=load_spec(paired,graph,tower,count,masks,device)
    metas={"trans":trans_meta,"tcga":tcga_meta}
    prediction=branch_predictions(net,data["validation"],storage,trans,tcga,metas,device)
    ranking=dev_select(prediction,data["validation"],members,cfg)
    write_json(output/"locked.json",{"fold":fold,"winner":ranking[0],"neural_sha256":paired["sha256"],
                "trans_sha256":trans_meta["checkpoint_sha256"],"tcga_sha256":tcga_meta["checkpoint_sha256"],
        "candidate_manifest_sha256":file_digest(search/"model_selection.json"),
        "trans_stage":trans_meta["stage"],"tcga_stage":tcga_meta["stage"]})
    pd.DataFrame(ranking).assign(mix=lambda v:v["mix"].map(json.dumps)).to_csv(output/"development.csv",index=False)
    print(fold,"development lock",ranking[0],flush=True)
    del data,prediction
    test,_,_,_,_=prepare(root,output,storage["cfg"],fold,foundation,device,storage,with_prefix=True)
    tested=test["test"]
    archived_specs = trained_models(search, old, "pr14")
    archives=pr14_predictions(archived_specs,tested,graph,tower,masks,count,device)
    forecasts=branch_predictions(net,tested,storage,trans,tcga,metas,device)
    controls = {}
    control_specs = {"long_wide": trained_models(search, old, track="mandatory_wide")[0],
                     "pr15_wide_24": original_wide(previous),
                     "pr14_partial": archived_foundation_control(old)}
    for name, spec in control_specs.items():
        if spec["sha256"] == paired["sha256"]:
            controls[name] = {n: (z["cis"] + z["gene"]["neural"], z["program"]["neural"])
                              for n, z in forecasts.items()}
            continue
        control = load_spec(spec, graph, tower, count, masks, device)
        by_study = {}
        for study, d in tested.items():
            _, residual, program = neural_outputs(control, d, device)
            by_study[study] = d["cis"].numpy() + residual, program
        controls[name] = by_study
        del control
    results={}
    for name,d in tested.items():
        data_pred=forecasts[name]
        p=data_pred["program"]
        single={"neural":(data_pred["cis"]+data_pred["gene"]["neural"],p["neural"]),
                "trans":apply({"weights":{"sparse":1.},"program_mix":0.},data_pred,members),
                "tcga":apply({"weights":{"tcga":1.},"program_source":"tcga",
                              "program_mix":tcga["selected"]["program_mix"]},data_pred,members),
                "cis":(data_pred["cis"],gene_program(data_pred["cis"],members))}
        all_predictions={"sprint_locked":apply(ranking[0]["mix"],data_pred,members),**single,
                         **{k: v[name] for k,v in controls.items()}, **archives[name]}
        results[name]=(targets(d,members),all_predictions)
    genes, paths, *_ = build_panels(root, registry_at(root)[0])
    summarize(results,output,cfg,(genes, [p['id'] for p in paths[-7:]]))
    checksums = {k: s["sha256"] for k, s in control_specs.items()}
    checksums.update({f"pr14_{s['seed']}":s["sha256"] for s in archived_specs if s["supervision"]=="paired"})
    write_json(output/"run.json",{"device":device,"config_sha256":file_digest(config),
                                  "lock_sha256":file_digest(output/"locked.json"),
                                  "control_weights_sha256":checksums, "torch":str(torch.__version__), **meta})
    print("Held-cancer complete",fold,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("foundation","reference","search","trans","tcga","old","previous","output","config"):
        p.add_argument("--"+key,required=True,type=Path)
    p.add_argument("--cancer",required=True,choices=("PDAC","GBM"))
    p.add_argument("--device",default="auto")
    a=p.parse_args()
    run(Path(__file__).resolve().parents[1],a.cancer,a.foundation,a.reference,a.search,a.trans,a.tcga,a.old,a.previous,a.output,a.config,a.device)
