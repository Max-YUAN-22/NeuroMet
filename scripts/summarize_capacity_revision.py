"""Verify locked experiments and export aggregate capacity and head contrasts."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from data_pipeline.compass_cohorts import binary_metrics
from data_pipeline.download import file_digest
from metacompass.structured_clinical import bootstrap_counts, bootstrap_scores
from scripts.summarize_architecture_optimization import summarize_probes


def load_json(path):
    return json.loads(path.read_text())


def write_table(output, name, frame):
    frame.to_csv(output/f"{name}.csv", index=False)


def evaluate_head_delta(root, output, cfg):
    modes = ("pca", "native")
    metadata, reports, raw = {}, {}, {}
    for method in modes:
        folder = root/f"clinical-{method}"
        manifest = load_json(folder/"run.json")
        if file_digest(folder/"heads.pt") != manifest["checkpoint_sha256"]:
            raise ValueError("Clinical checkpoint digest mismatch")
        path = folder/"predictions.local.pt"
        if file_digest(path) != manifest["prediction_sha256"]:
            raise ValueError("Local prediction digest mismatch")
        metadata[method] = manifest
        reports[method] = pd.read_csv(folder/"metrics.csv").assign(readout=method)
        raw[method] = torch.load(path, weights_only=True, map_location="cpu")
    metrics = pd.concat(reports.values(), ignore_index=True)
    write_table(output, "clinical_by_cohort", metrics)
    keys = ["readout","key","source","seed","supervision","route"]
    values = ["auroc","auprc_average_precision","brier","rank_shift_median"]
    macro = metrics.groupby(keys,as_index=False)[values].mean()
    write_table(output, "clinical_macro", macro)
    for method in modes:
        for name in ("diagnostics", "selection", "macro_intervals"):
            write_table(output, f"clinical_{method}_{name}", pd.read_csv(root/f"clinical-{method}"/f"{name}.csv"))
    results, boot, points = [], {}, {}
    for index,(cohort, observed) in enumerate(raw["pca"].items()):
        other = raw["native"][cohort]
        if not torch.equal(observed["labels"],other["labels"]) or set(observed["scores"])!=set(other["scores"]):
            raise ValueError("Clinical patient outcome order or methods differ")
        y = observed["labels"].numpy()
        weights = bootstrap_counts(y,cfg["seed"]+index,500)
        for key,a in observed["scores"].items():
            if key == "immune/none":
                if not torch.equal(a,other["scores"][key]):
                    raise ValueError("Head comparison used two different immune references")
                continue
            x,z = a.numpy(),other["scores"][key].numpy()
            pair = [binary_metrics(y,p) for p in (x,z)]
            names = ("auroc", "auprc_average_precision")
            delta = np.array([pair[1][n]-pair[0][n] for n in names])
            diff = bootstrap_scores(y,z,weights)-bootstrap_scores(y,x,weights)
            lo,hi = np.quantile(diff,[.025,.975],axis=0)
            boot.setdefault(key,[]).append(diff)
            points.setdefault(key,[]).append(delta)
            results.append({"cohort":cohort,"key":key,"auroc_delta":delta[0],"ap_delta":delta[1],
                            "auroc_lo":lo[0],"auroc_hi":hi[0],"ap_lo":lo[1],"ap_hi":hi[1]})
    write_table(output,"native_vs_pca_by_cohort",pd.DataFrame(results))
    summary = []
    for key,parts in boot.items():
        delta = np.mean(points[key],axis=0)
        lo,hi = np.quantile(np.mean(parts,axis=0),[.025,.975],axis=0)
        summary.append({"key":key,"cohorts":len(parts),"auroc_delta":delta[0],"ap_delta":delta[1],
                        "auroc_lo":lo[0],"auroc_hi":hi[0],"ap_lo":lo[1],"ap_hi":hi[1]})
    write_table(output,"native_vs_pca_macro",pd.DataFrame(summary))
    return metadata


def plot_training(output, traces):
    fig,axes=plt.subplots(1,2,figsize=(10,4),sharey=True,layout="constrained")
    for ax,(cancer,part) in zip(axes,traces[traces.supervision.eq("paired")].groupby("cancer"),strict=True):
        for arm,traj in part.groupby("arm"):
            ax.plot(traj.optimizer_updates,traj.selection,label=arm.replace("_"," "))
            winner=traj[traj.new_best].iloc[-1]
            ax.scatter(winner.optimizer_updates,winner.selection,s=20,zorder=3)
        ax.set(title=cancer,xlabel="Optimizer updates",ylabel="Development selection score")
        ax.legend(frameon=False,fontsize=9)
    fig.savefig(output/"paired_training.png",dpi=180)
    plt.close(fig)


def run(root, output, repo):
    output.mkdir(parents=True,exist_ok=True)
    config = repo/"configs/capacity_revision.json"
    cfg = load_json(config)
    programs = {x["id"] for x in load_json(repo/"configs/ici_metabolic_programs.json")["programs"]}
    trace, summaries, protein, probes, detail, development, capacity = [], [], [], [], [], [], []
    provenance = {"code_and_config_sha256":{name:file_digest(repo/name) for name in (
        "configs/capacity_revision.json","models/pathway_routing.py","models/routed_metabolic.py",
        "metacompass/capacity_revision.py","metacompass/capacity_evaluation.py",
        "metacompass/architecture_evaluation.py","metacompass/architecture_clinical.py")},
        "fitting":{},"protein":{}}
    for cancer in ("PDAC","GBM"):
        fold = root/cancer.lower()
        meta = load_json(fold/"provenance.json")
        if meta["config_sha256"]!=file_digest(config):
            raise ValueError("Unexpected training configuration")
        provenance["fitting"][cancer] = meta
        choices = load_json(fold/"selected.json")
        if len(choices)!=len(cfg["arms"]) or len({c["updates"] for c in choices})!=1:
            raise ValueError("Fitting did not complete the capacity experiment")
        for chosen in choices:
            settings = chosen["settings"]
            arm = settings["id"]
            folder = fold/arm
            if file_digest(folder/chosen["checkpoint"])!=chosen["sha256"]:
                raise ValueError("Unexpected selected weights")
            epochs = pd.read_csv(folder/"learning.csv")
            epochs["optimizer_updates"] = epochs["updates"].cumsum()
            if len(epochs)!=cfg["epochs"]:
                raise ValueError("Prematurely stopped trial")
            chosen_row=epochs.loc[epochs.epoch.eq(chosen["selected_epoch"])].iloc[0]
            summaries.append({"cancer":cancer,**{k:v for k,v in chosen.items() if k!="settings"},**settings,
                              **{k:chosen_row[k] for k in epochs.columns if k.startswith("dev_")}})
            trace.append(epochs.assign(cancer=cancer,arm=arm,supervision=chosen["supervision"]))
        folder = root/f"protein-{cancer.lower()}"
        provenance["protein"][cancer] = load_json(folder/"run.json")
        for arr,table in ((protein,"native"),(detail,"native_pathways"),(probes,"frozen_pathways"),
                          (development,"historical_development"),(capacity,"latent_capacity")):
            arr.append(pd.read_csv(folder/f"{table}.csv").assign(cancer=cancer))
    write_table(output,"selected",pd.DataFrame(summaries))
    traces=pd.concat(trace,ignore_index=True)
    write_table(output,"learning_curves",traces)
    plot_training(output,traces)
    write_table(output,"protein_by_study",pd.concat(protein,ignore_index=True))
    write_table(output,"protein_pathways",pd.concat(detail,ignore_index=True))
    write_table(output,"protein_dev_replay",pd.concat(development,ignore_index=True))
    write_table(output,"latent_capacity",pd.concat(capacity,ignore_index=True))
    write_table(output,"protein_frozen_probes",summarize_probes(pd.concat(probes,ignore_index=True),programs,
                ["cancer","study","id","source","supervision","seed","route","probe"]))
    provenance["clinical"]=evaluate_head_delta(root,output,cfg)
    (output/"provenance.json").write_text(json.dumps(provenance,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    run(a.source,a.output,Path(__file__).resolve().parents[1])
