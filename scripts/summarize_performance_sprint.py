"""Verify checkpoints and export only study-level sprint outcomes."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from data_pipeline.download import file_digest


def read(path):
    return json.loads(path.read_text())


def export(out,name,frame):
    frame.to_csv(out/f"{name}.csv",index=False)


def plot(out,curves):
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout="constrained",sharey=True)
    for ax,(cancer,group) in zip(axes,curves[curves.supervision.eq("paired")].groupby("cancer"),strict=True):
        for name,d in group.groupby("candidate"):
            ax.plot(d.epoch,d.selection,label=name.replace("_"," "))
        ax.axvline(8,color=".6",linewidth=.8,linestyle="--")
        ax.axvline(16,color=".6",linewidth=.8,linestyle="--")
        ax.set(title=cancer,xlabel="Additional training epoch",ylabel="Neural development composite")
        ax.legend(frameon=False,fontsize=9)
    fig.savefig(out/"neural_curves.png",dpi=165)
    plt.close(fig)


def run(root,out,repo):
    out.mkdir(parents=True,exist_ok=True)
    neural,curves,search,protein,contrast,mixtures,statistics,programs=[],[],[],[],[],[],[],[]
    provenance={"folds":{},"code_and_config_sha256":{}}
    code_paths=("configs/performance_sprint.json","configs/performance_sprint_refinement.json",
        "metacompass/sprint_training.py","metacompass/sprint_finalize.py","metacompass/sprint_trans.py",
        "metacompass/sprint_tcga.py","metacompass/sprint_evaluation.py","metacompass/sprint_clinical.py",
        "models/sprint_decoder.py","models/routed_metabolic.py")
    provenance["code_and_config_sha256"]={k:file_digest(repo/k) for k in code_paths}
    for name in ("pdac","gbm"):
        cancer=name.upper()
        fold=root/name
        selected=read(fold/"model_selection.json")
        network=read(fold/"provenance.json")
        expected=provenance["code_and_config_sha256"]["configs/performance_sprint.json"]
        if selected["config_sha256"]!=expected or network["config_sha256"]!=expected:
            raise ValueError("Training protocol does not match report")
        methods={"selected":selected["selected"],"mandatory_wide":selected["mandatory_wide"]}
        if selected["additional_finalist"] is not None:
            methods["additional_finalist"]=[selected["additional_finalist"]]
        for k,rows in methods.items():
            for trial in rows:
                settings=trial["settings"]
                target=fold/(settings["id"]+("-rna" if trial["supervision"]=="rna" else ""))/trial["checkpoint"]
                if file_digest(target)!=trial["sha256"]:
                    raise ValueError("Final candidate weights changed")
                neural.append({"cancer":cancer,"track":k,**{k:v for k,v in trial.items() if k!="settings"},**settings})
        for f in sorted(fold.glob("rung-*.json")):
            for r in read(f):
                search.append({"cancer":cancer,"rung":int(f.stem.split("-")[-1]),
                               **{k:v for k,v in r.items() if k not in {"settings","checkpoint"}},
                               **r["settings"]})
        for f in sorted(fold.glob("*/learning.csv")):
            suffix=f.parent.name.endswith("-rna")
            curves.append(pd.read_csv(f).assign(cancer=cancer,candidate=f.parent.name,
                                                supervision="rna" if suffix else "paired"))
        records={}
        for label,p in {"sparse":root/f"trans-{name}","sparse_refined":root/f"trans-{name}-refined",
                        "tcga":root/"tcga"/name,"tcga_refined":root/"tcga-refined"/name}.items():
            records[label]=read(p/"selected.json")
            checkpoint=p/("transfer.pt" if label.startswith("tcga") else "trans.pt")
            if file_digest(checkpoint)!=records[label]["checkpoint_sha256"]:
                raise ValueError("Statistical checkpoint mismatch")
            statistics.append(pd.read_csv(p/"development.csv").assign(cancer=cancer,family=label))
        held=root/f"protein-{name}"
        result=read(held/"run.json")
        lock=read(held/"locked.json")
        if file_digest(held/"locked.json")!=result["lock_sha256"]:
            raise ValueError("Protein lock mismatch")
        protein.append(pd.read_csv(held/"protein.csv").assign(cancer=cancer))
        contrast.append(pd.read_csv(held/"paired.csv").assign(cancer=cancer))
        detail = pd.read_csv(held/"features.csv")
        programs.append(detail[detail["endpoint"].eq("program")].assign(cancer=cancer))
        mixtures.append(pd.read_csv(held/"development.csv").assign(cancer=cancer))
        provenance["folds"][cancer]={"neural":network,"selection":selected,"classical":records,
                                     "held_protein":result,"blend_lock":lock}
    for label,rows in (("neural_rungs",search),("neural_selected",neural)):
        export(out,label,pd.DataFrame(rows))
    for label,rows in (("neural_curves",curves),("statistical_hpo",statistics),("protein_development",mixtures),
                        ("protein",protein),("protein_paired",contrast),("protein_programs",programs)):
        export(out,label,pd.concat(rows,ignore_index=True))
    plot(out,pd.concat(curves,ignore_index=True))
    clinical=root/"clinical"
    m=read(clinical/"run.json")
    if file_digest(clinical/"heads.pt")!=m["heads_sha256"]:
        raise ValueError("Clinical checkpoint mismatch")
    provenance["clinical"]=m
    for n in ("by_cohort","macro","development","locked_choices"):
        export(out,"clinical_"+n,pd.read_csv(clinical/f"{n}.csv"))
    ids=pd.concat(protein,ignore_index=True)
    cl=pd.read_csv(clinical/"macro.csv")
    archive_probes = pd.read_csv(repo/"docs/capacity-revision-results/protein_frozen_probes.csv")
    archived_programs = (archive_probes[archive_probes["panel"].eq("curated_program")]
                         .groupby(["cancer","id","route","probe"])["spearman"].mean())
    results=[]
    for cancer,target in (("PDAC",.420),("GBM",.460)):
        for endpoint,goal in (("gene",target),("program",.450)):
            subset=ids[(ids["cancer"]==cancer)&(ids["endpoint"]==endpoint)&(ids["study"]=="macro")]
            p=subset[subset["method"].eq("sprint_locked")].iloc[0]
            if endpoint=="gene":
                archived=subset[subset["method"].str.startswith("pr14_")]
                b=archived.loc[archived["spearman"].idxmax()]
                baseline, baseline_name = b.spearman, b.method
            else:
                archived=archived_programs.loc[cancer]
                label, route, probe = archived.idxmax()
                baseline, baseline_name = archived.max(), f"Archived {label}, {route} {probe} probe"
            results.append({"scope":cancer,"endpoint":endpoint,"observed":p.spearman,
                            "target":goal,"challenge_met":bool(p.spearman>=goal),
                            "baseline":baseline,"baseline_name":baseline_name})
    for endpoint,threshold,control in (("auroc",.680,"strong_history_auroc"),
                                       ("auprc",.550,"strong_history")):
        m=cl[(cl["method"]=="protein_routes")&(cl["reference"]==control)].iloc[0]
        val=float(m[endpoint])
        results.append({"scope":"ICI LOCO","endpoint":endpoint,"observed":val,"target":threshold,
                        "challenge_met":val>=threshold,"baseline":val-float(m[endpoint+"_delta"]),
                        "baseline_name":control})
    export(out,"challenge",pd.DataFrame(results))
    (out/"provenance.json").write_text(json.dumps(provenance,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    run(a.source,a.output,Path(__file__).resolve().parents[1])
