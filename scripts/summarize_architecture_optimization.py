"""Publish verified non-patient summaries of architecture optimization runs."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from data_pipeline.download import file_digest
from metacompass.architecture_search import FAMILIES


def load_json(path):
    return json.loads(path.read_text())


def trial_path(fold, row):
    settings=row["settings"]
    return fold/settings["family"]/f'{settings["id"]}-{row["supervision"]}-{row["seed"]}'


def export(frame, directory, name):
    frame.to_csv(directory/f"{name}.csv",index=False)


def plot(curves, selected, output):
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout="constrained",sharey=True)
    col={family:k for family,k in zip(FAMILIES,("tab:blue","tab:orange","tab:green"),strict=True)}
    for ax, (cancer,group) in zip(axes,selected[selected.supervision.eq("paired")].groupby("cancer"),strict=True):
        for record in group.itertuples():
            trace=curves[(curves.cancer==cancer)&(curves.family==record.family)&
                         (curves.trial==record.trial)&(curves.supervision=="paired")&(curves.seed==record.seed)]
            ax.plot(trace.epoch,trace.selection,color=col[record.family],
                    linestyle="-" if record.seed==3019 else "--",
                    label=f"{record.family} / {record.seed}")
            point=trace.loc[trace.epoch.eq(record.selected_epoch),"selection"].iat[0]
            ax.scatter([record.selected_epoch],[point],color=col[record.family],s=20)
        ax.set(title=cancer,xlabel="Epoch",ylabel="Development selection score")
        ax.legend(frameon=False,fontsize=8,ncol=2)
    fig.savefig(output/"development_training.png",dpi=180)
    plt.close(fig)


def summarize_probes(raw, programs, keys):
    data=raw.assign(panel=raw.pathway.map(lambda a: "curated_program" if a in programs else "reactome"))
    return data.groupby([*keys,"panel"],as_index=False).agg(
        spearman=("spearman","mean"), scored=("spearman","count"), median_support=("observed_patients","median"))


def run(source, output, root):
    output.mkdir(parents=True,exist_ok=True)
    protocol={p:file_digest(root/p) for p in ("configs/architecture_search.json","configs/structured_clinical.json",
                 "metacompass/architecture_search.py","metacompass/architecture_evaluation.py",
                 "metacompass/architecture_clinical.py","models/routed_metabolic.py",
                 "models/proteomic_transfer.py","data_pipeline/research.py","metacompass/reference_benchmark.py")}
    programs={x["id"] for x in load_json(root/"configs/ici_metabolic_programs.json")["programs"]}
    provenance={"code_and_config_sha256":protocol,"search":{},"protein":{}}
    phases={"screening":[],"promotion":[],"foundation_promotion":[],"selected":[]}
    curve, gradient, methods, probes, details, original_dev=[],[],[],[],[],[]
    for name in ("pdac","gbm"):
        folder=source/name
        cancer=name.upper()
        manifest=load_json(folder/"provenance.json")
        if manifest["config_sha256"]!=protocol["configs/architecture_search.json"]:
            raise ValueError("Provenance config mismatch")
        provenance["search"][cancer]=manifest
        visited=set()
        for stage,values in phases.items():
            for row in load_json(folder/f"{stage}.json"):
                path=trial_path(folder,row)
                if file_digest(path/row["checkpoint"])!=row["sha256"]:
                    raise ValueError("HPO checkpoint hash mismatch")
                settings={("trial" if k=="id" else k):v for k,v in row["settings"].items()}
                tab=pd.read_csv(path/"learning.csv")
                at=tab.loc[tab.epoch.eq(row["selected_epoch"])]
                columns=[k for k in tab.columns if k.startswith("dev_")]
                scores={k:at[k].iat[0] for k in columns}
                values.append({"cancer":cancer,**{k:v for k,v in row.items() if k!="settings"},**settings,**scores})
                if path not in visited:
                    visited.add(path)
                    label={"cancer":cancer,"family":settings["family"],"trial":settings["trial"],
                           "seed":row["seed"],"supervision":row["supervision"]}
                    curve.append(tab.assign(**label))
                    for g in sorted(path.glob("gradient_*.csv")):
                        gradient.append(pd.read_csv(g).assign(**label))
        protein=source/f"protein-{name}"
        proof=load_json(protein/"run.json")
        if proof["scope"]!="test" or proof["device"]!=manifest["device"]:
            raise ValueError("Unexpected protein evaluation protocol")
        provenance["protein"][cancer]=proof
        methods.append(pd.read_csv(protein/"native.csv").assign(cancer=cancer))
        probes.append(pd.read_csv(protein/"frozen_pathways.csv").assign(cancer=cancer))
        details.append(pd.read_csv(protein/"native_pathways.csv").assign(cancer=cancer))
        original_dev.append(pd.read_csv(protein/"historical_development.csv").assign(cancer=cancer))
    for phase,records in phases.items():
        export(pd.DataFrame(records),output,phase)
    dev=source/"routing-development"
    provenance["development_audit"]=load_json(dev/"run.json")
    export(pd.read_csv(dev/"gradient_route.csv"),output,"legacy_gradient_routes")
    export(pd.concat(original_dev,ignore_index=True),output,"legacy_development_scores")
    keys=["study","family","id","source","supervision","seed","route","probe"]
    dev_stats=summarize_probes(pd.read_csv(dev/"frozen_pathways.csv"),programs,keys)
    export(dev_stats,output,"development_probes_by_study")
    outer_stats=summarize_probes(pd.concat(probes,ignore_index=True),programs,["cancer",*keys])
    export(outer_stats,output,"external_probes_by_study")
    export(outer_stats.groupby(["cancer","family","source","id","supervision","probe","route","panel"],as_index=False)
           .spearman.agg(["mean","std","count"]).reset_index(drop=True),output,"external_probe_macro")
    native=pd.concat(methods,ignore_index=True)
    export(native,output,"external_native_by_study")
    export(pd.concat(details,ignore_index=True),output,"external_native_pathways")
    export(native.groupby(["cancer","family","source","id","supervision","output"],as_index=False)
           [["gene_rho","path_rho","program_rho"]].mean(),output,"external_native_macro")
    trace=pd.concat(curve,ignore_index=True)
    export(trace,output,"hpo_learning_curves")
    export(pd.concat(gradient,ignore_index=True),output,"hpo_gradients")
    plot(trace,pd.DataFrame(phases["selected"]),output)
    clinical=source/"clinical"
    clinical_record=load_json(clinical/"run.json")
    if file_digest(clinical/"heads.pt")!=clinical_record["checkpoint_sha256"]:
        raise ValueError("Clinical weight hash mismatch")
    if clinical_record["search_sha256"]!=protocol["configs/architecture_search.json"]:
        raise ValueError("Clinical selection protocol mismatch")
    provenance["clinical"]=clinical_record
    for n in ("metrics","contrasts","diagnostics","selection","macro_intervals"):
        export(pd.read_csv(clinical/f"{n}.csv"),output,"clinical_"+n)
    metrics=pd.read_csv(clinical/"metrics.csv")
    columns=["auroc","auprc_average_precision","brier","rank_shift_median"]
    clinical_groups=["key","source","family","supervision","route","seed"]
    grouped=metrics.groupby(clinical_groups)
    macro=grouped[columns].mean()
    variability=grouped[["auroc","auprc_average_precision"]].agg(["std","min","max"])
    variability.columns=[f"{m}_{stat}_across_cohorts" for m,stat in variability.columns]
    macro=macro.join(variability).reset_index()
    export(macro,output,"clinical_macro_by_seed")
    macro["model_family"] = macro.apply(lambda r: r["key"].split("/")[-1].rsplit("_",2)[0]
                                        if r["source"]=="foundation_control" else r["family"],axis=1)
    summary=macro.groupby(["source","model_family","supervision","route"])[columns].agg(["mean","std"])
    summary.columns=[f"{m}_{stat}" for m,stat in summary.columns]
    export(summary.reset_index(),output,"clinical_macro")
    (output/"provenance.json").write_text(json.dumps(provenance,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    run(a.source,a.output,Path(__file__).resolve().parents[1])
