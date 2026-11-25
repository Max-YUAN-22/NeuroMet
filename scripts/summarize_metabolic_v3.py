"""Export aggregate provenance and full metabolite-level benchmark evidence."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from data_pipeline.metabolic_v3 import json_file
from metacompass.unitedmet_reference import STUDIES, sha256


def read_json(path):
    return json.loads(path.read_text())


def paper_figure(path):
    """Read published Fig. 2b blocks and keep publication evidence distinct from execution."""
    table=pd.read_excel(path,sheet_name="Figure 2b",header=None)
    parts=[]
    for study in STUDIES:
        starts=np.flatnonzero(table.iloc[0].eq(study).to_numpy())
        if len(starts)!=1:
            raise ValueError(f"Unexpected Fig. 2b figure layout for {study}")
        i=starts.item()
        if table.iat[1,i]!="metabolite":
            raise ValueError("Unexpected metabolite header in publication")
        names=table.iloc[2:,i]
        rho=pd.to_numeric(table.iloc[2:,i+1],errors="coerce")
        use=names.notna()&rho.notna()
        sig=table.iloc[2:,i+2].astype(str).str.casefold().eq("true")
        parts.append(pd.DataFrame({"target":study,"feature":names[use],"published_spearman":rho[use],
                                   "published_positive_significant":sig[use]&rho[use].gt(0)}))
    return pd.concat(parts,ignore_index=True)


def paper_methods(path):
    table = pd.read_excel(path, sheet_name="Figure 2c", header=1)
    totals=table.loc[table.method.isin(("Lasso","MIRTH","UnitedMet")),
                     ["dataset","method","well_predicted_percentage"]].copy()
    columns=["feature","published_spearman","p_adjusted","significant","method","dataset"]
    detail=table.iloc[:, :len(columns)].set_axis(columns, axis=1)
    detail=detail[detail.method.isin(("Lasso","MIRTH","UnitedMet"))].copy()
    detail["published_spearman"]=pd.to_numeric(detail.published_spearman,errors="coerce")
    totals["well_predicted_percentage"]=pd.to_numeric(totals.well_predicted_percentage)
    return totals, detail


def compare(author, paper, reported, output):
    published=(paper.groupby("target",sort=False)
               .agg(published_numeric_entries=("feature","size"),published_median=("published_spearman","median"))
               .reset_index())
    published=published.merge(reported[reported.method.eq("UnitedMet")][["dataset","well_predicted_percentage"]],
                              left_on="target",right_on="dataset").drop(columns="dataset")
    current=[]
    for label,folder in author:
        run=read_json(folder/"run.json")
        result=pd.read_csv(folder/"per_metabolite.csv")
        detail=result.merge(paper[paper.target.eq(run["target"])],on="feature",how="left",validate="one_to_one")
        detail.insert(0,"execution",label)
        detail.insert(1,"target_study",run["target"])
        current.append(detail)
    details=pd.concat(current,ignore_index=True)
    summary=[]
    for (name,study),block in details.groupby(["execution","target_study"]):
        joined=block.dropna(subset=["published_spearman"])
        summary.append({"execution":name,"target":study,"reproduced_metabolites":len(block),
                        "reproduced_median":block.median_rho.median(),"matched_by_exact_name":len(joined),
                        "reproduced_positive_sig_fraction":(block.median_rho.gt(0)&block.sig_in_most).mean(),
                        "reproduction_vs_paper_rho_across_metabolites":joined[["median_rho","published_spearman"]].corr(
                            method="spearman").iloc[0,1]})
    published.to_csv(output/"published_fig2_summary.csv",index=False)
    details.to_csv(output/"author_per_metabolite.csv",index=False)
    final=pd.DataFrame(summary).merge(published,on="target")
    final.to_csv(output/"author_replication_summary.csv",index=False)
    return details


def study_summaries(frame, replicates, output):
    scored=frame[frame.status.eq("scored")]
    primary=scored[scored.protocol.eq("inductive")]
    references=primary.pivot(index=["held_study","metabolite_id"],columns="model",values="spearman")
    rows=[]
    for (protocol,held,model),group in scored.groupby(["protocol","held_study","model"]):
        point=group.spearman
        row={"protocol":protocol,"held_study":held,"model":model,"scored_metabolites":len(group),
             "median_spearman":float(point.median()),"positive_fraction":float(point.gt(0).mean()),
             "median_percentile_rmse":float(group.percentile_rmse.median()),
             "median_percentile_mae":float(group.percentile_mae.median())}
        if protocol=="inductive":
            ref=references.loc[held].reindex(group.metabolite_id)
            if ref.ridge.isna().any():
                raise ValueError("Different scored support in inductive model comparison")
            row.update(fraction_above_ridge=float(np.mean(point.to_numpy()>ref.ridge.to_numpy())),
                       fraction_above_train_mean=float(np.mean(point.to_numpy()>ref.train_mean.to_numpy())))
        rows.append(row)
    table=pd.DataFrame(rows).merge(replicates,on=["protocol","held_study","model"],validate="one_to_one")
    table.to_csv(output/"study_summary.csv",index=False)
    metrics=["median_spearman","median_percentile_rmse","median_percentile_mae","positive_fraction",
             "fraction_above_ridge","fraction_above_train_mean"]
    (table.groupby(["protocol","model"])[metrics].mean()
          .rename(columns={"median_spearman":"mean_study_median_spearman"})
          .reset_index().to_csv(output/"macro_summary.csv",index=False))
    return table


def plot_results(table, author, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    primary=table[table.protocol.eq("inductive")]
    methods=primary.groupby("model").median_spearman.mean().sort_values().index
    fig, axes=plt.subplots(1,4,sharex=True,sharey=True,figsize=(11,4.4),layout="constrained")
    for ax, study in zip(axes,STUDIES,strict=True):
        points=primary[primary.held_study.eq(study)].set_index("model").loc[methods]
        y=np.arange(len(methods))
        ax.hlines(y,points.rho_ci_lo,points.rho_ci_hi,color="#48788d",linewidth=1.4)
        ax.scatter(points.median_spearman,y,color="#164062",s=24)
        ax.axvline(0,color="0.72",linewidth=.8)
        ax.set_title(study)
        ax.set_xlabel("Median Spearman")
        ax.set_yticks(y,methods.str.replace("_"," "))
    fig.savefig(output/"inductive_study_intervals.png",dpi=160)
    plt.close(fig)

    full=author[author.execution.eq("notebook_4000_step_budget")].dropna(subset=["published_spearman"])
    fig,ax=plt.subplots(figsize=(5,4.6),layout="constrained")
    ax.scatter(full.published_spearman,full.median_rho,s=10,alpha=.46,color="#164062",edgecolors="none")
    ax.axline((0,0),slope=1,linestyle="--",color="0.65",linewidth=1)
    ax.set(xlabel="Published RC18 metabolite Spearman (Fig. 2b)",
           ylabel="Local notebook reproduction Spearman",
           title=f"Matched RC18 metabolites (n={len(full)})")
    fig.savefig(output/"author_rc18_replication.png",dpi=160)
    plt.close(fig)


def run(artifacts, data, output):
    output.mkdir(parents=True,exist_ok=True)
    prov={"run_info":{},"locks":{},"measurements":{}}
    frames, interval_frames=[],[]
    for lane in ("inductive","transductive"):
        folder=artifacts/lane
        prov["run_info"][lane]=read_json(folder/"run.json")
        prov["locks"][lane]=read_json(folder/"locks.json")
        frame=pd.read_csv(folder/"per_metabolite.csv")
        if frame.native_mae.notna().any() or frame.native_rmse.notna().any():
            raise ValueError("Native errors were reported on uncalibrated relative measurements")
        frame.to_csv(output/f"{lane}_per_metabolite.csv",index=False)
        frames.append(frame)
        intervals=pd.read_csv(folder/"bootstrap.csv")
        interval_frames.append(intervals.assign(protocol=frame.protocol.iat[0]))
    table=study_summaries(pd.concat(frames,ignore_index=True),pd.concat(interval_frames,ignore_index=True),output)
    pd.read_csv(artifacts/"inductive/development.csv").to_csv(output/"inductive_development.csv",index=False)
    authors=[("readme_100_steps",artifacts/"author-RC18"),("notebook_4000_step_budget",artifacts/"author-RC18-4000")]
    workbook=data/"source/unitedmet_paper/43018_2025_943_MOESM3_ESM.xlsx"
    paper=paper_figure(workbook)
    methods, method_detail=paper_methods(workbook)
    methods.to_csv(output/"published_fig2c_method_summary.csv",index=False)
    method_detail.to_csv(output/"published_fig2c_per_metabolite.csv",index=False)
    author_detail=compare(authors,paper,methods,output)
    plot_results(table, author_detail, output)
    for label,folder in authors:
        prov["run_info"][label]=read_json(folder/"run.json")
        pd.read_csv(folder/"learning.csv").to_csv(output/f"author_{label}_learning.csv",index=False)
    prov["measurements"]={"unitedmet":read_json(data/"processed/inventory.json"),
                         "extensions":read_json(data/"converted_extensions/inventory.json")}
    processed=data/"processed"
    prov["registry_sha256"]=read_json(processed/"registry_manifest.json")
    # Public registries contain assay feature and reaction axes only.
    for name, source in (("gene_registry.csv.gz","gene_registry.csv"),
                         ("human_gem_axes.json.gz","network_axes.json")):
        (output/name).write_bytes(gzip.compress((processed/source).read_bytes(),mtime=0))
    (output/"metabolite_registry.json").write_bytes((processed/"metabolite_registry.json").read_bytes())
    prov["published_fig2_sha256"]=sha256(workbook)
    prov["source_manifest_sha256"]=sha256(Path("configs/metabolic_v3_sources.json"))
    prov["split_sha256"]=read_json(artifacts/"inductive/timing.json")["split_sha256"]
    files=("data_pipeline/human_gem.py","data_pipeline/metabolic_v3.py",
           "data_pipeline/metabolic_v3_extensions.py","metacompass/metabolite_benchmark.py",
           "metacompass/unitedmet_reference.py","scripts/metabolic_v3.py","scripts/summarize_metabolic_v3.py",
           "configs/metabolic_v3.json","requirements-v3.txt")
    prov["code_and_config_sha256"]={file:sha256(Path(file)) for file in files}
    for label in ("inductive","transductive"):
        if prov["run_info"][label]["data_inventory_sha256"]!=sha256(data/"processed/inventory.json"):
            raise ValueError(f"{label} used a different data inventory")
    json_file(output/"provenance.json",prov)
    print(table[["protocol","held_study","model","scored_metabolites","median_spearman"]].round(4).to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifacts",type=Path,default=Path("artifacts/metabolic-v3"))
    p.add_argument("--data",type=Path,default=Path("data/v3"))
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    run(a.artifacts,a.data,a.output)
