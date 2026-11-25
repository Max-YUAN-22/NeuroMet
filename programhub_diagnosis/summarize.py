"""Export diagnosis summaries and draw figures from saved aggregate data."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from course_benchmark.run import write_table

MODELS = ("Ridge","ProgramHub Direct","ProgramHub Multi-task","OmniPLE","Matched RNA MLP","PCA RNA MLP")
COLORS = ("#172a3a","#d55e00","#0072b2","#008b69","#7f559d","#b47700")
MARKERS = ("D","o","s","^","P","v")
STYLE = dict(zip(MODELS,zip(COLORS,MARKERS),strict=True))
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"axes.spines.top":False,
                     "axes.spines.right":False,"pdf.fonttype":42})


def read(root, name):
    return pd.read_csv(root/name,sep="\t")


def summaries(d, scores, file):
    groups=["scope","method","task"]
    for key in ["panel","study",*groups]:
        if key not in scores:
            raise ValueError(f"Missing score grouping {key}")
    spec={"spearman_mean":("spearman","mean"),"spearman_median":("spearman","median"),
          "pearson_mean":("pearson","mean"),"negated_spearman_mean":("negative_forecast_spearman","mean"),
          "prediction_sd_over_outcome_sd_median":("sd_ratio","median"),
          "constant_fraction":("constant","mean"),"near_constant_fraction":("near_constant","mean"),
          "targets":("target","size"),"observations":("observations","sum")}
    if "huber" in scores:
        spec["mean_huber"]=("huber","mean")
    by_panel=scores.groupby([*groups,"study","panel"],as_index=False).agg(**spec)
    by_study=scores.groupby([*groups,"study"],as_index=False).agg(**spec)
    metrics={k:"mean" for k in spec if k not in ("targets","observations")}
    metrics.update(targets="sum",observations="sum")
    macro=by_study.groupby(groups,as_index=False).agg(metrics)
    write_table(d/f"{file}_by_panel.tsv",by_panel.to_dict("records"))
    write_table(d/f"{file}_by_study.tsv",by_study.to_dict("records"))
    write_table(d/f"{file}_macro.tsv",macro.to_dict("records"))


def summarize(root):
    oof=read(root,"oof_targets.tsv.gz")
    summaries(root,oof,"oof")
    coordinates=["task","study","panel","target","method"]
    inside=(oof[oof.scope!="pooled_oof"].groupby(coordinates,as_index=False)
            .agg(within_fold_mean_spearman=("spearman","mean"),evaluable_folds=("spearman","size")))
    common=inside[inside.evaluable_folds>=2].merge(oof[oof.scope=="pooled_oof"][coordinates+["spearman"]],
                                                   on=coordinates,validate="one_to_one")
    common=common.rename(columns={"spearman":"pooled_spearman"})
    write_table(root/"within_fold_targets.tsv.gz",common.to_dict("records"))
    study=(common.groupby(["task","method","study"],as_index=False)
           .agg(within_fold=("within_fold_mean_spearman","mean"),pooled=("pooled_spearman","mean"),
                targets=("target","size")))
    macro=study.groupby(["task","method"],as_index=False).agg(within_fold=("within_fold","mean"),
                       pooled=("pooled","mean"),targets=("targets","sum"),studies=("study","size"))
    write_table(root/"within_fold_macro.tsv",macro.to_dict("records"))
    matched=read(root,"matched_targets.tsv.gz")
    summaries(root,matched,"matched")
    join=["panel","target","method"]
    eligible=(matched.groupby(join).scope.nunique()==2).rename("common_scope").reset_index()
    both=matched.merge(eligible[eligible.common_scope],on=join,validate="many_to_one")
    summaries(root,both,"matched_same_targets")


def save(fig, out, name):
    fig.savefig(out/f"{name}.pdf")
    fig.savefig(out/f"{name}.png",dpi=300)
    plt.close(fig)


def trajectories(root,out):
    old=read(root,"archived_learning_curves.tsv")
    new=read(root,"mlp_learning_curves.tsv")
    rows=pd.concat([old,new,read(root,"pca_learning_curves.tsv")],ignore_index=True)
    fig,ax=plt.subplots(2,3,figsize=(11,6.1))
    fig.subplots_adjust(left=.08,right=.985,top=.85,bottom=.18,wspace=.33,hspace=.54)
    fig.suptitle("Training Huber falls faster than validation Huber",x=.08,ha="left",fontsize=13,fontweight="bold")
    fields=("train_huber","monitor_huber_metabolite","monitor_huber_lipid","monitor_metabolite","monitor_lipid")
    titles=("Train Huber (batch windows)","Validation Huber · metabolite","Validation Huber · lipid",
            "Validation Spearman · metabolite","Validation Spearman · lipid")
    for axis,field,title in zip(ax.ravel()[:5],fields,titles,strict=True):
        for model,values in rows.groupby("model",sort=False):
            color,marker=STYLE[model]
            axis.plot(values.step,values[field],color=color,marker=marker,ms=3,lw=1.25,label=model)
        axis.grid(axis="y",alpha=.18)
        axis.set(title=title,xlabel="Supervised update")
    ax.ravel()[-1].axis("off")
    fig.legend(*ax[0,0].get_legend_handles_labels(),frameon=False,ncol=2,loc="lower center",bbox_to_anchor=(.54,.025))
    save(fig,out,"01_training_validation")


def variance(root,out):
    data=read(root,"oof_targets.tsv.gz")
    data=data[data.scope=="pooled_oof"]
    fig,ax=plt.subplots(1,2,figsize=(9.8,4))
    fig.subplots_adjust(left=.1,right=.98,bottom=.21,top=.75,wspace=.25)
    fig.suptitle("Pooled OOF neural predictions have a narrower spread",x=.1,ha="left",fontsize=13,fontweight="bold")
    for axis,task in zip(ax,("metabolite","lipid"),strict=True):
        subset=data[data.task==task]
        for model,rows in subset.groupby("method",sort=False):
            color,marker=STYLE[model]
            ratio=np.sort(rows.sd_ratio)
            y=np.arange(1,len(ratio)+1)/len(ratio)
            axis.plot(ratio,y,color=color,marker=marker,markevery=.15,ms=3,lw=1.25,label=model)
        axis.axvline(1,color="#657786",ls=":",lw=1)
        axis.axvline(.05,color="#657786",ls="--",lw=1)
        axis.set(title=f"{task.capitalize()} · {len(subset)//subset.method.nunique()} panel-targets",
                 xlabel="Prediction SD / observed SD",ylabel="Cumulative fraction")
        axis.grid(axis="y",alpha=.18)
    fig.legend(*ax[0].get_legend_handles_labels(),frameon=False,ncol=2,loc="lower center",bbox_to_anchor=(.54,.005))
    save(fig,out,"02_prediction_variance")


def crossfold_and_paths(root,out,prior):
    oof=read(root,"within_fold_macro.tsv")
    freeze=json.loads((prior/"v100-frozen-inference-diagnostics.json").read_text())["runs"]
    fig,ax=plt.subplots(1,2,figsize=(11,4.2),gridspec_kw={"width_ratios":[1,1.1]})
    fig.subplots_adjust(left=.09,right=.98,bottom=.20,top=.76,wspace=.45)
    fig.suptitle("Fold pooling lowers rank scores and frozen predictions rely on the RNA skip",
                x=.09,ha="left",fontsize=12,fontweight="bold")
    for i,task in enumerate(("metabolite","lipid")):
        series=oof[oof.task==task].set_index("method")
        for j,model in enumerate(MODELS[:4]):
            point=series.loc[model]
            color,marker=STYLE[model]
            yy=2-i+(j-1.5)*.12
            ax[0].hlines(yy,point.pooled,point.within_fold,color=color,lw=1.2)
            ax[0].scatter(point.pooled,yy,facecolors="white",edgecolors=color,marker=marker,s=26,zorder=4)
            ax[0].scatter(point.within_fold,yy,color=color,marker=marker,s=25,zorder=4,label=model if i==0 else None)
    ax[0].set(title="A  Same eligible targets by fold",xlabel="Spearman ρ · open pooled / filled within-fold",
              yticks=[2,1],yticklabels=["Metabolite","Lipid"],ylim=(.6,2.4))
    ax[0].axvline(0,color="#657786",ls=":",lw=1)
    paths=["program_read","local_value","global_skip"]
    for i,(key,label) in enumerate((("programhub","ProgramHub Multi-task"),("omniple","OmniPLE"))):
        baseline=freeze[key]["routes"]["full"]["selection"]["lipid"]
        for j,name in enumerate(paths):
            value=freeze[key]["routes"][name]["selection"]["lipid"]-baseline
            color,marker=STYLE[label]
            yy=j+(i-.5)*.16
            ax[1].hlines(yy,min(value,0),max(value,0),color=color,lw=1.4)
            ax[1].scatter(value,yy,color=color,marker=marker,s=23,zorder=4)
    ax[1].set(title="B  Frozen path removal · monitor",xlabel="Change in lipid Spearman ρ",
              yticks=range(3),yticklabels=["Program read","Local value","RNA skip"],ylim=(2.5,-.5))
    ax[1].axvline(0,color="#657786",ls=":",lw=1)
    fig.legend(*ax[0].get_legend_handles_labels(),frameon=False,ncol=4,loc="lower center",bbox_to_anchor=(.53,.018))
    save(fig,out,"03_fold_and_path_controls")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,required=True)
    p.add_argument("--figures",type=Path,required=True)
    p.add_argument("--prior",type=Path,default=Path("docs/metabolic-performance-results/results"))
    a=p.parse_args()
    a.figures.mkdir(parents=True,exist_ok=True)
    summarize(a.results)
    trajectories(a.results,a.figures)
    variance(a.results,a.figures)
    crossfold_and_paths(a.results,a.figures,a.prior)
