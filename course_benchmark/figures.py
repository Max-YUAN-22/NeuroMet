"""Render the course figures from source code and exported aggregate tables."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from course_benchmark.metaridge_summary import BULKFORMER, RNA, comparisons

INK = "#172a3a"
BLUE = "#0072b2"
ORANGE = "#d55e00"
GREEN = "#008b69"
PURPLE = "#7f559d"
GREY = "#607583"
NATIVE = ("Ridge", "MetaRidge", "UnitedMet", "Reference-only RNA MLP")
STYLES = dict(zip(NATIVE, [(INK,"o"),(BLUE,"D"),(GREEN,"s"),(ORANGE,"^")], strict=True))
CORE_STYLES = {"Ridge":(INK,"D"), "MetaRidge":(PURPLE,"s"), "ProgramHub Direct":(ORANGE,"^")}
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8.5,"axes.labelcolor":INK,
                     "text.color":INK,"axes.edgecolor":GREY,"axes.titleweight":"bold",
                     "axes.spines.top":False,"axes.spines.right":False,
                     "xtick.color":INK,"ytick.color":INK,"pdf.fonttype":42})


def save(fig, out, name):
    fig.savefig(out/f"{name}.pdf", facecolor="white")
    fig.savefig(out/f"{name}.png", dpi=300, facecolor="white")
    plt.close(fig)


def architecture(out):
    fig, ax = plt.subplots(figsize=(10.5,5.4))
    fig.subplots_adjust(left=.035, right=.975, bottom=.05, top=.88)
    fig.suptitle("ProgramHub transcriptome-to-metabolome model", fontsize=15, fontweight="bold", x=.035, ha="left")
    ax.set(xlim=(0,12),ylim=(0,6))
    ax.axis("off")

    def box(x,y,w,h,header,detail,color=BLUE,face="#f2f7fa"):
        shape = FancyBboxPatch((x,y),w,h,boxstyle="round,pad=.035,rounding_size=.09",
                               edgecolor=color,facecolor=face,linewidth=1.2,zorder=3)
        ax.add_patch(shape)
        ax.text(x+.14,y+h-.19,header,fontweight="bold",va="top",fontsize=8.9,zorder=4)
        ax.text(x+.14,y+h-.49,detail,va="top",fontsize=7.6,linespacing=1.35,zorder=4)

    def arrow(x,y,xx,yy,connection="arc3",color=GREY,dash="-"):
        ax.add_patch(FancyArrowPatch((x,y),(xx,yy),arrowstyle="-|>",mutation_scale=12,
                     color=color,linewidth=1.2,connectionstyle=connection,linestyle=dash,zorder=2))

    box(.08,4.49,2.28,1.08,"RNA profile + mask","Fit z-score, rank, value,\nFourier terms and mask")
    box(2.72,4.49,2.37,1.08,"Gene tokens · 32-wide","Gene ID and descriptors\nwith expression channels")
    box(5.45,4.49,2.38,1.08,"Sparse program pooling","Pathway memberships\nand observed genes")
    box(8.22,4.49,3.57,1.08,"Shared program trunk","Programs + 4 registers · width 96\n3 Transformer blocks · 4 heads")
    box(.08,2.54,2.28,1.15,"Target descriptor","Entity and family encoder\n+ panel / target offsets",GREEN,"#eff8f3")
    box(2.72,2.54,2.37,1.15,"Continuous RNA skip","Raw standardized RNA\nprojected to rank 16")
    box(5.45,2.54,2.38,1.15,"Target-local retrieval","Attention over neighbor\ngenes + cis value / mask",GREEN,"#eff8f3")
    box(8.22,2.54,3.57,1.15,"Family-specific interaction","Target reads program states; combines\nlocal, cis and skip context · rank 16",GREEN,"#eff8f3")
    box(2.72,.48,2.37,1.1,"Fold-fitted Ridge","RNA-only anchor\nfor corrected readout",PURPLE,"#f8f2fa")
    box(5.45,.48,2.38,1.1,"Direct forecast","Metabolite or lipid\nassay target",ORANGE,"#fcf5ee")
    box(8.22,.48,3.57,1.1,"Anchored forecast","Ridge + shrunk OOF-trained\nProgramHub residual",ORANGE,"#fcf5ee")
    for a,b in [(2.36,2.72),(5.09,5.45),(7.83,8.22)]:
        arrow(a,5.03,b,5.03)
    arrow(1.65,4.48,3.22,3.69)
    arrow(4.55,4.49,6.15,3.69)
    arrow(10.38,4.49,10.38,3.69)
    arrow(7.83,3.09,8.22,3.09)
    arrow(2.36,3.43,5.45,3.48,"arc3,rad=-.27",GREEN)
    arrow(2.36,3.15,8.22,3.39,"arc3,rad=.23",GREEN,":")
    arrow(5.09,2.71,8.22,2.72,"arc3,rad=.1")
    arrow(9.13,2.54,6.85,1.58)
    arrow(10.37,2.54,10.37,1.58)
    arrow(5.09,.68,8.22,.63,"arc3,rad=.28",PURPLE)
    ax.text(.08,.05,"Training uses masked RNA, followed by metabolic supervision with optional auxiliary assay labels.",fontsize=8)
    save(fig,out,"01_programhub_architecture")


def learning(results,out):
    data=pd.read_csv(results/"learning_curves.tsv",sep="\t")
    fig, axes=plt.subplots(1,3,figsize=(10.5,3.65))
    fig.subplots_adjust(left=.08,right=.982,bottom=.30,top=.76,wspace=.36)
    fig.suptitle("Optimization and validation follow different trajectories",fontsize=14,fontweight="bold",x=.079,ha="left")
    styles=[(ORANGE,"o","-"),(BLUE,"s","--"),(GREEN,"^","-.")]
    for (model,series),(color,marker,ls) in zip(data.groupby("model",sort=False),styles,strict=True):
        for ax,field in zip(axes,["train_huber","metabolite","lipid"],strict=True):
            ax.plot(series.step,series[field],label=model,color=color,marker=marker,ls=ls,ms=3.5,lw=1.4)
    for ax,title,ylabel in zip(axes,["Training","Metabolite validation","Lipid validation"],
                               ["Training Huber loss","Monitor Spearman ρ","Monitor Spearman ρ"],strict=True):
        ax.set(title=title,xlabel="Optimizer update",ylabel=ylabel)
        ax.xaxis.set_major_locator(MaxNLocator(4,integer=True))
        ax.grid(axis="y",alpha=.22)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(.52,.066),
               frameon=False,ncol=3)
    fig.text(.08,.018,"Historical fit-monitor runs. Post-training updates and loss mixtures differ by regime.",fontsize=7.5)
    save(fig,out,"02_learning_curves")


def internal(results,out):
    scores=pd.read_csv(results/"macro.tsv",sep="\t")
    rows=scores[(scores.lane=="v12_oof")&(scores.endpoint=="all")]
    models=(*CORE_STYLES,"ProgramHub Multi-task","ProgramHub + Ridge residual","ProgramHub + selected residual",
            "ProgramHub Direct seed ensemble","OmniPLE","Elastic Net","Random Forest","GPR v1 Pathway","GPR v2 Hierarchical")
    display={"Ridge":"Raw RNA Ridge", "MetaRidge":BULKFORMER,
             "ProgramHub + Ridge residual":"ProgramHub + fixed residual"}
    fig, axes=plt.subplots(1,2,figsize=(11.5,5.65),sharey=True)
    fig.subplots_adjust(left=.255,right=.979,bottom=.19,top=.80,wspace=.17)
    fig.suptitle("Three core methods on the held-donor v1.2 benchmark",fontsize=14,fontweight="bold",x=.05,ha="left")
    for ax, task in zip(axes,("metabolite","lipid"),strict=True):
        series=rows[rows.task==task].set_index("method").loc[list(models)]
        ax.axhspan(-.5,2.5,color="#f0edf6",zorder=0)
        ax.axvline(0,color=GREY,lw=.8,ls="--")
        ax.axvline(series.loc["Ridge","mean_rho"],color=INK,lw=1,ls=":")
        ax.set(title=f"{task.capitalize()} · {series.targets.iloc[0]} panel-targets",xlabel="Study-macro mean Spearman ρ")
        for i,(model,row) in enumerate(series.iterrows()):
            color,marker=CORE_STYLES.get(model,(GREY,"o"))
            # Interval is a paired contrast translated onto the Ridge score axis.
            if model!="Ridge":
                ax.hlines(i,series.loc["Ridge","mean_rho"]+row.ci95_low,
                          series.loc["Ridge","mean_rho"]+row.ci95_high,color=color,lw=1.45)
            ax.scatter(row.mean_rho,i,s=30 if model in CORE_STYLES else 20,color=color,marker=marker,zorder=3)
        ax.grid(axis="y",alpha=.16)
        ax.set_yticks(np.arange(len(models)),[display.get(m,m) for m in models])
        for tick, model in zip(ax.get_yticklabels(), models):
            tick.set_fontweight("bold" if model in CORE_STYLES else "normal")
        ax.set_ylim(len(models)-.5,-.5)
    fig.text(.05,.083,"Shaded rows are the core comparison. The dotted line marks the Ridge estimate.",fontsize=8)
    fig.text(.05,.040,"Intervals show paired 95% donor-bootstrap Δρ translated onto the Ridge score axis.",fontsize=8)
    save(fig,out,"03_matched_models")


def renal(results,out):
    scores=pd.read_csv(results/"studies.tsv",sep="\t")
    targets=pd.read_csv(results/"targets.tsv.gz",sep="\t")
    mask=(scores.lane=="renal_strict_donor")&(scores.endpoint=="all")
    rows=scores[mask]
    targets=targets[targets.lane=="renal_strict_donor"]
    fig, axes=plt.subplots(1,3,figsize=(12,4.9),gridspec_kw={"width_ratios":[1,1.18,1.18]})
    fig.subplots_adjust(left=.123,right=.981,bottom=.22,top=.78,wspace=.53)
    fig.suptitle("Renal cross-cohort prediction varies by study and metabolite",fontsize=14,fontweight="bold",x=.07,ha="left")
    studies=["CPTAC","CPTAC_val","RC18","RC20"]
    for i,m in enumerate(NATIVE):
        color,marker=STYLES[m]
        ax=axes[0]
        z=rows[rows.method==m].set_index("study").loc[studies]
        ax.scatter(z.mean_rho,np.arange(len(studies))+(i-1.5)*.14,color=color,marker=marker,s=28)
        ax=axes[1]
        dist=np.sort(targets.loc[(targets.endpoint=="all")&(targets.method==m),"rho"])
        ax.step(dist,np.arange(1,len(dist)+1)/len(dist),where="post",color=color,
                ls=("-", "--", "-.", ":")[i],lw=1.45)
        ax=axes[2]
        examples=targets[(targets.endpoint=="verified")&(targets.method==m)&
                         targets.target.str.lower().isin(["glycine","kynurenine","lactate"])]
        labels=[(s,t) for t in ("glycine","kynurenine","lactate") for s in ("RC18","RC20")]
        for row in examples.itertuples(index=False):
            ix=labels.index((row.study,row.target.lower()))
            ax.scatter(row.rho,ix+(i-1.5)*.15,color=color,marker=marker,s=21)
    axes[0].set_yticks(range(4),["CPTAC · 50","CPTAC-val · 56","RC18 · 17","RC20 · 12"])
    axes[0].invert_yaxis()
    axes[0].set(title="A  Study means",xlabel="Mean Spearman ρ")
    axes[1].set(title="B  Target distribution",xlabel="Per-target Spearman ρ",ylabel="Cumulative fraction")
    axes[2].set_yticks(range(6),[f"{t.capitalize()} · {s}" for s,t in labels])
    axes[2].invert_yaxis()
    axes[2].set(title="C  Verified examples",xlabel="Per-target Spearman ρ")
    for ax in axes:
        ax.axvline(0,color=GREY,lw=.8,ls=":")
        ax.grid(axis="y",alpha=.2)
        ax.xaxis.set_major_locator(MaxNLocator(5))
    legend=[Line2D([],[],label=RNA if m=="MetaRidge" else m,color=c,marker=marker,lw=1.2) for m,(c,marker) in STYLES.items()]
    fig.legend(handles=legend,loc="lower center",bbox_to_anchor=(.54,.025),frameon=False,ncol=4)
    save(fig,out,"04_renal_study_and_targets")



def metaridge(results,out):
    rows=comparisons(results/"macro.tsv")
    positions=np.arange(len(rows),dtype=float)
    positions[2:]+=.45
    positions[5:]+=.45
    fig, (forest, table)=plt.subplots(1,2,figsize=(13.1,5.9),sharey=True,
                                    gridspec_kw={"width_ratios":[1.27,1]})
    fig.subplots_adjust(left=.275,right=.974,bottom=.230,top=.82,wspace=.10)
    fig.suptitle("MetaRidge versus Raw RNA Ridge across evaluation protocols",
                 fontsize=15,fontweight="bold",x=.048,ha="left")
    forest.axvline(0,color=INK,lw=1,ls=":")
    forest.set(xlabel="Paired difference in mean Spearman ρ",xlim=(-.043,.053))
    forest.xaxis.set_major_locator(MaxNLocator(5))
    forest.grid(axis="x",alpha=.18)
    forest.set_yticks(positions,rows.label)
    forest.tick_params(axis="y",length=0,pad=9)
    forest.set_ylim(positions[-1]+.65,-.62)
    table.set_xlim(0,1)
    table.axis("off")
    columns=(.12,.37,.75)
    for col,name in zip(columns,("Ridge ρ","MetaRidge ρ","Paired 95% CI for Δρ"),strict=True):
        table.text(col,-.85,name,ha="center",va="bottom",fontweight="bold")
    styles={BULKFORMER:(PURPLE,"s"),RNA:(BLUE,"o")}
    for y,row in zip(positions,rows.itertuples(index=False),strict=True):
        color,marker=styles[row.model]
        interval=pd.notna(row.ci95_low)
        if interval:
            forest.hlines(y,row.ci95_low,row.ci95_high,color=color,lw=1.5)
        forest.scatter(row.paired_delta,y,marker=marker,s=40,edgecolors=color,
                       facecolors=color if interval else "white",linewidth=1.4,zorder=3)
        values=(f"{row.ridge_mean_rho:.5f}",f"{row.metaridge_mean_rho:.5f}",
                f"[{row.ci95_low:+.5f}, {row.ci95_high:+.5f}]" if interval else "Unavailable")
        for col,value in zip(columns,values,strict=True):
            table.text(col,y,value.replace("-","−"),ha="center",va="center")
    for edge in ((positions[1]+positions[2])/2,(positions[4]+positions[5])/2):
        for panel in (forest,table):
            panel.axhline(edge,color="#d5dce0",lw=.8,zorder=0)
    handles=[Line2D([],[],marker=marker,color=color,lw=0,label=label)
             for label,(color,marker) in styles.items()]
    fig.legend(handles=handles,loc="lower left",bbox_to_anchor=(.045,.094),frameon=False,ncol=2)
    fig.text(.048,.052,"Open markers indicate all-specimen point estimates. Intervals for resolved subsets use donor-clustered resampling.",fontsize=8)
    fig.text(.048,.023,"Each row compares paired predictions on its own shared support. Renal and GAZE lanes are historical regrades.",fontsize=8)
    save(fig,out,"05_metaridge_cross_protocol")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=Path("course_benchmark/results"))
    parser.add_argument("--out",type=Path,default=Path("course_benchmark/figures"))
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    architecture(args.out)
    learning(args.results,args.out)
    internal(args.results,args.out)
    renal(args.results,args.out)
    metaridge(args.results,args.out)
