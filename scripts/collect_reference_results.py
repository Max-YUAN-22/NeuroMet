"""Collect aggregate, publication-ready reference benchmark artifacts."""
import argparse
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def write(df, path):
    if {"patient", "sample", "patient_id", "sample_id"} & set(df):
        raise ValueError("Patient data must remain local")
    df.to_csv(path, index=False)


def run(base, out):
    out.mkdir(parents=True, exist_ok=True)
    manifest = {}
    protein, details, probes, runs, learning, intervals, direct_programs = [], [], [], [], [], [], []
    for fold in ("pdac", "gbm"):
        path = base / fold
        current = json.loads((path / "run.json").read_text())
        contents = json.loads((path / "model_runs.json").read_text())
        manifest[fold] = {"run": current, "checkpoints": contents}
        for name, obj in contents.items():
            for phase, info in (("main", obj),) if "parameters" in obj else ((p,obj[p]) for p in ("align","decoder")):
                runs.append({"cancer":fold.upper(),"model":name,"stage":phase, **info})
        for table, sub in ((protein,"summary.csv"),(details,"details.csv"),(probes,"probe/metrics.csv"),
                           (intervals,"score_detail/paired_bootstrap.csv"),
                           (direct_programs,"score_detail/direct_program_metrics.csv")):
            table.append(pd.read_csv(path / sub).assign(cancer=fold.upper()))
        for f in sorted(path.glob("*.csv")):
            t = pd.read_csv(f)
            if "epoch" in t:
                learning.append(t.assign(cancer=fold.upper(),model=f.stem))
    for name, table in (("protein_metrics",protein),("protein_pathways",details),("representation_probes",probes),
                        ("training_curves",learning),("protein_paired_bootstrap",intervals),("protein_direct_programs",direct_programs)):
        write(pd.concat(table,ignore_index=True),out / f"{name}.csv")
    write(pd.DataFrame(runs),out/"parameter_and_selection.csv")
    a = pd.concat(protein, ignore_index=True)
    a["architecture"] = a.model.str.replace(r"_\d+$","",regex=True)
    write(a.groupby(["cancer","architecture","output"],as_index=False)[["gene_rho","path_rho","program_rho"]].mean(),
          out/"protein_macro.csv")
    readout = pd.concat(probes, ignore_index=True)
    readout["architecture"] = readout.model.str.replace(r"_\d+$","",regex=True)
    readout["endpoint"] = readout.pathway.str.startswith("R-HSA-").map({True:"Reactome",False:"program"})
    write(readout.groupby(["cancer","architecture","endpoint"],as_index=False).spearman.mean(),out/"probe_macro.csv")
    clinical = base / "clinical"
    manifest["clinical"] = json.loads((clinical / "run.json").read_text())
    for section in ("metrics","contrasts","diagnostics"):
        write(pd.read_csv(clinical/f"{section}.csv"),out/f"clinical_{section}.csv")
    metrics = pd.read_csv(clinical/"metrics.csv")
    metrics["architecture"] = metrics.model.str.replace(r"_\d+$","",regex=True)
    macro = metrics.groupby(["architecture","head"],as_index=False)[["auroc","auprc_average_precision"]].mean()
    write(macro,out/"clinical_macro.csv")
    parity = base / "official_port_mps/device_parity.json"
    if parity.is_file():
        shutil.copyfile(parity, out / "t2pdecoder_mps_parity.json")
    (out / "provenance.json").write_text(json.dumps(manifest,indent=2)+"\n")
    for app, file in (("t2pdecoder","official_gbm/author_metrics.json"),("pathformer","pathformer_native.json"),
                      ("pathtigr","pathtigr_native.json")):
        shutil.copyfile(base / file,out / f"{app}_author_replay.json")
    t = pd.concat(learning, ignore_index=True)
    fig,grid = plt.subplots(2,2,figsize=(10,7),layout="constrained",sharex=True)
    for i, cancer in enumerate(("PDAC","GBM")):
        for j, objective in enumerate(("rna","paired")):
            ax = grid[i][j]
            for architecture,color in zip(("fixed","sparse","dynamic"),("#606060","#2166AC","#A62D33"),strict=True):
                m = t[(t.cancer==cancer) & t.model.str.startswith(f"{architecture}_{objective}_")]
                for s, block in m.groupby("model"):
                    primary=s.endswith("_3019")
                    ax.plot(block.epoch,block.validation,label=architecture if primary else None,color=color,
                            linestyle="-" if primary else "--",lw=1.5)
            ax.set_title(f"{cancer} · {objective.upper()}")
            ax.set_ylabel("Macro development loss")
            ax.spines[["top","right"]].set_visible(False)
    grid[0][0].legend(frameon=False)
    for ax in grid[-1]:
        ax.set_xlabel("Epoch (solid 3019, dashed 7133)")
    fig.savefig(out/"training_curves.png",dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    run(args.run,args.output)
