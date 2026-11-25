"""Verify local v3 checkpoints and export researcher-facing aggregate and per-analyte evidence."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from data_pipeline.download import file_digest
from data_pipeline.metabolic_v3 import json_file


def read(path):
    return json.loads(path.read_text())


def table(folder,name,output,destination=None):
    data=pd.read_csv(folder/name)
    data.to_csv(output/(destination or name),index=False)
    return data


def draw(curves,study,dest):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    palette={"real":"#146248","randomized":"#b76425","generic":"#425883"}
    fig,axes=plt.subplots(1,2,figsize=(10,4.2),layout="constrained")
    for mode in palette:
        work=curves[curves["experiment"].str.startswith(f"{mode}-128")]
        for _,rows in work.groupby("experiment"):
            axes[0].plot(rows.epoch,rows.rna_development_huber,color=palette[mode],alpha=.4,linewidth=1)
        median=work.groupby("epoch").rna_development_huber.median()
        axes[0].plot(median.index,median,color=palette[mode],linewidth=2,label=mode)
    axes[0].legend(frameon=False)
    axes[0].set(xlabel="RNA pretraining epoch",ylabel="Held-development RNA Huber",title="128-wide RNA pretraining")
    shown=study[study.method.isin(["ridge","pathway","selected_real","matched_real","matched_randomized",
                                   "matched_generic","direct_real","study_centered_ridge"])]
    methods=["ridge","pathway","study_centered_ridge","matched_real","matched_randomized","matched_generic",
             "selected_real","direct_real"]
    display={"ridge":"Ridge","pathway":"Pathway","study_centered_ridge":"Study-centered Ridge",
             "matched_real":"Real graph","matched_randomized":"Randomized graph","matched_generic":"Generic RNA",
             "selected_real":"Selected real pipeline","direct_real":"Direct real head"}
    cohorts=["CPTAC","CPTAC_val","RC18","RC20"]
    for study_id in cohorts:
        group=shown[shown.held.eq(study_id)].set_index("method").reindex(methods)
        axes[1].plot(group.spearman,np.arange(len(methods)),"o",label=study_id,alpha=.85)
    axes[1].set(xlabel="Median metabolite Spearman",title="Matched tumor-only LOSO")
    axes[1].set_yticks(np.arange(len(methods)),[display[m] for m in methods])
    axes[1].invert_yaxis()
    axes[1].legend(frameon=False,fontsize=7)
    fig.savefig(dest/"training_and_transfer.png",dpi=170)
    plt.close(fig)


def representation_audit(root):
    import torch
    from metacompass.metabolite_benchmark import Data
    from metacompass.v3_adaptation import Bank
    from metacompass.v3_refinement import assay_neighborhoods

    torch.set_num_threads(2)
    dataset=Data(Path("data/v3/processed"))
    model=Bank(dataset,root,"cpu",128)
    rows=[]
    for mode in ("real","randomized","generic"):
        vector,local=model.frozen(mode,3019)
        mapped=sorted({a for a,_ in model.graphs[mode]["assay_links"]})
        neighbors=assay_neighborhoods(model,mode)
        for study in ("CPTAC_val","RC18","RC20"):
            ids=dataset.indices([study])
            a=local[ids][:,mapped].numpy()
            z=vector[ids].numpy()
            rows.append({"scope":"CPTAC outer fold development only","mode":mode,"study":study,"samples":len(ids),
                         "mapped_median_local_channel_sd":float(np.median(np.std(a,axis=0))),
                         "global_channel_median_sd":float(np.median(np.std(z,axis=0))),
                         "assays_with_two_or_more_local_genes":len(neighbors)})
    return rows


def run(root,output):
    output.mkdir(parents=True,exist_ok=True)
    curves,models=[],[]
    for folder in sorted((root/"pretrained").iterdir()):
        if not (folder/"run.json").exists():
            continue
        state=read(folder/"run.json")
        if file_digest(folder/"best.pt")!=state["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint hash mismatch for {folder.name}")
        rows=pd.read_csv(folder/"learning.csv")
        if len(rows)!=state["epochs"]:
            raise ValueError("Curve and recorded epoch count differ")
        curves.append(rows.assign(experiment=folder.name))
        models.append({"experiment":folder.name,**{k:v for k,v in state.items() if k!="model"},**state["model"]})
    pretrain=pd.concat(curves,ignore_index=True)
    pretrain.to_csv(output/"pretraining_curves.csv",index=False)
    pd.DataFrame(models).to_csv(output/"pretraining_models.csv",index=False)
    dev=root/"development"
    table(dev,"development.csv",output,"nested_development.csv")
    table(dev,"learning.csv",output,"adaptation_development_curves.csv")
    for name in ("refinement","local-prior","decoder-search"):
        table(root/name,"development.csv",output,name+"_development.csv")
    table(root/"decoder-search","learning.csv",output,"normalized_decoder_curves.csv")
    representation=representation_audit(root)
    json_file(output/"development_representation.json",representation)
    valid=root/"evaluation"
    run=read(valid/"run.json")
    if file_digest(valid/"evaluation_lock.json")!=run["evaluation_lock_sha256"]:
        raise ValueError("Evaluation selection was altered")
    for file,digest in read(valid/"forecast_hashes.json").items():
        if file_digest(valid/file)!=digest:
            raise ValueError(f"Evaluated checkpoint or forecast mismatch {file}")
    study=table(valid,"study_summary.csv",output)
    for name in ("refit_learning.csv","macro.csv","seeds.csv","paired.csv","per_metabolite.csv"):
        table(valid,name,output)
    draw(pretrain,study,output)
    provenance={"rnaseq":read(root/"corpus/source.json"),"graphs":read(root/"graphs/graphs.json"),
                "devices":read(root/"diagnostics/device_diagnostics.json"),"outer_result":run,
                "extension_split":read(root/"extensions/reserve.json"),
                "development":read(dev/"selection.json"),"development_execution":read(dev/"run.json"),
                "refinement":read(root/"refinement/selection.json"),"local_prior":read(root/"local-prior/selection.json"),
                "normalized_decoder":read(root/"decoder-search/selection.json"),
                "evaluation_lock":read(valid/"evaluation_lock.json"),
                "heads":{k:v for k,v in read(valid/"forecast_hashes.json").items() if k.endswith(".pt")}}
    files=["data_pipeline/v3_foundation_data.py","data_pipeline/v3_network.py","models/foundation_v3.py",
           "metacompass/v3_pretraining.py","metacompass/v3_adaptation.py","metacompass/v3_refinement.py",
           "metacompass/v3_evaluation.py","configs/metabolic_v3_training.json","configs/metabolic_v3_refinement.json",
           "configs/metabolic_v3_local_prior.json","configs/metabolic_v3_decoder_search.json",
           "metacompass/v3_decoder_search.py"]
    provenance["source_and_config_sha256"]={key:file_digest(Path(key)) for key in files}
    json_file(output/"provenance.json",provenance)
    print(pd.read_csv(output/"macro.csv").round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("artifacts/metabolic-v3-training"))
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    run(a.root,a.output)
