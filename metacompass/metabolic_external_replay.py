"""Execute author code using author training RNA or non-protected v1.2 labels."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
from threadpoolctl import threadpool_limits

from data_pipeline.download import file_digest
from metacompass.metabolic_published_protocol import protocol
from metacompass.metabolic_formal_residual import grouped_splits
from metacompass.v71_data import json_write


def gaze_smoke(root, *, blinded_out=None):
    import anndata as ad
    import h5py
    import mudata as md
    import pandas as pd
    import torch

    torch.set_num_threads(2)
    sys.path.insert(0,str(root/"experiments/multihop_main/code"))
    from src.config import ExperimentConfig
    from src.data.dataset_smiles import FiLMDatasetWithSMILES
    from src.models.factory import create_model
    art=root/"external/artifacts"
    release=json.loads((root/"release_manifest.json").read_text())["files"]
    sha={}; witnesses={}
    split=art/"phase2_manifest.csv"
    if blinded_out is not None:
        expected=release.get(str(split.relative_to(root)))
        if not expected or file_digest(split)!=expected:
            raise ValueError("Author sample manifest changed")
        with split.open(newline="") as handle:
            holdout={int(r["camp_row_index"]):r["holdout_cohort"] for r in csv.DictReader(handle)
                     if r["holdout_cohort"] in ("RC18","RC20")}
        if len(holdout)!=220:
            raise ValueError("Expected 144 RC18 and 76 RC20 external specimens")
        blinded_out.mkdir(parents=True,exist_ok=False)
    for mode in ("cohort","cohort_plus_targets"):
        run=root/"external/runs"/mode/"phase2"
        indices=json.loads((run/"sample_indices.json").read_text())
        if blinded_out is None:
            first=np.array(sorted(indices["train"][:3]))
            if len(first)!=3 or set(first)&set(indices["holdout"]):
                raise ValueError("Replay selection includes a protected author split")
        else:
            first=np.array(sorted(holdout))
            if set(first)!=set(indices["holdout"]) or set(first)&set(indices["train"]):
                raise ValueError("Author checkpoint holdout does not match the frozen RNA query")
        with h5py.File(art/"camp_reanalysis.h5mu","r") as h5:
            x=np.asarray(h5["mod/rna/X"][np.sort(first)])
            rn=ad.io.read_elem(h5["mod/rna/var"])
            mn=ad.io.read_elem(h5["mod/metabolomics/var"])
        n=len(x)
        obs=pd.DataFrame(index=pd.Index([str(j) for j in range(n)],dtype=object))
        data=md.MuData({"rna":ad.AnnData(x,obs=obs,var=rn),
                        "metabolomics":ad.AnnData(np.full((n,len(mn)),np.nan,np.float32),obs=obs,var=mn)})
        for target in ("best_model.pt","experiment_config.json"):
            key=str((run/target).relative_to(root))
            sha[key]=file_digest(run/target)
            if sha[key]!=release[key]:
                raise ValueError(f"Versioned GAZE artifact changed: {key}")
        with tempfile.TemporaryDirectory() as tmp:
            f=Path(tmp)/"input.h5mu"
            data.write_h5mu(f)
            ds=FiLMDatasetWithSMILES(str(f),str(art/"graph.pt"),str(art/"gene_mapping.json"),device=torch.device("cpu"))
            cfg=ExperimentConfig.from_dict(json.loads((run/"experiment_config.json").read_text()))
            net=create_model(cfg.model,embedding_dim=ds.embedding_dim,gene_dim=ds.gene_dim,smiles_dim=ds.smiles_dim)
            net.load_state_dict(torch.load(run/"best_model.pt",map_location="cpu",weights_only=True),strict=True)
            net.eval()
            with torch.inference_mode():
                prediction=[]
                for j in range(n):
                    item=ds[j]
                    if item.mask.any():
                        raise ValueError("A label was passed to the replay")
                    z=net(item,compute_physics=False)[0].reshape(-1)[ds.metabolite_indices].numpy()
                    if not np.isfinite(z).all():
                        raise ValueError("GAZE replay returned a nonfinite value")
                    prediction.append(z)
        witnesses[mode]={"rna_rows":n,"output_nodes":len(prediction[0]),
                         "scope":"author training RNA only" if blinded_out is None else "external RNA only",
                         "max_absolute_prediction":float(np.abs(prediction).max())}
        if blinded_out is not None:
            dest=blinded_out/f"{mode}.npz"
            groups=np.array([holdout[i] for i in first])
            np.savez_compressed(dest,author_row=first,study=groups,
                graph_node=ds.metabolite_indices,forecast=np.stack(prediction))
            witnesses[mode].update(sha256=file_digest(dest),
                rna_array_sha256=hashlib.sha256(x.tobytes()).hexdigest(),
                rows_by_study={str(k):int((groups==k).sum()) for k in np.unique(groups)},
                author_split_sha256=file_digest(run/"sample_indices.json"))
    scope="author_training_only" if blinded_out is None else "external_rna_only"
    return {"protected_label_reads":0,scope:witnesses,"author_checkpoint_files":sha,"scored_outcomes":0}


def unitedmet_call(raw_rna, labels, dimensions, steps, draws, seed=42):
    """Use publisher's normalizer, likelihood and posterior with a fully blank query block."""
    from Performance_Benchmarking.scripts import pyro_model as official
    from Performance_Benchmarking.scripts.data_processing import tic_normalization_across

    batches = np.repeat(np.arange(len(labels)),[len(v) for v in labels])
    # Only labeled references enter TIC. Query labels never enter the likelihood path.
    train = np.vstack([v for v in labels[:-1]])
    met = tic_normalization_across(train,batches[batches!=len(labels)-1])
    padding=np.full(labels[-1].shape,np.nan)
    axis=np.column_stack((np.vstack((met,padding)),np.vstack(raw_rna)))
    edges=np.cumsum([0]+[len(z) for z in labels])
    total,width,k,obs,orders,*_=official.generate_pyro_data(axis,dimensions,len(labels),batches)
    n_target=met.shape[1]
    if np.any(obs[-1,:n_target]):
        raise ValueError("UnitedMet query target likelihood is nonzero")
    w,s,h,g,history=official.run_pyro_svi(total,width,k,len(labels),edges[:-1],edges[1:],
                                         obs,orders,n_steps=steps,lr=.001)
    with tempfile.TemporaryDirectory() as tmp:
        _,ranks,_=official.pyro_posterior(w,s,h,g,len(labels),edges[:-1],edges[1:],False,
                                          list(range(n_target)),tmp,seed,num_samples=draws)
    prediction=-ranks[-len(padding):]
    if not np.isfinite(history).all() or not np.isfinite(prediction).all():
        raise ValueError("Nonfinite official UnitedMet replay")
    return prediction,{"source_sha256":file_digest(Path(official.__file__)),"query_label_likelihood":0,
                       "svi_steps":len(history),"initial_loss":float(history[0]),"final_loss":float(history[-1])}


def unitedmet_smoke(release,scope):
    import torch
    torch.set_num_threads(2)
    _,panels,_=protocol(release,scope)
    p=next(panel for panel in panels if panel.name=="PDC000739_RP_Positive")
    folds=[v for _,v in grouped_splits(p.fit_donors,"native-unitedmet-rehearsal",count=4)]
    expr=np.flatnonzero(np.isfinite(p.x_fit).all(0))[:64]
    outs=[]
    for rotating in range(4):
        query=folds[rotating]
        refs=[f for i,f in enumerate(folds) if i!=rotating]
        use=np.isfinite(p.y_fit[~query]).all(0)
        selection=np.flatnonzero(use)[:16]
        groups=[*refs,query]
        if any(set(p.fit_donors[a]) & set(p.fit_donors[b]) for i,a in enumerate(groups) for b in groups[:i]):
            raise ValueError("A rehearsal donor crossed groups")
        rna=[np.exp2(p.x_fit[np.ix_(g,expr)])-1 for g in groups]
        # Author TIC expects positive intensity. This is an internal SKCM
        # compatibility rehearsal, not a renal protocol score.
        observed=[np.exp2(p.y_fit[np.ix_(v,selection)]) for v in refs]
        pred,info=unitedmet_call(rna,[*observed,np.full((query.sum(),len(selection)),np.nan)],
                                dimensions=8,steps=150,draws=64)
        outs.append({"reference_profiles":[int(z.sum()) for z in refs],
                     "query_profiles":int(query.sum()),"prediction_shape":list(pred.shape),**info})
    return {"protected_label_reads":0,"source":"non-protected SKCM fit donors; four artificial donor-stratified groups",
            "scope":"operational rehearsal of author preprocessing, likelihood and posterior; not ccRCC reproduction",
            "rotations":outs}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("method",choices=("gaze","gaze-blinded","unitedmet"))
    p.add_argument("--sealed-forecasts",type=Path)
    for arg in ("gaze","release","scope","out"):
        p.add_argument(f"--{arg}",type=Path,required=arg=="out")
    a=p.parse_args()
    if (a.method=="gaze-blinded")!=(a.sealed_forecasts is not None):
        p.error("Supply --sealed-forecasts only for gaze-blinded")
    os.umask(0o077)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(2):
        report=unitedmet_smoke(a.release,a.scope) if a.method=="unitedmet" else gaze_smoke(
            a.gaze,blinded_out=a.sealed_forecasts)
    json_write(a.out,report)


if __name__=="__main__":
    main()
