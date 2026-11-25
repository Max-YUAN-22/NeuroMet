"""Evaluate exact stored protein predictors and export gene-level metrics."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
import torch

from metacompass.cancer_generalization import vector_spearman
from metacompass.reference_benchmark import prepare, require_same_panel, predict
from metacompass.structured_training import module_values
from metacompass.t2p_adapter import load_author, normalize_latents
from models.compass_adapter import resolve_device
from models.reference_metabolic import ReferenceStudent
from models.structured_interaction import StructuredStudent, normalized_membership


@torch.no_grad()
def evaluate(root, location, foundation, cancer, author_path, device):
    device = resolve_device(device)
    store = torch.load(location/"preprocessing.pt",map_location="cpu",weights_only=True)
    cfg = store["cfg"]
    output = location / "score_detail"
    output.mkdir(exist_ok=False)
    data, pathways, masks, network, meta = prepare(root,output,cfg,cancer,foundation,device)
    require_same_panel(store["meta"], meta)
    genes = masks[-1].shape[1]
    from data_pipeline.research import registry_at
    from metacompass.reference_benchmark import build_panels
    symbols = build_panels(root,registry_at(root)[0])[0]
    width = cfg["width"]
    study_codes = {name:j for j,name in enumerate(data["train"])}
    path_width = next(iter(data["train"].values()))["rna"].shape[-1]
    rows, programs = [], []
    test_scores = {n:{} for n in data["test"]}
    for seed in cfg["seeds"]:
        author = load_author(author_path)
        enc = author.EmbeddingModel(genes,[951,184,162],12).to(device)
        state = torch.load(location/f"official_t2p_align_{seed}.pt",map_location="cpu",weights_only=True)
        enc.load_state_dict({k.removeprefix("rna."):v for k,v in state.items() if k.startswith("rna.")})
        vae = author.VAE(genes,12,[470,462,244],.1).to(device)
        vae.load_state_dict(torch.load(location/f"official_t2p_decoder_{seed}.pt",map_location="cpu",weights_only=True))
        enc.eval()
        vae.eval()
        for kind in ("historical","fixed","sparse","dynamic","official_t2p_adapter"):
            name = f"{kind}_paired_{seed}" if kind != "official_t2p_adapter" else f"{kind}_{seed}"
            if kind != "official_t2p_adapter":
                model = (StructuredStudent(path_width,normalized_membership(masks[-1].T),len(study_codes),width,7)
                         if kind=="historical"
                         else ReferenceStudent(network,path_width,width,cfg["layers"],len(study_codes),kind)).to(device)
                model.load_state_dict(torch.load(location/f"{name}.pt",map_location="cpu",weights_only=True))
                model.eval()
            for study,d in data["test"].items():
                actual = d["protein"].numpy()
                cis = d["cis"].numpy()
                if kind=="official_t2p_adapter":
                    pred = vae.decode(normalize_latents(enc(d["x"].to(device)))).cpu().numpy()
                    residual, p = None, None
                else:
                    pred,residual,p = (x.numpy() for x in predict(model,d,kind,study_codes,device,cfg["batch_size"]))
                scores = {"cis":cis, "direct":pred}
                if residual is not None:
                    scores["cis_plus_residual"] = cis+residual
                test_scores[study][name] = {k: v for k,v in scores.items() if k != "cis"}
                observed = np.isfinite(actual)
                actual_rank, cis_rank, pred_rank = [
                    rankdata(np.where(observed,v,np.nan),axis=0,nan_policy="omit") for v in (actual,cis,pred)]
                scores["residual_rank_probe"] = pred_rank-cis_rank if residual is None else residual
                for label,which in scores.items():
                    target = actual_rank-cis_rank if label=="residual_rank_probe" else actual
                    stat, support = vector_spearman(target,[which],10)
                    rows.extend({"study":study,"model":name,"output":label,"gene":symbol,"spearman":rho,"cases":n}
                                for symbol,rho,n in zip(symbols,stat[0],support,strict=True))
                if p is not None:
                    measured = module_values(d["protein"],masks[-1][-7:]).numpy()
                    correlation, support = vector_spearman(measured,[p],10)
                    programs.extend({"study":study,"model":name,"program":key["id"],"spearman":rho,"cases":n}
                                    for key,rho,n in zip(pathways[-7:],correlation[0],support,strict=True))
    pd.DataFrame(rows).to_csv(output/"gene_metrics.csv",index=False)
    pd.DataFrame(programs).to_csv(output/"direct_program_metrics.csv",index=False)
    bootstrap_deltas(data["test"], test_scores, cfg["seeds"], output)


def bootstrap_deltas(test, scores, seeds, output):
    comparisons = [
        (kind, ref, mode) for kind, ref in
        (("fixed", "historical"), ("sparse", "fixed"), ("dynamic", "fixed"))
        for mode in ("direct", "cis_plus_residual")
    ] + [("official_t2p_adapter", "historical", "direct")]
    rng = np.random.default_rng(951)
    rows = []
    by_cancer = []
    for study, d in test.items():
        y = d["protein"].numpy()
        panel = (np.isfinite(y).sum(0) >= 10)
        y = y[:,panel]
        named = scores[study]
        labels = [(method, mode) for method in sorted(named) for mode in sorted(named[method])]
        predictions = [named[n][m][:,panel] for n,m in labels]

        def estimate(indices):
            r, _ = vector_spearman(y[indices],[z[indices] for z in predictions],10)
            averages = np.nanmean(r,axis=1)
            def method(kind, mode):
                return np.mean([averages[labels.index((f"{kind}_paired_{s}" if kind != "official_t2p_adapter"
                                                       else f"{kind}_{s}", mode))] for s in seeds])
            return np.array([method(k,m)-method(ref,m) for k,ref,m in comparisons])

        point = estimate(np.arange(len(y)))
        reps = np.stack([estimate(rng.integers(0,len(y),len(y))) for _ in range(250)])
        by_cancer.append((point,reps))
        rows.extend(delta_rows(study,comparisons,point,reps))
    point,reps = (np.mean(np.stack(x),axis=0) for x in zip(*by_cancer,strict=True))
    rows.extend(delta_rows("study_macro",comparisons,point,reps))
    pd.DataFrame(rows).to_csv(output/"paired_bootstrap.csv",index=False)


def delta_rows(study, comparisons, point, reps):
    low, high = np.quantile(reps,[.025,.975],axis=0)
    return [{"study":study,"model":a,"reference":b,"output":mode,"delta":d,"low":l,"high":h}
            for (a,b,mode),d,l,h in zip(comparisons,point,low,high,strict=True)]


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for field in ("location","foundation","author"):
        p.add_argument("--"+field,type=Path,required=True)
    p.add_argument("--cancer",required=True)
    p.add_argument("--device",default="auto")
    a=p.parse_args()
    evaluate(Path(__file__).resolve().parents[1],a.location,a.foundation,a.cancer,a.author,a.device)
