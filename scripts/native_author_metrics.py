"""Score the untouched T2Pdecoder scripts on the provided paired GBM fixture."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import torch

from data_pipeline.download import file_digest
from metacompass.protein import write_json
from metacompass.t2p_adapter import load_author, normalize_latents


def main(author, files, output, verify_mps=False):
    x = files / "data/test_gbm_rna_df.csv"
    y = files / "data/test_gbm_pro_df.csv"
    rw = files / "saved_model/embedding/glioma/rna_encoder_best.pth"
    pw = files / "saved_model/embedding/glioma/pro_encoder_best.pth"
    vw = files / "saved_model/T2Pdecoder/glioma/BN_VAE_best.pth"
    data = pd.read_csv(y, index_col="PID")
    emb = pd.read_csv(output / "rna_emb_df_author_gbm.csv", index_col="PID")
    lookup = pd.read_csv(files / "data/pro_list.csv")["pro"].tolist()
    predicted = pd.read_csv(output / f"generated_data_{len(emb)}.csv")
    assert len(lookup) == len(set(lookup)) == data.shape[1] == predicted.shape[1] and lookup == list(data.columns)
    assert emb.index.is_unique and data.index.is_unique and set(emb.index) == set(data.index)
    values = data.loc[emb.index].to_numpy()
    a = predicted.to_numpy()
    correlations = []
    for p, t in zip(a.T, values.T, strict=True):
        valid = np.isfinite(t)
        if valid.sum() >= 3 and np.ptp(t[valid]) and np.ptp(p[valid]):
            correlations.append(spearmanr(t[valid], p[valid]).statistic)
    with torch.no_grad():
        mod = load_author(author)
        models = [mod.EmbeddingModel(n, [951,184,162], 12) for n in (18860, 5738)]
        models.append(mod.VAE(5738,12,[470,462,244]))
        for net, path in zip(models, (rw,pw,vw), strict=True):
            net.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    if verify_mps:
        rna, _, decode = (model.eval().to("mps") for model in models)
        rna_input = pd.read_csv(x, index_col="PID").loc[emb.index].to_numpy(np.float32)
        with torch.no_grad():
            mps = decode.decode(normalize_latents(rna(torch.from_numpy(rna_input).to("mps")))).cpu().numpy()
        np.testing.assert_allclose(mps, a, rtol=1e-3, atol=1e-5)
        parity = output.parent / "official_port_mps"
        parity.mkdir(exist_ok=True)
        write_json(parity / "device_parity.json", {"device":"mps","cases":len(mps),
                   "max_abs_delta":float(np.max(np.abs(mps - a.astype(np.float32)))),
                   "rtol":1e-3,"atol":1e-5})
    write_json(output / "author_metrics.json", {
        "cases": len(a), "proteins": len(lookup), "scored_proteins": len(correlations),
        "protein_spearman_mean": float(np.mean(correlations)),
        "protein_spearman_median": float(np.median(correlations)),
        "rmse_released_units": float(np.sqrt(np.nanmean((a-values)**2))),
        "parameters": dict(zip(("rna","protein","vae"), (sum(t.numel() for t in net.parameters()) for net in models), strict=True)),
        "source_sha256": {str(p.relative_to(files)): file_digest(p) for p in (x,y,rw,pw,vw,files / "data/pro_list.csv")},
        "scope": "Author example and released glioma weights, training exposure not assumed independent"})


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("author","files","output"):
        p.add_argument(f"--{k}",type=Path,required=True)
    p.add_argument("--verify-mps", action="store_true")
    a=p.parse_args()
    main(a.author,a.files,a.output,a.verify_mps)
