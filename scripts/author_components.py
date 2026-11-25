"""Verify limited author artifacts without importing untrusted serialized Python objects."""
import argparse
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
import torch

from data_pipeline.download import file_digest
from metacompass.protein import write_json


def pathformer(source, device):
    report = {}
    for task in ("BRCA_stage", "BRCA_survival", "plasma", "platelet"):
        path = source / "Result" / task
        files = (path / "predict_score.txt", path / "label_test.txt")
        if not all(p.is_file() for p in files):
            continue
        pred, target = [pd.read_csv(p, sep="\t", index_col="sample_id") for p in files]
        if not pred.index.is_unique or not target.index.is_unique or set(pred.index) != set(target.index):
            raise ValueError("Author predictions and labels disagree")
        y = target.loc[pred.index, "y"].to_numpy()
        p = pred.to_numpy(float)
        report[task] = {"n": len(y), "acc": accuracy_score(y, p.argmax(1)),
                        "macro_f1": f1_score(y, p.argmax(1), average="macro"),
                        "auc": roc_auc_score(y, p[:,1]) if p.shape[1] == 2 else float(np.mean([roc_auc_score(y == c, p[:, c]) for c in np.unique(y) if (y != c).any()])),
                        "sha256": {q.name: file_digest(q) for q in files}}
    sys.path.insert(0, str(source / "Pathformer_code"))
    from CustomizedLinear import CustomizedLinear
    path = source / "reference/Pathformer_pathway_gene_weight.npy.zip"
    with ZipFile(path) as archive, archive.open("Pathformer_pathway_gene_weight.npy") as file:
        mask = np.load(file)
    # Test an exact nonempty slice of the published mask through the official kernel.
    rows = np.flatnonzero(mask[:, :12].any(1))[:96]
    small = torch.tensor(mask[rows, :12], dtype=torch.float32)
    torch.manual_seed(900)
    layer = CustomizedLinear(small, bias=None).to(device)
    x = torch.randn(2, 4, len(rows), device=device, requires_grad=True)
    out = layer(x)
    out.square().mean().backward()
    report["author_sparse_operator"] = {"device":device,"published_mask_shape":list(mask.shape),
        "nonzero_edges":int(np.count_nonzero(mask)),"tested_output_shape":list(out.shape),
        "off_mask_gradients_zero":not bool((layer.weight.grad * (1-layer.mask)).count_nonzero()),
        "inputs": "Published mask with synthetic activations; original scores re-evaluated separately",
        "mask_sha256":file_digest(path)}
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="mps")
    a = p.parse_args()
    write_json(a.output, pathformer(a.source, a.device))
