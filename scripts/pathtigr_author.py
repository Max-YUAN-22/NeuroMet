"""Apply pinned notebook classifier to the authors' frozen pathway activity release."""
import argparse
import ast
import io
import json
import pickle
from pathlib import Path
import subprocess
import types

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import average_precision_score, roc_auc_score

from data_pipeline.download import file_digest
from metacompass.protein import write_json


class ReleasedActivity(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ("torch.storage", "_load_from_bytes"):
            return lambda value: torch.load(io.BytesIO(value), map_location="cpu", weights_only=True)
        allowed = {
            ("torch._utils", "_rebuild_tensor_v2"), ("collections", "OrderedDict"),
            ("pandas.core.series", "Series"), ("pandas.core.internals.managers", "SingleBlockManager"),
            ("pandas.core.indexes.base", "_new_Index"), ("pandas.core.indexes.base", "Index"),
            ("numpy.core.multiarray", "_reconstruct"), ("numpy", "ndarray"), ("numpy", "dtype"),
            ("builtins", "slice"),
        }
        if (module, name) not in allowed:
            raise pickle.UnpicklingError(f"Unexpected global {module}.{name}")
        return super().find_class(module, name)


def classifier(source, checkpoint):
    note = json.loads((source / "Code/predicit.ipynb").read_text())
    classes = {"TransformerModel", "InterpretableTransformerLayer"}
    env = vars(types.ModuleType("__main__"))
    env.update(nn=nn, torch=torch)
    found = set()
    for cell in note["cells"]:
        code = "".join(cell.get("source", []))
        if not any(f"class {name}" in code for name in classes):
            continue
        tree = ast.parse(code)
        definitions = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name in classes]
        exec(compile(ast.Module(body=definitions, type_ignores=[]), "pinned_prediction_notebook", "exec"), env)
        found.update(node.name for node in definitions)
    if found != classes:
        raise ValueError("Pinned classifier classes not present")
    allowed = [(env[k], f"__main__.{k}") for k in classes]
    allowed.extend([nn.ModuleList, nn.MultiheadAttention, nn.Linear, nn.Sequential, nn.ReLU, nn.LayerNorm, nn.Dropout,
                    nn.modules.linear.NonDynamicallyQuantizableLinear])
    with torch.serialization.safe_globals(allowed):
        return torch.load(checkpoint, map_location="cpu", weights_only=True).eval()


def run(root, output, device):
    rev = "f0e41d49d87b7b2a2ae476b69bb6c02aded7f20a"
    if subprocess.check_output(["git","-C",str(root),"rev-parse","HEAD"], text=True).strip() != rev:
        raise ValueError("Unexpected PathTIGR source")
    result = {"scope":"Released classifier and pathway representations, data with original treatment groups", "device":device}
    for name, n, tag in (("Snyder",60,"CTLA4"), ("Hugo",30,"PD1")):
        raw = root / f"Data/{name}"
        checkpoint = root / f"Data/best_model_{tag}.pt"
        model = classifier(root, checkpoint).to(device)
        inputs = [raw / f"pathway_activity_{n}.pkl", raw / f"patient_response_{n}.pkl"]
        with inputs[0].open("rb") as stream:
            x = ReleasedActivity(stream).load()
        with inputs[1].open("rb") as stream:
            y = ReleasedActivity(stream).load()
        if not isinstance(x, torch.Tensor) or not isinstance(y, pd.Series) or len(x) != len(y):
            raise ValueError("Author features and labels disagree")
        with torch.no_grad():
            score = model(x.reshape(len(y),230,6).float().to(device))[0].softmax(1)[:,1].cpu().numpy()
        result[name] = {"n":len(y),"positive":int(y.sum()),"auroc":roc_auc_score(y,score),
                        "auprc":average_precision_score(y,score),"tensors":list(x.shape),
                        "parameters":sum(p.numel() for p in model.parameters()),
                        "sha256":{f.name:file_digest(f) for f in (*inputs,checkpoint)}}
    write_json(output,result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--device",default="mps")
    a=p.parse_args()
    run(a.source,a.output,a.device)
