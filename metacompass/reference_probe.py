"""Matched protein probe for RNA-only and paired encoders."""
import argparse
from pathlib import Path

import pandas as pd
import torch

from metacompass.reference_benchmark import prepare, require_same_panel
from metacompass.structured_probe import module_readout
from metacompass.structured_training import module_values
from metacompass.protein import seed_everything
from models.compass_adapter import resolve_device
from models.reference_metabolic import ReferenceStudent


@torch.no_grad()
def collect(net, d, device, batch):
    tokens = []
    for start in range(0,len(d["rna"]),batch):
        idx = slice(start,start+batch)
        x, seen, rna = (d[k][idx].to(device) for k in ("x","seen","rna"))
        tokens.append(net.tokens(x,seen,rna).cpu())
    return torch.cat(tokens)


def run(root, fold, foundation, run_directory, device):
    device = resolve_device(device)
    stored = torch.load(run_directory / "preprocessing.pt", weights_only=True, map_location="cpu")
    cfg = stored["cfg"]
    seed_everything(cfg["seed"], cfg["threads"])
    out = run_directory / "probe"
    out.mkdir(exist_ok=False)
    data, paths, masks, dynamic, meta = prepare(root, out, cfg, fold, foundation, device)
    require_same_panel(stored["meta"], meta)
    rows = []
    for seed in cfg["seeds"]:
        for kind in ("fixed","sparse","dynamic"):
            for objective in ("rna","paired"):
                label = f"{kind}_{objective}_{seed}"
                net = ReferenceStudent(dynamic,386,cfg["width"],cfg["layers"],len(data["train"]),kind).to(device)
                net.load_state_dict(torch.load(run_directory/f"{label}.pt",map_location="cpu",weights_only=True))
                net.eval()
                target = module_values(torch.cat([d["protein"] for d in data["train"].values()]),masks[-1]).numpy()
                rep = torch.cat([collect(net,d,device,cfg["batch_size"]) for d in data["train"].values()]).numpy()
                for n,d in data["test"].items():
                    x = collect(net,d,device,cfg["batch_size"]).numpy()
                    y = module_values(d["protein"],masks[-1]).numpy()
                    rows.extend({"model":label,"study":n,**a} for a in module_readout(rep,x,target,y,paths,10.))
                print(f"{fold} {label} complete",flush=True)
    pd.DataFrame(rows).to_csv(out/"metrics.csv",index=False)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cancer", required=True)
    p.add_argument("--foundation",type=Path,required=True)
    p.add_argument("--run-directory",type=Path,required=True)
    p.add_argument("--device",default="auto")
    a=p.parse_args()
    run(Path(__file__).resolve().parents[1],a.cancer,a.foundation,a.run_directory,a.device)
