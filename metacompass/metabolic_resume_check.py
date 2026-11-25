"""Verify completed metabolic stages before reusing their artifacts."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from data_pipeline.download import file_digest


def archive_valid(path):
    with ZipFile(path) as z:
        if z.testzip() is not None:
            raise ValueError(f"Archive CRC failed: {path}")


def completed_residual(arm):
    residual = arm/"residual"
    receipt = json.loads((residual/"residual.json").read_text())
    if file_digest(arm/"posttrain/best.pt") != receipt["encoder_sha256"]:
        raise ValueError("Frozen encoder checksum disagrees with residual receipt")
    tables = sorted(residual.glob("*.features.npz"))
    predictions = {p.stem for p in residual.glob("*.npz") if p.stem.count(".")==0}
    if not tables or predictions != {p.name.removesuffix(".features.npz") for p in tables}:
        raise ValueError("A private prediction or representation export is missing")
    batches=set()
    for kind, logs in receipt["calibration_stats"].items():
        last=logs["learning"][-1]
        if last["step"] != 800 or last["fit_labels"] <= 0:
            raise ValueError("Residual stage has not reached its recorded 800 updates")
        batches.add((last["fit_labels"],last["metabolic_tape_sha256"]))
        archive_valid(residual/f"{kind}.pt")
    if set(receipt["calibration_stats"]) != {"huber","pairwise","listwise"} or len(batches)!=1:
        raise ValueError("Residual objectives disagree on exposure, or an objective is missing")
    for path in tables:
        panel=path.name.removesuffix(".features.npz")
        with np.load(path,allow_pickle=False) as rep, np.load(residual/f"{panel}.npz",allow_pickle=False) as p:
            for field in p.files:
                _ = p[field]
            for field in rep.files:
                _ = rep[field]
            if not np.array_equal(p["rows"],rep["query_rows"]) or p["truth"].shape != p["ridge"].shape:
                raise ValueError(f"Mismatched export axes: {panel}")


def completed_phase(path, stage, updates):
    import torch

    receipt = json.loads((path/"learning.json").read_text())
    step=receipt["history"][-1]["step"]
    if step != updates and not (path/"early-stop.json").is_file():
        return False
    best=torch.load(path/"best.pt",map_location="cpu",weights_only=False)
    best_step=receipt["best"][1]
    if best["step"]!=best_step or best["contract"]["stage"]!=stage or not best["model"]:
        raise ValueError(f"Checkpoint does not match the learning receipt: {path}")
    return True


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("pretrain","posttrain","residual"))
    parser.add_argument("path",type=Path)
    parser.add_argument("--updates",type=int)
    args=parser.parse_args()
    if args.stage=="residual":
        completed_residual(args.path)
    elif not completed_phase(args.path,args.stage,args.updates):
        raise SystemExit(3)
