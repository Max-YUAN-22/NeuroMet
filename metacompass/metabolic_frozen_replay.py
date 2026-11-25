"""Replay round-one calibration-disjoint features on historical development."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from scipy import sparse
import torch

from data_pipeline.download import file_digest
from metacompass import metabolic_program_data as data_module
from metacompass.metabolic_frozen_cv import run as fit_kernels
from metacompass.metabolic_program_train import Settings, build_model, donor_digest
from metacompass.metabolic_residual_cv import assemble
from metacompass.v71_data import json_write


def replay(release, scope, gem, checkpoint, out, device):
    artifact = torch.load(checkpoint, map_location="cpu", weights_only=False)
    c = artifact["contract"]
    if c["stage"] != "posttrain" or c["arm"] not in ("0","1") or c.get("nested") is not None:
        raise ValueError("Historical replay requires a round-one separately calibrated backbone")
    width = len(artifact["model"]["fit_mean"])
    names = ("log_weights","program","gene")
    logw,ind,axis = (artifact["model"][f"program_pool.{k}"].numpy() for k in names)
    graph = sparse.csr_matrix((np.exp(logw),(ind,axis)),shape=(c["programs"],width))
    original=data_module.programs
    try:
        data_module.programs=lambda *args: graph
        settings=Settings(**c["settings"])
        data=data_module.ProgramData(release,scope,gem,c["arm"],settings.nmf_components)
    finally:
        data_module.programs=original
    if c["data"]!=data.input_sha or c["fit_donor_sha256"]!=donor_digest(data):
        raise ValueError("Historical checkpoint support or frozen inputs differ")
    data.monitor=data.historical.copy()
    for panel in data.assays.values():
        panel.monitor=panel.historical
    if set(data.donor[data.monitor]) & set(data.donor[data.support|data.calibration]):
        raise ValueError("Historical query crossed representation or readout fitting")
    torch.manual_seed(c["seed"])
    model=build_model(data,settings,c["arch"],c["regime"],device).eval()
    random=build_model(data,settings,c["arch"],c["regime"],device).eval()
    model.load_state_dict(artifact["model"])
    plates,views=assemble(model,data,settings,device,{"random":random})
    out.mkdir(parents=True,exist_ok=True)
    for p in plates:
        panel=data.assays[p.label]
        np.savez_compressed(out/f"{p.label}.npz",truth=p.query_y,donor=p.query_donor,
                            rows=p.query_rows,targets=p.targets,identity=p.identity,
                            ridge=p.query_base,absolute=views[p.label]["direct"])
        np.savez_compressed(out/f"{p.label}.features.npz",**views[p.label],
                            calibration_rows=panel.rows[panel.calibration],query_rows=p.query_rows)
    fit_kernels(release,out,historical=True)
    json_write(out/"provenance.json",{"historical_replay":True,"encoder_sha256":file_digest(checkpoint),
                                     "source_sha256":file_digest(Path(__file__)),"config":c,"checkpoint_step":artifact["step"]})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("release","scope","gem","checkpoint","out"):
        p.add_argument(f"--{name}",type=Path,required=True)
    p.add_argument("--device",default="cpu")
    opts=p.parse_args()
    os.umask(0o077)
    torch.set_num_threads(4)
    replay(opts.release,opts.scope,opts.gem,opts.checkpoint,opts.out,torch.device(opts.device))


if __name__=="__main__":
    main()
