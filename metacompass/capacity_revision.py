"""Run the fixed-capacity and fixed-budget MetaCOMPASS comparison."""
import argparse
import json
from pathlib import Path

import torch

from data_pipeline.download import file_digest
from metacompass.architecture_search import fit_trial, setup
from metacompass.foundation import git_revision
from metacompass.protein import seed_everything, write_json
from models.compass_adapter import resolve_device


def run(root, cancer, foundation, reference, output, config, device):
    cfg = json.loads(config.read_text())
    device = resolve_device(device)
    seed_everything(cfg["seed"], cfg["threads"])
    output.mkdir(exist_ok=True, parents=True)
    data, _, masks, graph, tower, meta = setup(root, output, cancer, reference, foundation, device)
    run_path = output / "provenance.json"
    record = {**meta, "config_sha256": file_digest(config), "device": device,
              "torch": str(torch.__version__), "starting_git": git_revision(root)}
    if run_path.is_file():
        prior = json.loads(run_path.read_text())
        if any(prior[k] != record[k] for k in ("config_sha256", "sources", "device")):
            raise ValueError("Cannot resume under a different run contract")
    else:
        write_json(run_path, record)
    results = []
    for arm in cfg["arms"]:
        mode = arm["supervision"]
        settings = {**cfg["settings"], **{k:v for k,v in arm.items() if k != "supervision"}}
        result = fit_trial(output / arm["id"], data, graph, masks, tower, cfg, settings, device,
                           cfg["epochs"], cfg["seed"], mode, final=True)
        results.append(result)
    if len({r["updates"] for r in results}) != 1:
        raise ValueError("Capacity arms did not receive the same update budget")
    static, adaptive = (r for r in results if r["settings"]["id"] in ("wide_static", "wide_adaptive"))
    if static["parameters"] != adaptive["parameters"]:
        raise ValueError("Wide control and revised model capacities differ")
    write_json(output / "selected.json", results)


def args():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("foundation", "reference", "output", "config"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--cancer", choices=("PDAC","GBM"), required=True)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


if __name__=="__main__":
    a = args()
    run(Path(__file__).resolve().parents[1], a.cancer, a.foundation, a.reference, a.output, a.config, a.device)
