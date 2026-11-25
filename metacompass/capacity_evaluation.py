"""Score locked capacity models and compare PCA with a learned native token readout."""
import argparse
import json
from functools import partial
from pathlib import Path

import torch

from data_pipeline.download import file_digest
from metacompass.architecture_clinical import run as clinical
from metacompass.architecture_evaluation import run_protein
from metacompass.reference_benchmark import require_same_panel


def specs(reference, search, cfg, legacy=False, *, archive):
    ref = torch.load(reference / "preprocessing.pt", weights_only=True, map_location="cpu")
    source = json.loads((archive / "provenance.json").read_text())
    require_same_panel(source, ref["meta"])
    entries = []
    for r in json.loads((archive / "selected.json").read_text()):
        s = r["settings"]
        if s["family"] != "sparse":
            continue
        ck = archive / s["family"] / f"{s['id']}-{r['supervision']}-{r['seed']}" / r["checkpoint"]
        entries.append({**r, "source":"pr14", "id":f"sparse_{r['supervision']}_{r['seed']}", "path":ck})
    if legacy:
        return entries
    optimized = json.loads((search / "selected.json").read_text())
    expected = {a["id"] for a in cfg["arms"]}
    if {r["settings"]["id"] for r in optimized} != expected:
        raise ValueError("Complete a locked run before external scoring")
    for r in optimized:
        s = r["settings"]
        model_id = s["id"].removesuffix("_rna") + f"_{r['supervision']}_{r['seed']}"
        entries.append({**r, "source":"capacity", "id":model_id, "path":search/s["id"]/r["checkpoint"]})
    return entries


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("protein","clinical-pca","clinical-native","archived-native"))
    for name in ("foundation","reference","archive","search","config","output"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--cancer",choices=("PDAC","GBM"),required=True)
    p.add_argument("--device",default="auto")
    a = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    provider = partial(specs, archive=a.archive)
    if a.stage == "protein":
        cfg = json.loads(a.config.read_text())
        run_protein(root,a.cancer,a.foundation,a.reference,a.search,a.output,a.config,a.device,
                    spec_provider=provider,expected_trials=len(cfg["arms"]),report_capacity=True)
    else:
        if a.cancer != "PDAC":
            raise ValueError("PDAC is the locked source for clinical transfer")
        clinical(root,a.foundation,a.reference,a.search,a.output,a.config,a.device,
                 legacy=a.stage=="archived-native",native=a.stage!="clinical-pca",
                 spec_provider=provider,route_set={"raw","projected","distilled","fusion"},retain_predictions=True)


if __name__=="__main__":
    main()
