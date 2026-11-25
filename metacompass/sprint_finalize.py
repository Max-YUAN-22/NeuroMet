"""Advance a competitive medium finalist without sacrificing the full Wide run."""
import argparse
import fcntl
import json
from pathlib import Path

from data_pipeline.download import file_digest
from metacompass.architecture_search import setup
from metacompass.protein import seed_everything, write_json
from metacompass.sprint_training import run_trial
from models.compass_adapter import resolve_device


def finalize(root,cancer,foundation,reference,output,config,device):
    cfg=json.loads(config.read_text()) | {"config_sha256":file_digest(config)}
    with (output/".winner.lock").open("a") as file:
        fcntl.flock(file,fcntl.LOCK_EX)
        dest=output/"model_selection.json"
        if dest.exists():
            r=json.loads(dest.read_text())
            if r["config_sha256"]!=cfg["config_sha256"]:
                raise ValueError("A different search already finalized this fold")
            return
        wide=json.loads((output/"selected.json").read_text())
        rung=json.loads((output/f'rung-{cfg["rungs"][1]}.json').read_text())
        medium=next((t for t in rung if t["settings"]["width"]!=384),None)
        winner=wide
        medium_record=None
        if medium and medium["score"]>=max(t["score"] for t in rung if t["settings"]["width"]==384):
            device=resolve_device(device)
            seed_everything(cfg["seed"],cfg["threads"])
            data,_,masks,graph,tower,_=setup(root,output,cancer,reference,foundation,device)
            settings=medium["settings"]
            medium_record=run_trial(output/settings["id"],data,masks,graph,tower,cfg,settings,cfg["rungs"][-1],device,None)
            if medium_record["score"]>wide[0]["score"]:
                control=run_trial(output/(settings["id"]+"-rna"),data,masks,graph,tower,cfg,settings,
                                  cfg["rna_control_epochs"],device,None,"rna")
                winner=[medium_record,control]
        write_json(dest,{"config_sha256":cfg["config_sha256"],"selected":winner,
                         "mandatory_wide":wide,"additional_finalist":medium_record})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("foundation","reference","output","config"):
        p.add_argument("--"+key,required=True,type=Path)
    p.add_argument("--cancer",required=True,choices=("PDAC","GBM"))
    p.add_argument("--device",default="auto")
    a=p.parse_args()
    finalize(Path(__file__).resolve().parents[1],a.cancer,a.foundation,a.reference,a.output,a.config,a.device)
