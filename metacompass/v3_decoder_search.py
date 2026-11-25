"""Development-only local decoder rebalancing for low-variance metabolite channels."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from data_pipeline.download import file_digest
from data_pipeline.metabolic_v3 import json_file
from metacompass.metabolite_benchmark import Data, STUDIES
from metacompass.v3_adaptation import Bank, Fold, macro, neural
from metacompass.v3_pretraining import MODES
from models.compass_adapter import resolve_device


def run(a):
    data=Data(a.data)
    bank=Bank(data,a.root,resolve_device(a.device),128)
    registry=json.loads(Path("configs/research_registry.json").read_text())
    cfg=json.loads(Path("configs/metabolic_v3_training.json").read_text())
    cfg.update(json.loads(a.config.read_text()))
    a.output.mkdir(parents=True,exist_ok=False)
    rows,locks,curves=[],[],[]
    for held in STUDIES:
        dev=[s for s in STUDIES if s!=held]
        scores=defaultdict(list)
        for validation in dev:
            fold=Fold(data,[s for s in dev if s!=validation],[validation],registry)
            truth=data.measured(validation)
            anchors={n:fold.anchor(n) for n in (16.,64.)}
            for mode in MODES:
                for variant in ("normalized_direct","normalized_residual"):
                    pa,epoch,trace=neural(fold,bank,mode,cfg["seed"],variant,cfg,anchors[16.],truth)
                    curves.extend({"held":held,"validation":validation,"mode":mode,"variant":variant,**r} for r in trace)
                    branches=[(alpha,w,base+w*pa) for alpha,base in anchors.items()
                              for w in cfg["mixing_weights"]]
                    if variant=="normalized_direct":
                        branches.append((0.,1.,.5+pa))
                    for alpha,weight,p in branches:
                        score=macro(truth,p,fold.support)
                        scores[mode,variant,alpha,weight].append((score,epoch))
                        rows.append({"held":held,"validation":validation,"mode":mode,"variant":variant,
                                     "alpha":alpha,"weight":weight,"median_spearman":score,"head_epoch":epoch})
            print("Local decoder development",held,validation,flush=True)
        fitted={}
        for mode in MODES:
            candidates=[{"mode":m,"variant":v,"anchor":a_,"weight":w,"epochs":int(np.median([u[1] for u in z])),
                         "selection":float(np.mean([u[0] for u in z]))}
                        for (m,v,a_,w),z in scores.items() if m==mode]
            separate=max((p for p in candidates if p["anchor"]==0),key=lambda p:p["selection"])
            blended=max((p for p in candidates if p["anchor"]>0),key=lambda p:p["selection"])
            fitted[mode]=blended|{"standalone":separate}
        locks.append({"held":held,"models":fitted})
        json_file(a.output/"selection.json",locks)
        pd.DataFrame(rows).to_csv(a.output/"development.csv",index=False)
        pd.DataFrame(curves).to_csv(a.output/"learning.csv",index=False)
    json_file(a.output/"run.json",{"config_sha256":file_digest(a.config),
             "graph_sha256":bank.graph_hash,"pretraining_rna_sha256":bank.rna_hash,
             "checkpoints":bank.checksums,"source_inventory_sha256":file_digest(data.path/"inventory.json")})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("artifacts/metabolic-v3-training"))
    p.add_argument("--data",type=Path,default=Path("data/v3/processed"))
    p.add_argument("--config",type=Path,default=Path("configs/metabolic_v3_decoder_search.json"))
    p.add_argument("--device",default="mps")
    p.add_argument("--output",type=Path,required=True)
    run(p.parse_args())
