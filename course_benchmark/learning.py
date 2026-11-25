"""Export the monitor curves separately from the held-donor ranking."""
import argparse
import json
from pathlib import Path

import pandas as pd

CURVES = {
    "ProgramHub Direct": ("programhub-metabolic-program-full-3019-1", "met"),
    "ProgramHub Multi-task": ("programhub-metabolic-program-full-3019-1", "multi"),
    "OmniPLE": ("omniple-metabolic-program-confirm-3019-1", "met"),
}


def run(artifacts,out):
    rows=[]
    for model,(run_name,regime) in CURVES.items():
        path=Path("sicc/runs")/run_name/regime/"posttrain/learning.json"
        doc=json.loads((artifacts/path).read_text())
        for row in doc["history"]:
            selected=row["monitor"]["selection"]
            exposure=row["exposure"]
            rows.append({"model":model,"step":row["step"],"train_huber":row["train_huber"],
                         "metabolite":selected["metabolite"],"lipid":selected["lipid"],
                         "metabolite_labels":exposure["abundance"]["labels"],"lipid_labels":exposure["lipid"]["labels"],
                         "evaluation_scope":"historical_fit_monitor","archive":str(path)})
    pd.DataFrame(rows).to_csv(out,sep="\t",index=False,float_format="%.8g")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    run(**vars(parser.parse_args()))
