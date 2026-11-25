"""Check the reference result bundle against the fixed crossover and exposure protocol."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from data_pipeline.download import file_digest


def verify(run, report):
    manifest = json.loads((report/"provenance.json").read_text())
    patterns = {
        "pdac": {"PDC000248":150,"PDC000270":137},
        "gbm": {"PDC000204":99,"PDC000446":95},
    }
    protein = pd.read_csv(report/"protein_metrics.csv")
    cohorts = pd.read_csv(report/"clinical_metrics.csv")
    for fold, outer in patterns.items():
        evidence = manifest[fold]
        details = evidence["run"]
        assert details["device"] == "mps"
        assert details["counts"]["test"] == outer
        assert not (outer.keys() & details["counts"]["train"].keys())
        assert not (outer.keys() & details["counts"]["validation"].keys())
        a = protein[protein.cancer == fold.upper()]
        assert a.groupby(["study","output"]).genes_scored.nunique().eq(1).all()
        for model, checkpoint in evidence["checkpoints"].items():
            if model.startswith("official_t2p_adapter_"):
                seed = model.rsplit("_",1)[-1]
                for key in ("align","decoder"):
                    path = run/fold/f"official_t2p_{key}_{seed}.pt"
                    assert file_digest(path) == checkpoint[key]["sha256"]
            else:
                assert file_digest(run/fold/f"{model}.pt") == checkpoint["sha256"]
    assert set(cohorts.cohort) == {"Gide","Rose","Hugo","Riaz","IMvigor210"}
    assert cohorts.groupby("cohort").size().nunique() == 1
    assert np.isfinite(cohorts[["auroc","auprc_average_precision"]].to_numpy()).all()
    assert file_digest(run/"clinical/clinical.pt") == manifest["clinical"]["checkpoint_sha256"]
    print(f"Verified {len(protein)} external protein rows and {len(cohorts)} clinical comparison rows.")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--report",type=Path,required=True)
    args=parser.parse_args()
    verify(args.run,args.report)
