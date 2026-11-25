"""Export the published MetaRidge–Ridge contrasts without recomputing scores."""
import argparse
from pathlib import Path

import pandas as pd

BULKFORMER = "MetaRidge-BulkFormer"
RNA = "MetaRidge-RNA"

# The full-specimen lanes and donor-resolved subsets have separate estimates.
ROWS = (
    ("v12_oof", "metabolite", BULKFORMER, "v1.2 OOF · metabolite"),
    ("v12_oof", "lipid", BULKFORMER, "v1.2 OOF · lipid"),
    ("renal_paper_specimen", "metabolite", RNA, "UnitedMet · all specimens"),
    ("renal_resolved_specimen", "metabolite", RNA, "UnitedMet · resolved specimens"),
    ("renal_strict_donor", "metabolite", RNA, "UnitedMet · strict donors"),
    ("gaze_cohort", "metabolite", RNA, "GAZE cohort · all specimens"),
    ("gaze_cohort_resolved", "metabolite", RNA, "GAZE cohort · resolved specimens"),
    ("gaze_cohort_plus_targets", "metabolite", RNA, "GAZE joint holdout · all specimens"),
    ("gaze_cohort_plus_targets_resolved", "metabolite", RNA, "GAZE joint holdout · resolved specimens"),
)


def comparisons(path):
    archive = pd.read_csv(path, sep="\t")
    archive = archive[archive.endpoint=="all"].set_index(["lane","task","method"], verify_integrity=True)
    rows = []
    for lane, task, model, label in ROWS:
        ridge = archive.loc[lane,task,"Ridge"]
        augmented = archive.loc[lane,task,"MetaRidge"]
        if (ridge[["studies","targets","observations"]] != augmented[["studies","targets","observations"]]).any():
            raise ValueError(f"Archived support differs for {lane}/{task}")
        rows.append({"lane":lane, "task":task, "model":model, "label":label,
                     "studies":int(ridge.studies), "targets":int(ridge.targets), "observations":int(ridge.observations),
                     "ridge_mean_rho":ridge.mean_rho, "metaridge_mean_rho":augmented.mean_rho,
                     "paired_delta":augmented.paired_delta, "ci95_low":augmented.ci95_low,
                     "ci95_high":augmented.ci95_high})
    return pd.DataFrame(rows)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--macro",type=Path,default=Path("course_benchmark/results/macro.tsv"))
    parser.add_argument("--out",type=Path,default=Path("course_benchmark/results/metaridge_comparison.tsv"))
    args=parser.parse_args()
    comparisons(args.macro).to_csv(args.out,sep="\t",index=False,na_rep="NA",float_format="%.7g")
