"""Prespecified RECIST transfer sensitivity in neoadjuvant chemoimmunotherapy."""
import json
from importlib.resources import files

import numpy as np
import pandas as pd

from data_pipeline.clinical_research import ClinicalCohort
from data_pipeline.download import file_digest


def load_nsclc(cache, genes, registry):
    expression = cache / "GSE207422_NSCLC_bulk_RNAseq_log2TPM.txt.gz"
    metadata = cache / "GSE207422_NSCLC_bulk_RNAseq_metadata.xlsx"
    hashes = {"tpm_sha256": file_digest(expression), "metadata_sha256": file_digest(metadata)}
    if tuple(hashes.values()) != (
            "fab29dc212ace1c45fd9333f2cf9d277eac6236d89945931efceede0f20e74b9",
            "c22d003db9315f38c95d7b51f46f2047130d213f6c4daa77f4dd754951930ea5"):
        raise ValueError("Unexpected independent GEO release")
    raw = pd.read_csv(expression, sep="\t", index_col=0)
    annotation = pd.read_excel(metadata).dropna(subset=["Resource"])
    if (not raw.index.is_unique or not raw.columns.is_unique or not annotation["Sample"].is_unique
            or not annotation["Patient"].is_unique or set(raw) != set(annotation["Sample"])
            or not set(annotation["Resource"]) <= {"Pre-treatment biopsy", "Pre_biopsy"}
            or not set(annotation["RECIST"]) <= {"CR", "PR", "SD", "PD"}
            or annotation[["Chemotherapy", "PD1 Antibody"]].isna().any().any()):
        raise ValueError("GSE207422 case, timing, treatment or assay contract failed")
    # Exclude cases with unspecified or mixed histology before evaluating outcomes.
    codes = json.loads(files("compass.tokenizer").joinpath("cancer_code.json").read_text())
    typed = annotation["Pathology"].map({"Adeno": codes["LUAD"], "Squamous": codes["LUSC"]})
    rows = annotation.loc[typed.notna()].copy()
    tpm = np.exp2(raw[rows["Sample"]].T) - 1.
    if not np.isfinite(tpm.to_numpy()).all() or (tpm.to_numpy() < 0).any() or not tpm.sum(1).between(.98e6, 1.02e6).all():
        raise ValueError("Author log2TPM units do not recover a valid TPM library")
    mapped = len(set(genes) & set(tpm.columns))
    if mapped < .95 * len(genes):
        raise ValueError("Independent NSCLC assay gene mapping below 95%")
    comp = tpm.reindex(columns=genes, fill_value=0.)
    comp.insert(0, "cancer_code", typed.loc[rows.index].to_numpy(int))
    response = rows["RECIST"].isin(["CR", "PR"]).to_numpy(int)
    patients = [f"GSE207422::{x}" for x in rows["Patient"]]
    return ClinicalCohort("GSE207422", comp, tpm.reindex(columns=registry["genes"]).to_numpy(np.float32),
                          patients, response, {**hashes, "n": len(response), "n_positive": int(response.sum()),
                          "ambiguous_histology_excluded": len(annotation) - len(rows), "mapped_compass_genes": mapped,
                          "treatment": "Neoadjuvant anti-PD-1 plus chemotherapy", "endpoint": "RECIST CR/PR vs SD/PD"}, tpm)
