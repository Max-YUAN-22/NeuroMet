"""Harmonize public, baseline ICI cohorts and keep missing RNA distinguishable."""

import json
import re
from dataclasses import dataclass
from importlib.resources import files

import numpy as np
import pandas as pd

from data_pipeline.compass_cohorts import gide_metrics, rose_input
from data_pipeline.download import file_digest
from data_pipeline.verify import clinical, unique
from models.compass_adapter import read_tpm


@dataclass
class ClinicalCohort:
    name: str
    compass_rna: pd.DataFrame
    metabolic_rna: np.ndarray
    patients: list
    labels: np.ndarray
    source_qc: dict
    expression: pd.DataFrame | None = None


def hugo_input(cache, genes):
    workbook = cache / "hugo_fpkm.xlsx"
    metadata = cache / "Hugo_clinical.tsv"
    records = clinical(metadata)
    frame = pd.read_excel(workbook, sheet_name="FPKM", index_col="Gene")
    expected = {r["Sample_id"] + ".baseline" for r in records}
    actual = {str(c) for c in frame if str(c).endswith(".baseline")}
    # One published patient has two baseline specimens and no unambiguous specimen
    # mapping in the clinical release. Exclude both and retain one row per patient.
    if expected - actual != {"Pt27.baseline"} or actual - expected != {"Pt27A.baseline", "Pt27B.baseline"}:
        raise ValueError("Unexpected Hugo workbook and clinical baseline alias mismatch")
    records = [r for r in records if r["Sample_id"] != "Pt27"]
    columns = [r["Sample_id"] + ".baseline" for r in records]
    unique(columns, "Hugo baseline aliases")
    if not frame.index.is_unique or frame.index.hasnans:
        raise ValueError("Hugo FPKM requires one row per exact gene symbol")
    fpkm = frame[columns].T.to_numpy(float)
    denominator = fpkm.sum(1)
    if not np.isfinite(fpkm).all() or (fpkm < 0).any() or (denominator <= 0).any():
        raise ValueError("Invalid Hugo FPKM")
    rna = pd.DataFrame(fpkm / denominator[:, None] * 1e6,
                       index=[r["Index"] for r in records], columns=frame.index)
    missing = sorted(set(genes) - set(rna))
    if len(missing) / len(genes) > .05:
        raise ValueError("Hugo COMPASS gene mapping below 95%")
    compass = rna.reindex(columns=genes, fill_value=0.0)
    code = json.loads(files("compass.tokenizer").joinpath("cancer_code.json").read_text())["SKCM"]
    compass.insert(0, "cancer_code", code)
    return compass, rna, records, {"workbook_sha256": file_digest(workbook),
        "clinical_sha256": file_digest(metadata), "mapped_compass_symbols": len(genes) - len(missing),
        "zero_filled_compass_symbols": len(missing), "original_genes": rna.shape[1],
        "ambiguous_case_exclusions": 1, "rna_units": "TPM via whole-table FPKM sum per sample; exploratory conversion"}


def riaz_input(cache, genes):
    source = cache / "riaz_fpkm.csv.gz"
    key_path = cache / "compass_gene_map.csv"
    clinical_file = cache / "Riaz_clinical.tsv"
    records = clinical(clinical_file)
    frame = pd.read_csv(source, index_col=0)
    if not frame.index.is_unique or not frame.index.astype(str).str.fullmatch(r"[0-9]+").all():
        raise ValueError("Riaz FPKM requires unique Entrez gene rows")
    aliases = {}
    for key in frame.columns:
        if "_Pre_" in key:
            short = re.sub(r"-[0-9]+$", "", key)
            if short == key or short in aliases:
                raise ValueError("Unresolved Riaz GEO baseline aliquot")
            aliases[short] = key
    unique((r["Index"] for r in records), "Riaz baseline sample keys")
    if set(aliases) != {r["Index"] for r in records} or any(
            r["patient_id"] != r["participant"] or r["Sample_id"] != r["patient_id"] + "_Pre"
            or not r["Index"].startswith(r["Sample_id"] + "_") or r["cancer_type"] != "SKCM" for r in records):
        raise ValueError("Riaz GEO to COMPASS baseline patient mapping failed")
    fpkm = frame[[aliases[r["Index"]] for r in records]].to_numpy(dtype=np.float64).T
    totals = fpkm.sum(1)
    if (not np.isfinite(fpkm).all() or (fpkm < 0).any() or (totals <= 0).any()):
        raise ValueError("Invalid Riaz FPKM")
    key = pd.read_csv(key_path, dtype={"entrezgene": str}).dropna(subset=["entrezgene"])
    ambiguous = int(key.duplicated("entrezgene", keep=False).sum())
    key = key.drop_duplicates("entrezgene", keep=False).drop_duplicates("gene_name", keep=False)
    mapping = dict(zip(key["entrezgene"], key["gene_name"], strict=True))
    ix = [i for i, entrez in enumerate(frame.index.astype(str)) if entrez in mapping]
    rna = pd.DataFrame(fpkm[:, ix] / totals[:, None] * 1e6, index=[r["Index"] for r in records],
                       columns=[mapping[str(frame.index[i])] for i in ix])
    missing = set(genes) - set(rna)
    if len(missing) / len(genes) > .05:
        raise ValueError("Riaz COMPASS mapping below 95%")
    compass = rna.reindex(columns=genes, fill_value=0.)
    code = json.loads(files("compass.tokenizer").joinpath("cancer_code.json").read_text())["SKCM"]
    compass.insert(0, "cancer_code", code)
    return compass, rna, records, {"fpkm_sha256": file_digest(source), "clinical_sha256": file_digest(clinical_file),
        "gene_map_sha256": file_digest(key_path), "geo_baseline_columns": len(aliases), "geo_total_columns": frame.shape[1],
        "gene_id_type": "Entrez", "ambiguous_gene_map_rows_excluded": ambiguous,
        "mapped_compass_symbols": len(genes) - len(missing),
        "rna_units": "TPM via whole-table FPKM sum per sample; exploratory conversion"}


def load_clinical(name, cache, genes, registry, config):
    if name == "Gide":
        path = cache / "compass_gide_tpm.tsv"
        compass = read_tpm(path)
        # Reuse the audited arm namespace, release-matching and primary label checks.
        qc = gide_metrics(cache, pd.Series(0.5, index=compass.index))
        qc = {key: qc[key] for key in ("clinical_sha256", "namespace", "arm_qualified_patients")}
        qc.update(tpm_sha256=file_digest(path), rna_units="official COMPASS example TPM")
        records = clinical(cache / "compass_gide_clinical.tsv")
        rna = compass.drop(columns="cancer_code")
        patient_key = "patient_id"
    elif name == "Rose":
        compass, qc = rose_input(cache, genes, config / "rose_compass.json")
        records = clinical(cache / "Rose_clinical.tsv")
        rna = pd.read_csv(cache / "rose_tpm.tsv.gz", sep="\t", index_col=0).T
        rna = rna.loc[[r["Sample_id"] for r in records]]
        rna.index = [r["Index"] for r in records]
        qc["rna_units"] = "published Rose TPM"
        patient_key = "patient_id"
    elif name == "Riaz":
        compass, rna, records, qc = riaz_input(cache, genes)
        patient_key = "patient_id"
    elif name == "Hugo":
        compass, rna, records, qc = hugo_input(cache, genes)
        patient_key = "Patient ID"
    elif name == "IMvigor210":
        from data_pipeline.clinical_expansion import imvigor_input

        compass, rna, records, qc = imvigor_input(cache, genes)
        patient_key = "patient_id"
    elif name == "CheckMate009":
        from data_pipeline.clinical_expansion import checkmate009_input

        compass, rna, records, qc = checkmate009_input(cache, genes)
        patient_key = "patient_id"
    else:
        raise ValueError(f"Unsupported auditable cohort: {name}")
    unique((r["Index"] for r in records), "clinical sample IDs")
    by_sample = {r["Index"]: r for r in records}
    if set(compass.index) != by_sample.keys():
        raise ValueError(f"{name} clinical/RNA sample alignment failed")
    selected = [by_sample[key] for key in compass.index]
    if any(r["Timing"] != "Pre" or r["response_label"] not in {"R", "NR"} or not r[patient_key]
           for r in selected):
        raise ValueError(f"{name} requires baseline samples and COMPASS binary labels")
    patients = [f"{name}::{r[patient_key]}" for r in selected]
    unique(patients, "cohort-qualified ICI patient IDs")
    labels = np.array([r["response_label"] == "R" for r in selected], dtype=int)
    raw = rna.reindex(index=compass.index, columns=registry["genes"]).to_numpy(dtype=np.float32)
    if np.isinf(raw).any() or (raw < 0).any() or (np.isfinite(raw).mean(1) < .85).any():
        raise ValueError(f"{name} insufficient or invalid metabolic TPM")
    qc.update(n=len(patients), n_positive=int(labels.sum()),
              measured_metabolic_symbols=int(np.isfinite(raw).any(0).sum()))
    return ClinicalCohort(name, compass, raw, patients, labels, qc, rna.loc[compass.index])
