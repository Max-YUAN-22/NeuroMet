"""Audited extensions to the existing pretreatment ICI release."""

from importlib.resources import files
import json

import numpy as np
import pandas as pd

from data_pipeline.download import file_digest


IMVIGOR_RELEASE_DIGEST = "b7f1cfb648cc6125e48ba9ff5094e4ed547ad4758cf68fca5117767ebf65df2e"


def imvigor_input(cache, genes):
    release = cache / "imvigor210_cds.RData"
    source = cache / "imvigor210_tpm.tsv.gz"
    phenotype = cache / "imvigor210_clinical.tsv"
    provenance = cache / "imvigor210_export_qc.tsv"
    if file_digest(release) != IMVIGOR_RELEASE_DIGEST:
        raise ValueError("IMvigor210 count release differs from the pinned author data")
    table = pd.read_csv(phenotype, sep="\t", dtype=str, keep_default_na=False)
    if (list(table) != ["sample", "patient", "BOR"] or table.empty
            or (table == "").any().any() or table["sample"].duplicated().any()
            or table["patient"].duplicated().any() or not table["BOR"].isin(["CR", "PR", "SD", "PD"]).all()):
        raise ValueError("Invalid IMvigor210 baseline sample, patient, or endpoint")
    expression = pd.read_csv(source, sep="\t", index_col=0).T
    if not expression.columns.is_unique or set(expression.index) != set(table["sample"]):
        raise ValueError("IMvigor210 TPM keys disagree with the released phenotype")
    expression = expression.loc[table["sample"]]
    values = expression.to_numpy()
    totals = values.sum(1)
    if (not np.isfinite(values).all() or (values < 0).any()
            or (totals < 9e5).any() or (totals > 1e6 + 1).any()):
        raise ValueError("IMvigor210 positive-length counts do not reconstruct whole-transcriptome TPM")
    missing = set(genes) - set(expression)
    if len(missing) > .05 * len(genes):
        raise ValueError("IMvigor210 COMPASS gene mapping below 95%")
    compass = expression.reindex(columns=genes, fill_value=0.)
    code = json.loads(files("compass.tokenizer").joinpath("cancer_code.json").read_text())["BLCA"]
    compass.insert(0, "cancer_code", code)
    records = [{"Index": sample, "patient_id": patient, "Timing": "Pre",
                "response_label": "R" if bor in {"CR", "PR"} else "NR"}
               for sample, patient, bor in table.itertuples(index=False, name=None)]
    qc = pd.read_csv(provenance, sep="\t").iloc[0].astype(int).to_dict()
    if len(records) != qc["assayed"] - qc["nonevaluable"]:
        raise ValueError("IMvigor210 exported specimen totals do not reconcile")
    qc.update(release_sha256=IMVIGOR_RELEASE_DIGEST, tpm_sha256=file_digest(source),
              clinical_sha256=file_digest(phenotype), rna_units="TPM from source counts and feature lengths",
              pretreatment="Mariathasan 2018 baseline tumor release", endpoint="confirmed ORR CR/PR vs SD/PD",
              gene_id_type="unique source gene symbols", mapped_compass_symbols=len(genes) - len(missing),
              zero_filled_compass_symbols=len(missing))
    return compass, expression, records, qc


CHECKMATE009_DIGEST = "73b26d15e6c0fc5ef6aff2dea64f3e6904b7f2d5258abde7ee6534b9bec3a99e"


def checkmate009_input(cache, genes):
    """Recover the separately published TPM subset of the Braun trial family."""
    source = cache / "checkmate009_bi_tpm.xlsx"
    if file_digest(source) != CHECKMATE009_DIGEST:
        raise ValueError("CheckMate 009 workbook differs from the pinned supplement")
    with pd.ExcelFile(source) as book:
        abundance, patients, specimens = [pd.read_excel(book, sheet_name=sheet, header=1)
                                          for sheet in ("E", "F", "G")]
    if (not abundance["Gene"].is_unique or abundance["Gene"].isna().any()
            or not specimens["sample_id"].is_unique or not patients["patient_id"].is_unique
            or set(specimens["cohort"]) != {"BMS CA209-009"} or set(specimens["disease"]) != {"renal"}
            or not set(specimens["RNAseq_sample_context"]) <= {"pre", "on"}
            or set(patients["cohort"]) != {"BMS CA209-009"}):
        raise ValueError("Unexpected CheckMate 009 gene, sample, patient or trial namespace")
    pre = specimens.loc[specimens["RNAseq_sample_context"] == "pre", ["sample_id", "patient_id"]]
    table = pre.merge(patients[["patient_id", "RECIST"]], on="patient_id", validate="one_to_one", how="left")
    if not table["RECIST"].isin(["CR", "PR", "SD", "PD"]).all():
        raise ValueError("CheckMate 009 pretreatment cases require an evaluable published RECIST label")
    expression = abundance.set_index("Gene")[table["sample_id"]].T
    values = expression.to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any() or not np.allclose(values.sum(1), 1e6, atol=10, rtol=0):
        raise ValueError("CheckMate 009 expression is inconsistent with whole-transcriptome TPM")
    missing = set(genes) - set(expression)
    if len(missing) > .05 * len(genes):
        raise ValueError("CheckMate 009 COMPASS gene mapping below 95%")
    compass = expression.reindex(columns=genes, fill_value=0.)
    code = json.loads(files("compass.tokenizer").joinpath("cancer_code.json").read_text())["KIRC"]
    compass.insert(0, "cancer_code", code)
    records = [{"Index": sample, "patient_id": patient, "Timing": "Pre",
                "response_label": "R" if endpoint in {"CR", "PR"} else "NR"}
               for sample, patient, endpoint in table.itertuples(index=False, name=None)]
    return compass, expression, records, {
        "source_sha256": CHECKMATE009_DIGEST, "rna_units": "published TPM, Bi et al. Table S2E",
        "pretreatment": "explicit pre context in Table S2G; nivolumab monotherapy",
        "endpoint": "RECIST Table S2F CR/PR vs SD/PD", "assayed_columns": abundance.shape[1] - 1,
        "on_treatment_excluded": int((specimens["RNAseq_sample_context"] == "on").sum()),
        "unmatched_rna_excluded": len(set(abundance.columns[1:]) - set(specimens["sample_id"])),
        "mapped_compass_symbols": len(genes) - len(missing), "zero_filled_compass_symbols": len(missing),
    }
