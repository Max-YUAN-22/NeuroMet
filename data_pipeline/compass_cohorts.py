"""Explicit release matching and label policies for COMPASS evaluation."""

import json
from collections import Counter
from importlib.resources import files

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from data_pipeline.download import file_digest
from data_pipeline.ici_sources import rose_recist
from data_pipeline.verify import clinical, tpm_matrix, unique


def binary_metrics(labels, probabilities):
    labels = np.asarray(labels)
    probabilities = np.asarray(probabilities)
    if set(labels) != {0, 1} or len(labels) != len(probabilities) or not np.isfinite(probabilities).all():
        raise ValueError("Expected aligned binary outcomes and finite probabilities")
    return {"n": len(labels), "n_positive": int(labels.sum()), "prevalence": float(labels.mean()),
            "auroc": float(roc_auc_score(labels, probabilities)),
            "auprc_average_precision": float(average_precision_score(labels, probabilities))}


def gide_metrics(cache, probability):
    primary_file = cache / "compass_gide_clinical.tsv"
    secondary_file = cache / "Gide_clinical.tsv"
    primary = {r["Index"]: r for r in clinical(primary_file)}
    secondary = {r["Index"]: r for r in clinical(secondary_file)}
    if (not probability.index.is_unique or set(probability.index) != primary.keys()
            or primary.keys() != secondary.keys()):
        raise ValueError("Gide predictions and both clinical releases must have identical unique indices")
    fields = ("Sample_id", "response_label", "RECIST", "Timing", "ICI", "ICI_target")
    patients, accessions, benchmark, sensitivity = [], [], [], []
    recist = Counter()
    for key in probability.index:
        a, b = primary[key], secondary[key]
        if any(a[k] != b[k] for k in fields) or a["Timing"] != "Pre":
            raise ValueError("Gide clinical release mismatch or nonbaseline sample")
        arm = {"CTLA4+PD1": "ipiPD1", "PD1": "PD1"}.get(b["ICI_target"])
        patient = f'{b["patient_id"]}_{arm}'
        if arm is None or not b["patient_id"].isdigit() or a["patient_id"] != patient:
            raise ValueError("Unexpected Gide patient arm namespace")
        patients.append(patient)
        accessions.append(b["rnaseq_id"])
        label = int(a["response_label"] == "R")
        benchmark.append(label)
        response = a["RECIST"]
        recist[response] += 1
        if response in {"PR", "CR", "PD"}:
            sensitivity.append(int(response != "PD"))
        elif response == "SD":
            months, days = float(a["PFS_Months"]), float(b["Progression Free Survival (Days)"])
            event = {"Yes": 1, "No": 0}.get(b["Progressed"])
            if (not np.isfinite(days) or days < 0 or not np.isclose(days / 30, months)
                    or event is None or event != int(a["PFS_Event"])):
                raise ValueError("Gide PFS differs between releases")
            sensitivity.append(1 if days > 180 else (0 if event else None))
        else:
            raise ValueError(f"Unsupported Gide RECIST outcome: {response}")
    unique(patients, "Gide arm-qualified patients")
    unique(accessions, "Gide sequencing accessions")
    sensitivity_keep = [label is not None for label in sensitivity]
    return {
        "clinical_sha256": {"example": file_digest(primary_file), "standard": file_digest(secondary_file)},
        "namespace": "Gide::trial-arm (PD1 or ipiPD1)::source numeric ID",
        "numeric_ids": len({row["patient_id"] for row in secondary.values()}),
        "arm_qualified_patients": len(patients),
        "arms": dict(Counter(row["ICI_target"] for row in primary.values())),
        "recist": dict(recist),
        "benchmark_compass_labels": binary_metrics(benchmark, probability.to_numpy()),
        "durable_sd_proxy": {
            "definition": "Gide 2019 RECIST with published PFS days as a proxy for duration of SD: CR/PR or SD >180 days; PD or SD progression by 180 days; short censored SD excluded",
            "days_per_month": 30,
            "relabeled": sum(x is not None and x != y for x, y in zip(sensitivity, benchmark, strict=True)),
            "excluded": sum(not keep for keep in sensitivity_keep),
            **binary_metrics([x for x in sensitivity if x is not None], probability.to_numpy()[sensitivity_keep]),
        },
    }


def align_rose(expression, genes, allowed_missing, cancer_code):
    if not expression.columns.is_unique or not expression.index.is_unique:
        raise ValueError("Duplicate Rose gene or sample IDs")
    missing = set(genes).difference(expression.columns)
    if missing != set(allowed_missing):
        raise ValueError(f"Rose missing genes differ from reviewed allowlist: {sorted(missing)}")
    x = expression.reindex(columns=genes, fill_value=0.0)
    x.insert(0, "cancer_code", cancer_code)
    return x


def rose_input(cache, genes, policy_file):
    path = cache / "rose_tpm.tsv.gz"
    clinical_file = cache / "Rose_clinical.tsv"
    geo = cache / "rose_soft.txt.gz"
    policy = json.loads(policy_file.read_text())
    rna_ids, _ = tpm_matrix(path, genes_in_rows=True)
    rows = clinical(clinical_file)
    unique((r["patient_id"] for r in rows), "Rose local patient IDs")
    outcomes = rose_recist(geo)
    if any(r["Timing"] != "Pre" or r["cancer_type"] != "BLCA" or r["Sample_id"] not in rna_ids
           or outcomes.get(r["geo"]) != r["RECIST"] for r in rows):
        raise ValueError("Rose clinical/TPM/GEO validation failed")
    code = json.loads(files("compass.tokenizer").joinpath("cancer_code.json").read_text())["BLCA"]
    x = pd.read_csv(path, sep="\t", index_col=0).T
    x = x.loc[[r["Sample_id"] for r in rows]]
    x.index = pd.Index([r["Index"] for r in rows], name="Index")
    aligned = align_rose(x, genes, policy["zero_fill_symbols"], code)
    report = {"matched_samples": len(aligned), "exact_gene_symbols": len(genes) - len(policy["zero_fill_symbols"]),
              "missing_unmeasured_zero_filled": policy["zero_fill_symbols"], "tpm_sha256": file_digest(path),
              "clinical_sha256": file_digest(clinical_file), "geo_sha256": file_digest(geo),
              "policy_sha256": file_digest(policy_file), "cancer_code": code}
    return aligned, report
