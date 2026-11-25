"""Schema and endpoint observations for original supplementary ICI sources."""

import gzip
from collections import Counter
from pathlib import Path

from data_pipeline.verify import unique


def rose_recist(path: Path) -> dict[str, str]:
    result = {}
    accession = None
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.startswith("^SAMPLE = "):
                accession = line.split(" = ", 1)[1].strip()
            elif line.startswith("!Sample_characteristics_ch1 = io.response: "):
                if not accession or accession in result:
                    raise ValueError("Invalid or repeated Rose GEO response accession")
                result[accession] = line.split(": ", 1)[1].strip()
    if not result:
        raise ValueError("Missing Rose GEO response annotations")
    return result


def hugo_workbook(path: Path) -> dict:
    from openpyxl import load_workbook

    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        sheet = workbook["FPKM"]
        header = next(sheet.values)
        samples = header[1:]
        unique(samples, "Hugo expression specimen IDs")
        if header[0] != "Gene" or any("." not in sample for sample in samples):
            raise ValueError("Unexpected Hugo FPKM schema")
        return {
            "n_features": sheet.max_row - 1,
            "n_specimens": len(samples),
            "baseline_ids": unique((s.removesuffix(".baseline") for s in samples if s.endswith(".baseline")),
                                   "Hugo baseline specimen IDs"),
        }
    finally:
        workbook.close()


def braun_workbook(path: Path) -> dict:
    from openpyxl import load_workbook

    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        sheet = workbook["S4A_RNA_Expression"]
        expression = sheet.values
        next(expression)
        feature, *rna_ids = next(expression)
        sample_ids = unique(rna_ids, "Braun RNA IDs")
        rows = workbook["S1_Clinical_and_Immune_Data"].values
        next(rows)
        headers = next(rows)
        if feature != "gene_name" or not {"SUBJID", "RNA_ID", "Arm", "Cohort", "ORR"} <= set(headers):
            raise ValueError("Unexpected Braun supplementary schema")
        paired = [record for row in rows if (record := dict(zip(headers, row)))["RNA_ID"] in sample_ids]
        linked = unique((row["RNA_ID"] for row in paired), "Braun clinical RNA IDs")
        patients = [row for row in paired if row["Arm"] == "NIVOLUMAB"]
        unique((row["SUBJID"] for row in patients), "Braun nivolumab subject IDs")
        return {
            "n_features": sheet.max_row - 2, "n_specimens": len(sample_ids),
            "n_clinical_rna_matches": len(linked),
            "n_nivolumab": len(patients),
            "nivolumab_cohorts": dict(Counter(row["Cohort"] for row in patients)),
            "nivolumab_orr": dict(Counter(str(row["ORR"]) for row in patients)),
        }
    finally:
        workbook.close()
