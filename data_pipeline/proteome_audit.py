"""Audit CPGTA's study-specific tumor matrices and PDC case metadata."""

import csv
import hashlib
import io
import json
import math
from collections import Counter, defaultdict
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from zipfile import ZipFile

from data_pipeline.download import file_digest
from data_pipeline.verify import unique


def study_matrix(raw, name: str, *, protein: bool) -> tuple[list[str], int, int, Counter]:
    missing = Counter()
    features = Counter()
    with io.TextIOWrapper(raw, encoding="utf-8-sig", newline="") as text:
        reader = csv.reader(text)
        header = next(reader)
        ids = header[1:]
        unique(ids, f"{name} case-level columns")
        if not ids:
            raise ValueError(f"{name} has no case columns")
        for row in reader:
            if len(row) != len(header) or not row[0].strip():
                raise ValueError(f"Invalid feature row in {name}")
            features[row[0]] += 1
            for case, value in zip(ids, row[1:], strict=True):
                if value in {"", "NA", "NaN"}:
                    if not protein:
                        raise ValueError(f"Missing RNA TPM in {name}")
                    missing[case] += 1
                    continue
                number = float(value)
                if not math.isfinite(number) or (not protein and number < 0):
                    raise ValueError(f"Invalid abundance in {name}")
    if not features:
        raise ValueError(f"{name} has no features")
    return ids, features.total(), features.total() - len(features), missing


def inventory(cache: Path) -> list[dict]:
    path = cache / "cpgta_zenodo.json"
    if not path.exists():
        return []
    result = []
    for item in sorted(json.loads(path.read_text())["files"], key=lambda f: f["key"]):
        name = item["key"]
        local = cache / name
        verified = None
        if local.is_file():
            algorithm, expected = item["checksum"].split(":", 1)
            verified = local.stat().st_size == item["size"] and file_digest(local, algorithm) == expected
        result.append({
            "filename": name, "source_url": item["links"]["self"], "expected_bytes": item["size"],
            "expected_checksum": item["checksum"], "archive_checksum_match": verified,
        })
    return result


def bio_cases(source_zip: Path, *, identity_records=None) -> tuple[list[dict], dict]:
    mapping = "CPGTA-master/inst/extdata/cancer_PDC_info.csv"
    specimens = "CPGTA-master/inst/extdata/Biospecimen.zip"
    cases = defaultdict(lambda: defaultdict(set))
    with ZipFile(source_zip) as source:
        studies = list(csv.DictReader(io.StringIO(source.read(mapping).decode("utf-8-sig"))))
        with ZipFile(io.BytesIO(source.read(specimens))) as inner:
            for study in studies:
                pdc_id = study["Proteome"]
                bio_name = f"{pdc_id}_biospecimen.csv"
                if bio_name not in inner.namelist():
                    continue
                with inner.open(bio_name) as raw, io.TextIOWrapper(raw, encoding="utf-8-sig") as text:
                    for row in csv.DictReader(text):
                        if row["Sample Type"] == "Primary Tumor":
                            cases[pdc_id][row["Case Submitter ID"]].add(row["Aliquot Submitter ID"])
                            if identity_records is not None:
                                identity_records[pdc_id][row["Case Submitter ID"]].add(
                                    (row["Case ID"], row["Sample ID"], row["Aliquot ID"])
                                )
    return studies, cases


def audit_proteome(cache: Path, resources: list[dict]) -> tuple[list[dict], list[dict], list[dict]]:
    archives = inventory(cache)
    state = {row["source_id"]: row["state"] for row in resources}
    if state.get("cpgta_source") != "schema_verified":
        return [], [], archives

    studies, cases = bio_cases(cache / "cpgta_repo.zip")
    outcomes = []
    for study in studies:
        outcomes.append({
            "study_id": study["Proteome"],
            "cancer_type": study["abbreviation"],
            "rna_study_id": study["Transcriptome"] or None,
            "clinical_pair_granularity": "case submitter ID; RNA aliquot match unverified",
            "n_rna": None, "n_protein": None, "n_paired_case_ids": None, "n_paired_primary_tumor_cases": None,
            "n_tcga_barcode_pairs": None, "n_case_ids_shared_with_other_paired_studies": None,
            "protein_member_sha256": None, "rna_member_sha256": None,
            "protein_feature_rows": None, "rna_feature_rows": None, "duplicate_protein_feature_rows": None,
            "duplicate_rna_feature_rows": None, "mean_protein_missingness": None,
            "qc_status": "listed",
            "notes": "No RNA study in CPGTA registry" if not study["Transcriptome"] else "Pair QC pending",
        })
    verified = {row["filename"] for row in archives if row["archive_checksum_match"]}
    # A pinned, lossless study member is usable independently of the full RNA ZIP.
    has_full_rna = "Transcriptome.zip" in verified
    has_ucec_rna = state.get("cpgta_ucec_rna_member") == "schema_verified"
    if "Proteome.zip" not in verified or not (has_full_rna or has_ucec_rna):
        return outcomes, [], archives

    pairs_by_study = {}
    sample_rows = []
    with ExitStack() as stack:
        proteome = stack.enter_context(ZipFile(cache / "Proteome.zip"))
        rna = stack.enter_context(ZipFile(cache / "Transcriptome.zip")) if has_full_rna else None
        for row in outcomes:
            pdc = row["study_id"]
            rna_id = row["rna_study_id"]
            p_file = f"{pdc}_pro_tumor_tidy.csv"
            r_file = f"{rna_id}_rna_tumor_tidy.csv"
            if p_file not in proteome.namelist():
                continue
            if rna is not None and r_file in rna.namelist():
                open_rna = partial(rna.open, r_file)
            elif pdc == "PDC000125" and has_ucec_rna:
                open_rna = partial((cache / r_file).open, "rb")
            else:
                continue
            with proteome.open(p_file) as reader:
                pr_ids = next(csv.reader(io.StringIO(reader.readline().decode("utf-8-sig"))))[1:]
            with open_rna() as reader:
                rna_ids = next(csv.reader(io.StringIO(reader.readline().decode("utf-8-sig"))))[1:]
            try:
                unique(pr_ids, f"{p_file} cases")
                unique(rna_ids, f"{r_file} cases")
            except ValueError as error:
                row["notes"] = str(error)
                continue
            paired = set(pr_ids) & set(rna_ids)
            primary = paired & cases[pdc].keys()
            pairs_by_study[pdc] = paired
            row.update(
                n_rna=len(rna_ids), n_protein=len(pr_ids), n_paired_case_ids=len(paired),
                n_paired_primary_tumor_cases=len(primary),
                n_tcga_barcode_pairs=sum(case.startswith("TCGA-") for case in paired),
                qc_status="downloaded", notes="Tumor matrix headers paired; full value QC pending",
            )
            if pdc != "PDC000125":
                continue

            try:
                _, n_prot, dup_prot, missing = study_matrix(proteome.open(p_file), p_file, protein=True)
                _, n_rna, dup_rna, _ = study_matrix(open_rna(), r_file, protein=False)
            except ValueError as error:
                row["notes"] = str(error)
                continue
            with proteome.open(p_file) as raw:
                row["protein_member_sha256"] = hashlib.file_digest(raw, "sha256").hexdigest()
            with open_rna() as raw:
                row["rna_member_sha256"] = hashlib.file_digest(raw, "sha256").hexdigest()
            row.update(
                protein_feature_rows=n_prot, rna_feature_rows=n_rna,
                duplicate_protein_feature_rows=dup_prot, duplicate_rna_feature_rows=dup_rna,
                mean_protein_missingness=(sum(missing[case] for case in primary) / (len(primary) * n_prot)) if primary else None,
                qc_status="schema_verified", notes="Study-specific tidy matrices; pathway coverage and split review pending",
            )
            for case in sorted(set(pr_ids) | set(rna_ids)):
                sample_rows.append({
                    "proteomics_study": pdc, "patient_id": case, "sample_id": None,
                    "paired_status": "case_matched" if case in paired else "unpaired",
                    "primary_tumor_case_verified": case in primary,
                    "protein_aliquots": len(cases[pdc].get(case, ())),
                    "platform": "TMT-10 mass spectrometry",
                    "protein_scale": "relative abundance; source scale audit pending",
                    "normalization_history": "CPGTA per-study tidy; quantitative provenance review pending",
                    "protein_missingness": missing[case] / n_prot if case in pr_ids else None,
                    "RNA_platform": "RNA-seq", "expression_unit": "TPM",
                    "TCGA_overlap": "TCGA barcode" if case.startswith("TCGA-") else "no TCGA barcode; exact PT exposure unverified",
                    "protein_target_coverage": None, "qc_status": "schema_verified",
                })
    pair_counts = Counter(case for cases_ in pairs_by_study.values() for case in cases_)
    for row in outcomes:
        if has_full_rna and row["study_id"] in pairs_by_study:
            row["n_case_ids_shared_with_other_paired_studies"] = sum(
                pair_counts[case] > 1 for case in pairs_by_study[row["study_id"]]
            )
    return outcomes, sample_rows, archives
