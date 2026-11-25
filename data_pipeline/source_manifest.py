"""Phase 0 resource, cohort and sample manifests."""

import csv
import gzip
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from data_pipeline.download import CPGTA_UCEC_RNA_SHA256, fetch, fetch_ucec_rna_member, file_digest
from data_pipeline.ici_sources import braun_workbook, hugo_workbook, rose_recist
from data_pipeline.verify import clinical, clinical_summary, tpm_matrix, unique


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_sources(config: Path) -> list[dict]:
    with config.open(encoding="utf-8", newline="") as stream:
        sources = list(csv.DictReader(stream))
    unique((item["source_id"] for item in sources), "source IDs")
    files = [item["filename"] for item in sources if item["filename"]]
    unique(files, "cache filenames")
    if any(Path(name).name != name or name in {".", ".."} for name in files):
        raise ValueError("Cache filenames must be basenames")
    return sources


def audit_file(source: dict, cache: Path, download: bool) -> dict:
    name = source["filename"]
    row = dict(source, state="listed", downloaded=False, bytes=None, sha256=None,
               sample_count_verified=None, missing_fields=[], notes=None, http_status=None, resolved_url=None)
    if not name:
        return row
    path = cache / name
    try:
        if download and not path.exists():
            loader = fetch_ucec_rna_member if source["source_id"] == "cpgta_ucec_rna_member" else fetch
            row["http_status"], row["resolved_url"] = loader(source["source_url"], path)
        if not path.is_file():
            row["notes"] = "File absent from cache"
            return row
        row.update(state="downloaded", downloaded=True, bytes=path.stat().st_size,
                   sha256=file_digest(path))
        role = source["role"]
        if role == "clinical":
            rows = clinical(path)
            row["sample_count_verified"] = len(rows)
            row["missing_fields"] = [
                key for key, present in {
                    "patient_id": any(field in rows[0] for field in ("patient_id", "Patient ID")),
                    "RECIST": all(bool(item["RECIST"]) for item in rows),
                }.items() if not present
            ]
        elif role == "expression":
            samples, genes = tpm_matrix(path, genes_in_rows=source["source_id"] == "rose_tpm")
            row["sample_count_verified"] = len(samples)
            row["notes"] = f"{len(genes)} expression features"
        elif source["source_id"] == "rose_geo_soft":
            row["sample_count_verified"] = len(rose_recist(path))
        elif source["source_id"] == "hugo_fpkm":
            workbook = hugo_workbook(path)
            row["sample_count_verified"] = workbook["n_specimens"]
            row["notes"] = f"{workbook['n_features']} FPKM feature rows declared in workbook"
        elif source["source_id"] == "braun_supplement":
            workbook = braun_workbook(path)
            row["sample_count_verified"] = workbook["n_specimens"]
            row["notes"] = f"{workbook['n_clinical_rna_matches']} clinical/RNA joins across all arms"
        elif role == "omics_member":
            if row["sha256"] != CPGTA_UCEC_RNA_SHA256:
                raise ValueError("Unexpected SHA-256 for the pinned UCEC RNA member")
            row["notes"] = "Uncompressed study matrix with pinned member SHA-256"
        elif role in {"source_archive", "omics_archive"}:
            with zipfile.ZipFile(path) as archive:
                row["notes"] = f"{len(archive.namelist())} ZIP members; contents require separate QC"
        elif name.endswith(".json"):
            metadata = json.loads(path.read_text())
            if not isinstance(metadata, dict) or "files" not in metadata:
                raise ValueError("Expected file inventory JSON")
            row["notes"] = f"{len(metadata['files'])} files listed"
        elif source["source_id"] == "mrna_request":
            if not path.read_text().startswith("# Data Request Template"):
                raise ValueError("Unexpected data-request document")
            row["notes"] = "Access request template"
        elif source["source_id"] in {"gene_map", "rose_key"}:
            opener = gzip.open if path.suffix == ".gz" else Path.open
            required = {"ensid", "gene_name"} if source["source_id"] == "gene_map" else {
                "Sample ID", "Omniseq_RS_ID (RNAseq)"
            }
            with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
                columns = next(csv.reader(stream), [])
            if not required <= set(columns):
                raise ValueError("Unexpected mapping schema")
        else:
            return row
        row["state"] = "schema_verified"
    except (OSError, ValueError, KeyError, ImportError, StopIteration, zipfile.BadZipFile, csv.Error) as error:
        row["http_status"] = getattr(error, "code", row["http_status"])
        row["notes"] = str(error)
    return row


def audit_ici(cache: Path, resources: list[dict]) -> tuple[list[dict], list[dict]]:
    cohorts = sorted({row["cohort_id"] for row in resources if row["role"] == "study"})
    resource_by_id = {row["source_id"]: row for row in resources}
    summaries, sample_rows = [], []
    for cohort in cohorts:
        files = [row for row in resources if row["cohort_id"] == cohort]
        summaries.append(summary := {
            "study_id": "Ravi" if cohort.startswith("Ravi-") else cohort,
            "cohort_id": cohort,
            "access_status": ";".join(sorted({row["access_status"] for row in files})),
            "clinical_rows": None,
            "distinct_patient_id_values": None,
            "n_patients": None,
            "n_R": None,
            "n_NR": None,
            "rna_rows": None,
            "clinical_rna_matches": None,
            "native_endpoint_matches": None,
            "pt_gene_exact_match": None,
            "overlap_check": "cross-cohort identity not resolved",
            "qc_status": "listed",
            "response_definition": None,
            "notes": None,
        })
        if cohort == "Braun" and resource_by_id.get("braun_supplement", {}).get("state") == "schema_verified":
            observed = braun_workbook(cache / "braun_clinical.xlsx")
            summary.update(
                rna_rows=observed["n_specimens"], clinical_rna_matches=observed["n_clinical_rna_matches"],
                n_patients=observed["n_nivolumab"], qc_status="schema_verified",
                response_definition="Publisher ORR and Benefit fields are separate; no harmonized labels assigned",
                notes=f"Nivolumab by trial: {observed['nivolumab_cohorts']}; ORR: {observed['nivolumab_orr']}; normalized input, overlap with Miao/Choueiri unresolved",
            )
        clin = resource_by_id.get(f"{cohort.lower()}_clinical", {})
        if clin.get("state") != "schema_verified":
            continue
        rows = clinical(cache / clin["filename"])
        stats = clinical_summary(rows)
        summary.update({key: stats[key] for key in ("clinical_rows", "distinct_patient_id_values", "n_R", "n_NR")})
        summary.update(qc_status="schema_verified", response_definition="as supplied by COMPASS; source audit pending")
        expression = resource_by_id.get(f"{cohort.lower()}_tpm", {})
        matched = set()
        match_field = "Sample_id" if cohort == "Rose" else "Index"
        if expression.get("state") == "schema_verified":
            rna_ids, genes = tpm_matrix(cache / expression["filename"], genes_in_rows=cohort == "Rose")
            matched = rna_ids & {row[match_field] for row in rows}
            summary.update(rna_rows=len(rna_ids), clinical_rna_matches=len(matched))
            guide = resource_by_id.get("gide_tpm", {})
            if guide.get("state") == "schema_verified":
                with (cache / guide["filename"]).open(newline="") as stream:
                    official_genes = set(next(csv.reader(stream, delimiter="\t"))[2:])
                summary["pt_gene_exact_match"] = len(official_genes & set(genes))
        if cohort == "Hugo" and resource_by_id.get("hugo_fpkm", {}).get("state") == "schema_verified":
            observed = hugo_workbook(cache / "hugo_fpkm.xlsx")
            match_field = "Sample_id"
            matched = observed["baseline_ids"] & {row[match_field] for row in rows}
            summary.update(rna_rows=observed["n_specimens"], clinical_rna_matches=len(matched),
                           notes="Original GEO FPKM workbook; input scale differs from COMPASS TPM")

        if cohort == "Gide":
            example = resource_by_id.get("gide_example_clinical", {})
            if example.get("state") == "schema_verified":
                alternate = {row["Index"]: row for row in clinical(cache / example["filename"])}
                agreeing = sum(
                    row["Index"] in alternate and all(
                        alternate[row["Index"]][k] == row[k]
                        for k in ("Sample_id", "Timing", "response_label", "RECIST", "ICI")
                    ) for row in rows
                )
                example_ids = len({row["patient_id"] for row in alternate.values() if row.get("patient_id")})
                summary["notes"] = f"{agreeing} matching clinical records across releases; example has {example_ids} patient_id values"
            if summary["distinct_patient_id_values"] != len(rows):
                summary["overlap_check"] = "numeric and arm-qualified Gide identifiers require original crosswalk"
            summary["response_definition"] = "COMPASS CR/PR vs SD/PD; original Gide includes durable SD"
        if cohort == "Rose" and len(matched) == len(rows):
            patients = {row.get("patient_id") for row in rows}
            if len(patients) == len(rows) and all(patients):
                summary["n_patients"] = len(patients)
                summary["notes"] = "Within-cohort distinct patient IDs in matched TPM; cross-cohort identity pending"
            summary["response_definition"] = "COMPASS CR/PR vs SD/PD"
            if resource_by_id.get("rose_geo_soft", {}).get("state") == "schema_verified":
                original = rose_recist(cache / "rose_soft.txt.gz")
                summary["native_endpoint_matches"] = sum(
                    original.get(row.get("geo")) == row["RECIST"] for row in rows if row["RECIST"]
                )
        for row in rows:
            sample_rows.append({
                "study_id": cohort, "cohort_id": cohort, "sample_id": row["Sample_id"],
                "patient_id": row.get(stats["patient_id_field"]), "expression_key": row[match_field],
                "treatment": row["ICI"], "pretreatment_flag": {"Pre": True, "Post": False}.get(row["Timing"]),
                "response_definition": summary["response_definition"], "label": {"R": 1, "NR": 0}[row["response_label"]],
                "recist": row["RECIST"], "assay": "bulk RNA-seq", "rna_joined": row[match_field] in matched,
                "gene_id_type": {"Gide": "HGNC gene symbol", "Rose": "source gene identifiers"}.get(cohort) if matched else None,
                "expression_unit": ("FPKM" if cohort == "Hugo" else "TPM") if row[match_field] in matched else None,
                "source_url": clin["source_url"], "download_method": clin["download_method"],
                "access_status": clin["access_status"], "sha256": clin["sha256"],
                "overlap_check": summary["overlap_check"], "qc_status": "schema_verified",
            })
    return summaries, sample_rows


def phase0_readiness(cohorts, proteins):
    """Summarize inventory progress; fold approval is evaluated by the Stage B command."""
    ici_ready = sum(row["qc_status"] in {"split_approved", "benchmark_ready"} for row in cohorts)
    protein_ready = sum(row["qc_status"] in {"split_approved", "benchmark_ready"} for row in proteins)
    schema_verified = any(row["qc_status"] == "schema_verified" for row in (*cohorts, *proteins))
    status = "split_approved" if ici_ready and protein_ready else (
        "pending_fold_qc" if schema_verified else "pending_source_qc"
    )
    return {"status": status, "scope": "Phase 0 inventory; Stage B approvals are recorded by audit_protein",
            "split_approved_cohorts": ici_ready, "split_approved_proteomics_studies": protein_ready}


def audit(config: Path, cache: Path, output: Path, requested: list[str], *, download: bool) -> dict:
    sources = read_sources(config)
    known = {item["source_id"] for item in sources if item["filename"]}
    if set(requested) - known:
        raise ValueError(f"Unknown or non-downloadable sources: {sorted(set(requested) - known)}")
    if download and not requested:
        raise ValueError("Select explicit --source IDs for download")
    output.mkdir(parents=True, exist_ok=True)
    resources = [audit_file(item, cache, download and item["source_id"] in requested) for item in sources]
    cohorts, samples = audit_ici(cache, resources)
    from data_pipeline.proteome_audit import audit_proteome
    proteins, protein_samples, archive_inventory = audit_proteome(cache, resources)
    result = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "resources": resources, "ici_cohorts": cohorts, "proteomics_studies": proteins,
        "archive_inventory": archive_inventory,
        "gate_0": phase0_readiness(cohorts, proteins),
    }
    (output / "data_manifest.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_csv(output / "source_manifest.csv", [
        dict(row, missing_fields=";".join(row["missing_fields"])) for row in resources
    ])
    write_csv(output / "available_ici_cohorts.csv", cohorts)
    if samples:
        write_csv(output / "ici_samples.local.csv", samples)
    else:
        (output / "ici_samples.local.csv").unlink(missing_ok=True)
    if proteins:
        write_csv(output / "proteomics_studies.csv", proteins)
    else:
        (output / "proteomics_studies.csv").unlink(missing_ok=True)
    if protein_samples:
        write_csv(output / "proteomics_samples.local.csv", protein_samples)
    else:
        (output / "proteomics_samples.local.csv").unlink(missing_ok=True)
    return result
