"""Case-level CPGTA numeric QC and grouping for Stage B."""

import csv
import hashlib
import io
import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from zipfile import ZipFile

import numpy as np
import pandas as pd

from data_pipeline.download import file_digest
from data_pipeline.proteome_audit import bio_cases, inventory
from data_pipeline.verify import unique


def load_registry(path):
    registry = json.loads(path.read_text())
    pathways = registry["pathways"]
    ids = [pathway["id"] for pathway in pathways]
    unique(ids, "pathway IDs")
    for pathway in pathways:
        unique(pathway["genes"], f'{pathway["id"]} genes')
        if not pathway["genes"]:
            raise ValueError("Empty pathway")
    genes = sorted({gene for pathway in pathways for gene in pathway["genes"]})
    gene_sets = [set(p["genes"]) for p in pathways]
    membership = np.array([[gene in members for gene in genes] for members in gene_sets], dtype=bool)
    return registry, genes, ids, membership


def read_matrix(archive, member, *, protein):
    data = archive.read(member)
    header = next(csv.reader(io.StringIO(data.split(b"\n", 1)[0].decode("utf-8-sig"))))
    unique(header[1:], f"{member} case columns")
    frame = pd.read_csv(io.BytesIO(data), index_col=0, dtype={header[0] or "Unnamed: 0": str})
    if frame.empty or not frame.index.map(lambda x: isinstance(x, str) and bool(x.strip())).all():
        raise ValueError(f"{member} has blank or invalid features")
    values = frame.to_numpy(dtype=np.float64)
    if not np.isfinite(values).any() or np.isinf(values).any() or (not protein and (np.isnan(values).any() or (values < 0).any())):
        raise ValueError(f"{member} invalid {'relative protein' if protein else 'RNA TPM'}")
    duplicate = frame.index.duplicated(keep=False)
    if not protein and not (frame.sum(axis=0) > 0).all():
        raise ValueError(f"{member} contains zero-library RNA")
    return frame.loc[~duplicate], {
        "source_member": member, "sha256": hashlib.sha256(data).hexdigest(),
        "case_columns": len(frame.columns), "features": len(frame), "ambiguous_feature_rows_removed": int(duplicate.sum()),
        "minimum": float(np.nanmin(values)), "maximum": float(np.nanmax(values)),
    }


@dataclass
class Study:
    rna: np.ndarray
    protein: np.ndarray
    patients: list[str]
    report: dict
    exclusions: list[dict]
    identities: dict = field(default_factory=dict)


def pathway_support(protein, membership, cfg):
    count = np.isfinite(protein).astype(int) @ membership.T.astype(int)
    required = np.maximum(cfg["min_proteins"], np.ceil(cfg["min_protein_fraction"] * membership.sum(axis=1)))
    return count, count >= required


CPGTA_METADATA_SHA256 = "449eef1a6f08bef57b4f5c134e51481288ce87f042b20d0e06994fea516d625f"


def load_studies(cache, registry_file, evidence_file, cfg, requested=()):
    registry, genes, ids, membership = load_registry(registry_file)
    evidence = json.loads(evidence_file.read_text())
    verified = {row["filename"] for row in inventory(cache) if row["archive_checksum_match"]}
    if not {"Proteome.zip", "Transcriptome.zip"} <= verified:
        raise ValueError("Both CPGTA archives must match the cached Zenodo release checksums")
    if file_digest(cache / "cpgta_repo.zip") != CPGTA_METADATA_SHA256:
        raise ValueError("CPGTA sample metadata differs from the audited release")
    records = defaultdict(lambda: defaultdict(set))
    mapping, cases = bio_cases(cache / "cpgta_repo.zip", identity_records=records)
    studies = {}
    with ZipFile(cache / "Proteome.zip") as proteome, ZipFile(cache / "Transcriptome.zip") as transcriptome:
        for row in mapping:
            study, rna_id = row["Proteome"], row["Transcriptome"]
            if requested and study not in requested:
                continue
            provenance = evidence.get(study)
            report = {"study": study, "cancer": row["abbreviation"], "rna_study": rna_id or None,
                      "provenance": provenance, "local_normalization": "fit on training partition only",
                      "paired_granularity": "case submitter ID; RNA aliquot crosswalk unavailable"}
            try:
                if not rna_id:
                    raise ValueError("No RNA mapping in CPGTA registry")
                rna, report["rna"] = read_matrix(transcriptome, f"{rna_id}_rna_tumor_tidy.csv", protein=False)
                protein, report["protein"] = read_matrix(proteome, f"{study}_pro_tumor_tidy.csv", protein=True)
            except (ValueError, KeyError) as error:
                report.update(state="excluded", reason=str(error))
                studies[study] = Study(np.empty((0, len(genes))), np.empty((0, len(genes))), [], report, [])
                continue
            common = sorted(set(rna.columns) & set(protein.columns))
            x = rna.reindex(index=genes, columns=common).T.to_numpy()
            y = protein.reindex(index=genes, columns=common).T.to_numpy()
            counts, supported = pathway_support(y, membership, cfg)
            exclusions = []
            for patient in sorted(set(rna.columns) ^ set(protein.columns)):
                exclusions.append({"case": patient, "reason": "unpaired RNA or protein"})
            eligible, identities = [], {}
            for i, patient in enumerate(common):
                aliquots = cases[study].get(patient, ())
                reasons = []
                record = records[study].get(patient, ())
                if len(aliquots) != 1 or len(record) != 1 or not all(next(iter(record), ())):
                    reasons.append("missing or ambiguous primary tumor protein aliquot")
                if np.isfinite(x[i]).mean() < cfg["min_case_rna_coverage"]:
                    reasons.append("RNA registry coverage below threshold")
                if supported[i].mean() < cfg["min_case_pathway_coverage"]:
                    reasons.append("protein pathway coverage below threshold")
                if reasons:
                    exclusions.append({"case": patient, "reason": "; ".join(reasons)})
                else:
                    eligible.append(i)
                    identities[patient] = next(iter(record))
            patients = [common[i] for i in eligible]
            report.update(state="case_qc_pass" if patients else "excluded", paired_cases=len(common),
                          eligible_cases=len(patients), tcga_barcode_cases=sum(p.startswith("TCGA-") for p in patients),
                          primary_tumor_case_matches=sum(p in cases[study] for p in common),
                          multiple_primary_tumor_aliquots=sum(len(cases[study].get(p, ())) > 1 for p in common),
                          exclusions=dict(Counter(row["reason"] for row in exclusions)),
                          mean_registry_rna_coverage=float(np.isfinite(x).mean()) if common else None,
                          mean_registry_protein_coverage=float(np.isfinite(y).mean()) if common else None,
                          median_rna_library_sum=float(rna.sum(axis=0).median()),
                          gene_identifier="source gene symbol; exact match only; ambiguous features removed",
                          input_processing="CPGTA tumor_tidy; normalized nor matrices and pan-study ComBat excluded",
                          transfer_scale_status="documented" if provenance and provenance["comparison_group"] else "unapproved",
                          coverage=[{"pathway": k, "genes": int(size),
                                     "protein_genes_observed": int(n),
                                     "mean_protein_gene_coverage": float(c.mean() / size) if common else None,
                                     "supported_cases": int(s.sum()),
                                     "supported_eligible_cases": int(s[eligible].sum())}
                                    for k, size, n, c, s in zip(ids, membership.sum(axis=1),
                                        (membership & np.isfinite(y).any(axis=0)).sum(axis=1), counts.T, supported.T)])
            studies[study] = Study(x[eligible], y[eligible], patients, report, exclusions, identities)
    if set(requested) - studies.keys():
        raise ValueError("Unknown PDC study in split request")
    return studies


def split_approval(partitions, reports, protocol, identities, *, allow_test_reference_pool=False):
    """Approve concrete case assignments, with separate evidence gates for transfer."""
    if set(partitions) != {"train", "validation", "test"}:
        raise ValueError("Split must have train, validation and test partitions")
    errors = []
    if any(not group or len(group) != len(set(group)) for group in partitions.values()):
        errors.append("empty or duplicated patient groups")
    flat = [patient for group in partitions.values() for _, patient in group]
    if len(flat) != len(set(flat)):
        errors.append("patient overlap across partitions or studies")
    records = [identities.get(study, {}).get(case) for group in partitions.values() for study, case in group]
    if any(not row or len(row) != 3 or not all(row) for row in records):
        errors.append("missing case/sample/aliquot UUID or case failed eligibility QC")
    for j, name in enumerate(("case", "sample", "aliquot")):
        ids = [row[j] for row in records if row and len(row) == 3]
        if len(ids) != len(set(ids)):
            errors.append(f"same PDC {name} UUID appears more than once")
    study_sets = {key: {study for study, _ in group} for key, group in partitions.items()}
    used = set().union(*study_sets.values())
    provenance = [reports[study]["provenance"] for study in sorted(used)]
    if any(reports[study]["state"] != "case_qc_pass" for study in used):
        errors.append("study case QC failed")
    if any(not entry or entry.get("local_preprocessing") != "train_only_tidy"
           or not entry.get("normalization") for entry in provenance):
        errors.append("unreviewed normalization history")
    if protocol == "patient_held_out":
        if len(used) != 1:
            errors.append("patient pilot requires exactly one study")
    elif protocol in {"study_held_out", "cancer_held_out"}:
        if study_sets["test"] & (study_sets["train"] | study_sets["validation"]):
            errors.append("test study appears in development partitions")
        cancers = {key: {reports[s]["cancer"] for s in group} for key, group in study_sets.items()}
        if protocol == "cancer_held_out" and cancers["test"] & (cancers["train"] | cancers["validation"]):
            errors.append("test cancer appears in development partitions")
        groups = {entry.get("comparison_group") if entry else None for entry in provenance}
        if len(groups) != 1 or None in groups or any(
            not reports[s]["provenance"]
            or not reports[s]["provenance"].get("quantitation_scale_evidence")
            or reports[s]["provenance"].get("protein_sha256") != reports[s].get("protein", {}).get("sha256")
            for s in used
        ):
            errors.append("no approved shared inductive quantitation and normalization scale")
        if any(not entry or not entry.get("cross_study_identity_evidence") for entry in provenance):
            errors.append("cross-study canonical identity evidence missing")
    else:
        errors.append("unknown split protocol")
    pool_sources = {entry.get("reference_pool_source_study") for entry in provenance if entry}
    test_reference_exposure = bool(pool_sources & study_sets["test"])
    if protocol != "patient_held_out" and test_reference_exposure and not allow_test_reference_pool:
        errors.append("test study contributed to reference pool; requires supplementary scope")
    return {"split_approved": not errors, "scope": protocol, "reasons": errors,
            "reference_pool_uses_test_study_material": test_reference_exposure,
            "interpretation": ("within-study patient holdout" if protocol == "patient_held_out"
                               else "reference-exposed supplementary evaluation" if test_reference_exposure
                               else "shared-reference held-out evaluation")}
