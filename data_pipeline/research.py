"""Audited CPTAC pairs and TCGA tumor RNA for the research model."""

import gzip
import json
import re
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from data_pipeline.download import file_digest
from data_pipeline.stage_b import load_studies, read_matrix
from data_pipeline.verify import unique

TCGA = re.compile(r"^(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})(?:-|$)", re.I)


def patient_id(sample):
    match = TCGA.match(sample)
    return match[1].upper() if match else sample


def registry_at(root):
    path = root / "configs" / "research_registry.json"
    return json.loads(path.read_text()), file_digest(path)


def study_eligible(root, cache):
    config = root / "configs"
    return load_studies(cache, config / "metabolic_pathways.json", config / "protein_studies.json",
                        json.loads((config / "stage_b.json").read_text()))


def read_pairs(cache, studies, genes, rna_only=()):
    pairs = {}
    with ZipFile(cache / "Transcriptome.zip") as rna, ZipFile(cache / "Proteome.zip") as protein:
        for name, study in studies.items():
            if not study.patients:
                continue
            r, _ = read_matrix(rna, study.report["rna"]["source_member"], protein=False)
            p = None
            if name not in rna_only:
                p, _ = read_matrix(protein, study.report["protein"]["source_member"], protein=True)
                p = p.reindex(index=genes, columns=study.patients).T.to_numpy(np.float32)
            pairs[name] = (
                r.reindex(index=genes, columns=study.patients).T.to_numpy(np.float32),
                p,
            )
    return pairs


def read_tcga(path: Path, registry, excluded):
    genes = registry["genes"]
    ens = {registry["ensembl"][gene]: i for i, gene in enumerate(genes)}
    selected = {}
    duplicate_tumors = 0
    overlapping_cases = set()
    with gzip.open(path, "rt") as handle:
        header = handle.readline().rstrip("\r\n").split("\t")
        unique(header[1:], "Xena samples")
        for index, sample in enumerate(header[1:]):
            case = patient_id(sample)
            # TCGA sample type 01 is primary solid tumor. Retain one deterministic aliquot.
            if not TCGA.match(sample) or sample[13:15] != "01":
                continue
            if case in excluded:
                overlapping_cases.add(case)
                continue
            if case in selected:
                duplicate_tumors += 1
                if selected[case][0] <= sample:
                    continue
            selected[case] = sample, index
        cases = sorted(selected)
        columns = np.array([selected[case][1] for case in cases])
        if not len(columns):
            raise ValueError("No eligible primary TCGA tumors")
        result = np.full((len(cases), len(genes)), np.nan, dtype=np.float32)
        seen = set()
        for line in handle:
            ensembl, values = line.rstrip("\r\n").split("\t", 1)
            j = ens.get(ensembl.split(".", 1)[0])
            if j is None:
                continue
            if j in seen:
                raise ValueError(f"Duplicate TCGA target Ensembl identifier: {ensembl}")
            seen.add(j)
            values = np.fromstring(values, sep="\t", dtype=np.float32)
            if len(values) != len(header) - 1:
                raise ValueError("Nonrectangular Xena expression table")
            # Xena Toil stores log2(TPM + 0.001). Small negative TPM roundoff can occur at zero.
            linear = np.exp2(values[columns]) - .001
            if not np.isfinite(linear).all() or linear.min() < -1e-5:
                raise ValueError("Unexpected scale or nonfinite Xena expression values")
            result[:, j] = np.maximum(linear, 0)
    if len(seen) / len(genes) < .85:
        raise ValueError("Insufficient reviewed gene mapping for TCGA")
    return result, cases, {"total_source_columns": len(header) - 1, "selected_cases": len(cases),
                            "same_case_primary_columns_removed": duplicate_tumors, "features_mapped": len(seen),
                            "shared_cptac_cases_excluded": len(overlapping_cases),
                            "sha256": file_digest(path)}


def assemble_rna(cache, studies, registry, tcga_path, heldout_studies):
    heldout_studies = set(heldout_studies)
    if heldout_studies - studies.keys():
        raise ValueError("Unknown CPTAC holdout study")
    held_cases = {patient_id(p) for name in heldout_studies for p in studies[name].patients}
    held_uuids = {record[0] for name in heldout_studies for record in studies[name].identities.values()}
    # CPTAC has paired assay context. Keep its unique tumor when both releases represent one TCGA case.
    x_parts, ids, domains = [], [], []
    seen_cases, seen_uuids = set(held_cases), set(held_uuids)
    duplicate_cptac = 0
    tcga_cptac = set()
    with ZipFile(cache / "Transcriptome.zip") as archive:
        for name, study in sorted(studies.items()):
            if name in heldout_studies or not study.patients:
                continue
            frame, _ = read_matrix(archive, study.report["rna"]["source_member"], protein=False)
            keep = []
            for sample in study.patients:
                case, uuid = patient_id(sample), study.identities[sample][0]
                if case in seen_cases or uuid in seen_uuids:
                    duplicate_cptac += 1
                    continue
                seen_cases.add(case)
                seen_uuids.add(uuid)
                if TCGA.match(case):
                    tcga_cptac.add(case)
                keep.append(sample)
            x_parts.append(frame.reindex(index=registry["genes"], columns=keep).T.to_numpy(np.float32))
            ids.extend(patient_id(p) for p in keep)
            domains.extend([name] * len(keep))
    tcga_report = None
    if tcga_path is not None:
        x, cases, tcga_report = read_tcga(tcga_path, registry, seen_cases)
        x_parts.append(x)
        ids.extend(cases)
        domains.extend(["TCGA-Toil"] * len(cases))
    if not x_parts:
        raise ValueError("No eligible RNA in the selected release")
    unique(ids, "metabolic pretraining patients")
    expression = np.concatenate(x_parts)
    eligible = np.isfinite(expression).mean(axis=1) >= .85
    eligible_ids = np.asarray(ids)[eligible]
    eligible_domains = np.asarray(domains)[eligible]
    report = {"counts": dict(Counter(eligible_domains.tolist())), "tcga": tcga_report,
              "cptac_duplicates_removed": duplicate_cptac, "cptac_tcga_id_candidates_removed_from_xena": len(tcga_cptac),
              "rna_coverage_exclusions": int((~eligible).sum()), "heldout_cptac_studies": sorted(heldout_studies),
              "cptac_rna_members": {str(name): studies[name].report["rna"]["sha256"] for name in sorted(set(eligible_domains))
                                     if name != "TCGA-Toil"}}
    return expression[eligible], eligible_ids, eligible_domains, report
