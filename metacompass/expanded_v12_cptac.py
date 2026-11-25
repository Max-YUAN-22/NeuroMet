"""Audit CPTAC AML RNA-to-metabolism joins using the paper's physical specimens."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import os
from pathlib import Path
import re
import subprocess
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
from openpyxl import load_workbook

from data_pipeline.download import file_digest
from metacompass.expanded_cptac import (CATALOG, FILE_COUNT, FILES, GDC, GDC_FIELDS, GDC_TERMS, PDC_TERMS,
                                       api_query, gdc_filters, get_json)
from metacompass.expanded_gdc import fetch
from metacompass.expanded_registry import key
from metacompass.expanded_v11_cptac import expression
from metacompass.v71_data import json_write


AML_PAPER = "https://doi.org/10.1038/s43018-026-01175-6"
AML_METHODS = "https://hdl.handle.net/2027.42/197305"
AML_WORKBOOK = ("https://media.springernature.com/full/springer-static/esm/"
                "art%3A10.1038%2Fs43018-026-01175-6/MediaObjects/43018_2026_1175_MOESM3_ESM.xlsx")
AML_WORKBOOK_SHA256 = "d527bafcf395571504e178cff2075a5b0047567f553cdd8082eec1c2d8ea4d1d"
TISSUE = {
    "Primary Blood Derived Cancer - Bone Marrow": "bone marrow",
    "Primary Blood Derived Cancer - Peripheral Blood": "peripheral blood",
}
ASSAYS = {"Table21": ("PDC000561", "HILIC", "metabolite_abundance"),
          "Table22": ("PDC000561", "RP", "metabolite_abundance"),
          "Table26": ("PDC000562", "positive", "lipid_abundance"),
          "Table27": ("PDC000562", "negative", "lipid_abundance")}


def load(path):
    return json.loads(path.read_text())


def refresh_metadata(cptac, out):
    sources = out / "source"
    sources.mkdir(parents=True, exist_ok=True)
    workbook = sources / "aml_workbook_springer.xlsx"
    if not workbook.exists():
        temp = workbook.with_suffix(".part")
        try:
            with urlopen(Request(AML_WORKBOOK, headers={"User-Agent": "Mozilla/5.0"}), timeout=120) as response:
                content = response.read(32_000_001)
            if len(content) > 32_000_000:
                raise ValueError("Unexpected AML publisher workbook length")
            temp.write_bytes(content)
            if file_digest(temp) != AML_WORKBOOK_SHA256:
                raise ValueError("The published AML supplement changed")
            temp.replace(workbook)
        finally:
            temp.unlink(missing_ok=True)
    cases = sorted({row["case_submitter_id"] for accession in ("PDC000561", "PDC000562")
                    for row in load(cptac / "api" / f"{accession}.json")["biospecimenPerStudy"]})
    case_fields = ("case_id,submitter_id,samples.sample_id,samples.submitter_id,samples.sample_type,"
                   "samples.biospecimen_anatomic_site,samples.portions.analytes.aliquots.aliquot_id,"
                   "samples.portions.analytes.aliquots.submitter_id")
    trees, files = [], []
    for start in range(0, len(cases), 35):
        batch = cases[start:start + 35]
        choice = {"op": "in", "content": {"field": "submitter_id", "value": batch}}
        project = {"op": "in", "content": {"field": "project.project_id", "value": ["CPTAC-3"]}}
        response = get_json(f"{GDC}/cases", {
            "filters": {"op": "and", "content": [choice, project]}, "fields": case_fields, "size": 100,
        })["data"]
        if response["pagination"]["total"] != len(response["hits"]):
            raise ValueError("Incomplete GDC AML case page")
        trees.extend(response["hits"])
        response = get_json(f"{GDC}/files", {
            "filters": gdc_filters(batch), "fields": GDC_FIELDS, "size": 500,
        })["data"]
        if response["pagination"]["total"] != len(response["hits"]):
            raise ValueError("Incomplete GDC AML file page")
        files.extend(response["hits"])
    json_write(sources / "gdc_aml_case_biospecimens.json", trees)
    json_write(sources / "gdc_aml_open_rna.json", files)
    json_write(sources / "gdc_release.json", get_json(f"{GDC}/status"))
    args = 'pdc_study_id: "PDC000621"'
    inventory = api_query(CATALOG.format(args=args), FILE_COUNT.format(args=args))
    categories = ("Supplementary Data", "Publication Supplementary Material", "Alternate Processing Pipeline",
                  "Processed Mass Spectra", "Other Metadata")
    inventory["non_raw_files"] = {
        group: api_query(FILES.format(args=f'{args}, data_category: "{group}", offset: 0, limit: 200'))["filesPerStudy"]
        for group in categories
    }
    json_write(sources / "stad_current_pdc.json", inventory)


def tissue_reference(book):
    reader = iter(book["Table4"].values)
    header = next(reader)
    rows = defaultdict(set)
    for values in reader:
        if values and values[0]:
            row = dict(zip(header, values, strict=False))
            if str(row["Source"]).lower() in TISSUE.values():
                rows[row["Case"]].add(row["Source"].lower())
    return rows


def assay_reference(book, studies):
    by_accession = {}
    for accession, rows in studies.items():
        by_accession[accession] = {(r["case_submitter_id"], r["sample_submitter_id"], r["aliquot_submitter_id"])
                                   for r in rows["biospecimenPerStudy"]}
    reader = iter(book["Table6"].values)
    header = next(reader)
    rows = defaultdict(dict)
    for values in reader:
        if not values or not values[0]:
            continue
        row = dict(zip(header, values, strict=False))
        case, sample, aliquot, tissue = (row[x] for x in
                                         ("CPTAC Participant ID", "Parent Sample ID(s)", "Aliquot ID", "Sample Type"))
        # This AML extract used marrow or peripheral blood. Table 6 calls the
        # latter Whole Blood. Table 4 and the exact GDC parent must corroborate it.
        tissue = {"whole blood": "peripheral blood"}.get(tissue.lower(), tissue.lower())
        if tissue not in TISSUE.values() or not isinstance(sample, str):
            continue
        for accession, valid in by_accession.items():
            if (case, sample, aliquot) in valid:
                rows[accession][aliquot] = (case, sample, tissue)
    return rows


def gdc_specimens(cases, hits, author_tissues):
    case_tree = defaultdict(set)
    names = {}
    for case in cases:
        for sample in case.get("samples", ()):
            tissue = TISSUE.get(sample.get("sample_type"))
            if not tissue:
                continue
            names[case["case_id"]] = case["submitter_id"]
            for portion in sample.get("portions", ()):
                for analyte in portion.get("analytes", ()):
                    for aliquot in analyte.get("aliquots", ()):
                        case_tree[(case["case_id"], aliquot["aliquot_id"])].add(
                            (sample["submitter_id"], sample["sample_id"], tissue))
    candidates = defaultdict(dict)
    for hit in hits:
        if hit.get("access") != "open" or hit.get("analysis", {}).get("workflow_type") != "STAR - Counts":
            continue
        for entity in hit.get("associated_entities", ()):
            if entity.get("entity_type") != "aliquot":
                continue
            linked = case_tree.get((entity["case_id"], entity["entity_id"]), set())
            if not linked:
                continue
            case = names[entity["case_id"]]
            for sample, sample_uuid, tissue in linked:
                if tissue in author_tissues[case]:
                    ident = hit["file_id"]
                    candidates[(case, sample, tissue)][ident] = {
                        "gdc_file_id": ident, "gdc_rna_url": f"{GDC}/data/{ident}",
                        "file_size": str(hit["file_size"]), "md5sum": hit["md5sum"],
                        "rna_aliquot_uuid": entity["entity_id"], "rna_parent_sample_uuid": sample_uuid,
                        "rna_aliquot": entity["entity_submitter_id"],
                        "gdc_sample_alias_count": len(linked),
                    }
    return candidates


def source_columns(header, platform, assay_metadata):
    aliases = defaultdict(list)
    for aliquot, (case, sample, source) in assay_metadata.items():
        aliases[case].append((aliquot, sample, source))
    selected = []
    for index, column in enumerate(header):
        if not isinstance(column, str):
            continue
        if platform in {"HILIC", "RP"}:
            match = re.fullmatch(r"CPTAC4_AML_(C3[LN])_(\d{5})_(\d+)_PNL\d+_M_" + platform, column)
            if match:
                aliquot = "-".join(match.groups())
                if aliquot in assay_metadata:
                    case, sample, tissue = assay_metadata[aliquot]
                    selected.append((index, column, case, sample, aliquot, tissue))
        else:
            match = re.fullmatch(r"(C3[LN])\.(\d{5})", column)
            if match:
                case = "-".join(match.groups())
                # The public lipid table is case-coded. Accept only if Table 6 and PDC
                # together identify a single experimental parent and aliquot.
                if len(aliases[case]) == 1:
                    aliquot, sample, tissue = aliases[case][0]
                    selected.append((index, column, case, sample, aliquot, tissue))
    return selected


def workbook_rows(book, sheet):
    reader = iter(book[sheet].values)
    header = next(reader)
    return header, reader


def candidates_for(book, references, candidates):
    matched = {}
    stats = {}
    by_case_tissue = {(case, tissue) for case, _, tissue in candidates}
    for sheet, (study, platform, endpoint) in ASSAYS.items():
        header, _ = workbook_rows(book, sheet)
        cols = source_columns(header, platform, references[study])
        endpoint_columns = [x for x in header if isinstance(x, str) and
                            (x.startswith("CPTAC4_AML_") if platform in {"RP", "HILIC"}
                             else re.fullmatch(r"C3[LN]\.\d{5}", x))]
        matches = []
        multiple = 0
        for index, column, case, sample, aliquot, tissue in cols:
            hits = candidates.get((case, sample, tissue), {})
            if len(hits) == 1:
                rna, = hits.values()
                matches.append({"source_index": index, "source_column": column, "case": case, "sample": sample,
                                "assay_aliquot": aliquot, "sample_source": tissue, **rna})
            elif hits:
                multiple += 1
        matched[sheet] = matches
        stats[sheet] = {"source_columns": len(endpoint_columns), "author_and_pdc_parent_columns": len(cols),
                        "same_case_and_tissue_candidates":
                            sum((case, tissue) in by_case_tissue for _, _, case, _, _, tissue in cols),
                        "exact_gdc_unique_file": len(matches), "ambiguous_gdc_multiple_files": multiple,
                        "exact_bone_marrow": sum(r["sample_source"] == "bone marrow" for r in matches),
                        "exact_peripheral_blood": sum(r["sample_source"] == "peripheral blood" for r in matches),
                        "gdc_parent_with_multiple_aliases_same_aliquot":
                            sum(r["gdc_sample_alias_count"] > 1 for r in matches)}
    return matched, stats


def fetch_assets(out, matches, workers):
    cache = out / "gdc"
    cache.mkdir(exist_ok=True)
    by_file = {row["gdc_file_id"]: row for panel in matches.values() for row in panel}

    def download(item):
        ident, row = item
        try:
            path = fetch(pd.Series(row), cache)
            return ident, {"path": str(path), "url": row["gdc_rna_url"], "md5": row["md5sum"],
                           "bytes": path.stat().st_size, "sha256": file_digest(path)}
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            return ident, {"error": str(exc), "url": row["gdc_rna_url"], "md5": row["md5sum"]}

    assets = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for ident, receipt in pool.map(download, sorted(by_file.items())):
            assets[ident] = receipt
            if len(assets) % 10 == 0:
                json_write(out / "gdc_assets.json", assets)
    json_write(out / "gdc_assets.json", assets)
    return assets


def map_aml(cptac, out):
    received = out / "source"
    workbook = received / "aml_workbook_springer.xlsx"
    if file_digest(workbook) != AML_WORKBOOK_SHA256:
        raise ValueError("The published AML supplement changed")
    studies = {accession: load(cptac / "api" / f"{accession}.json") for accession in ("PDC000561", "PDC000562")}
    book = load_workbook(workbook, read_only=True, data_only=True)
    authors = tissue_reference(book)
    references = assay_reference(book, studies)
    file_inventory = received / "gdc_aml_open_rna.json"
    if not file_inventory.exists():
        file_inventory = cptac / "api" / "gdc_files.json"
    case_inventory = received / "gdc_aml_case_biospecimens.json"
    candidates = gdc_specimens(load(case_inventory), load(file_inventory), authors)
    matched, stats = candidates_for(book, references, candidates)
    json_write(out / "aml_specimen_join.private.json", matched)
    report = {"paper": AML_PAPER, "supplement": AML_WORKBOOK, "workbook_sha256": file_digest(workbook),
              "PDC_T6_agreements": {k: len(v) for k, v in references.items()}, "assay_specimen_audit": stats,
              "case_inventory_sha256": file_digest(case_inventory),
              "gdc_rna_inventory_sha256": file_digest(file_inventory),
              "match_rule": "Exact author biological parent specimen (including source) supported by Table 6 and PDC, "
                            "same participant and RNA tissue reported by Table 4, and matching GDC file-associated "
                            "aliquot UUID reached through that specific parent sample. Unique expression file required."}
    json_write(out / "aml_specimen_summary.json", report)
    print(json.dumps(report, indent=2), flush=True)
    return book, matched


def groups_at(previous):
    with np.load(previous / "prepared" / "split.npz", allow_pickle=False) as file:
        all_donors = set(file["donor"].tolist())
        held = set(file["donor"][file["held"]].tolist())
    with (previous / "registry" / "protected_donors.csv").open(newline="") as stream:
        held.update(row["donor_sha256"] for row in csv.DictReader(stream))
    return all_donors, held


def author_panel(book, sheet, records, lipid):
    header, reader = workbook_rows(book, sheet)
    annotations, profile_values = [], []
    for index, row in enumerate(reader, start=2):
        feature_column = 1 if lipid else 0
        if len(row) <= feature_column or not row[feature_column]:
            continue
        names = (("Lipid", "Alignment ID", "Average Rt(min)", "Average Mz",
                  "Adduct type", "Formula", "Ontology", "mode") if lipid else
                 ("Metabolite", "mz", "Rt.min", "Tags", "KEGG.ID..If.applicable.", "Formula"))
        description = {name: row[col] for name in names if (col := header.index(name)) < len(row)}
        annotations.append({"target_id": f"{sheet}:{index}", "source_row": index, **description})
        values = []
        for record in records:
            col = record["source_index"]
            value = row[col] if col < len(row) else None
            if value in (None, "", "NA", "N/A", "#N/A"):
                values.append(np.nan)
            else:
                value = float(value)
                if not np.isfinite(value) or (lipid and value < 0):
                    raise ValueError(f"Unexpected assay value in {sheet} row {index}")
                # The raw lipid tables export zero alongside positive intensity.
                # Treat zero as unavailable rather than a measured abundance.
                values.append(np.nan if lipid and value == 0 else value)
        profile_values.append(values)
    return pd.DataFrame(annotations), np.asarray(profile_values, dtype=np.float32).T


def corroborated_lipid(cptac, book, sheet, records, annotations, abundance):
    path = cptac / "downloads" / "PDC000562" / "cptac.lipidomics.table.csv"
    receipt, = (row for row in load(cptac / "pdc_downloads.json")
                if row["pdc_study_id"] == "PDC000562" and row["file_name"] == path.name)
    if file_digest(path) != receipt["sha256"]:
        raise ValueError("Changed PDC lipid discovery matrix")
    pdc = pd.read_csv(path, index_col=0)
    if not pdc.columns.is_unique:
        raise ValueError("Duplicate PDC lipid sample aliases")
    names = annotations["Lipid"]
    eligible = names.isin(pdc.index) & ~names.duplicated(keep=False)
    eligible &= ~names.isin(pdc.index[pdc.index.duplicated(keep=False)])
    other_sheet = {"Table26": "Table27", "Table27": "Table26"}[sheet]
    _, other_rows = workbook_rows(book, other_sheet)
    other_names = {row[1] for row in other_rows if len(row) > 1 and row[1]}
    eligible &= ~names.isin(other_names)
    header, _ = workbook_rows(book, sheet)
    columns = pd.Index(header)
    shared = [case for case in pdc if case in columns]
    source_columns = [{"source_index": columns.get_loc(case)} for case in shared]
    _, source = author_panel(book, sheet, source_columns, True)
    original = np.isfinite(source[:, eligible])
    corrected = np.isfinite(pdc.loc[names[eligible], shared].to_numpy(dtype=float).T)
    if np.any(~original & corrected):
        raise ValueError("A PDC-corrected finite entry matches a missing or zero original intensity")
    use_columns = [row["source_column"] for row in records]
    observed = np.isfinite(pdc.loc[names[eligible], use_columns].to_numpy(dtype=float).T)
    retained = abundance[:, eligible]
    retained[~observed] = np.nan
    data = {
        "PDC_corrected_csv_sha256": receipt["sha256"], "PDC_corrected_file_id": receipt["file_id"],
        "source_name_crosscheck_cases": len(shared), "source_name_crosscheck_features": int(eligible.sum()),
        "original_missing_to_corrected_finite": 0,
        "original_finite_to_corrected_missing": int((original & ~corrected).sum()),
        "author_methods": AML_METHODS,
        "author_methods_locator": "Section 2.4.11. Manual spectral/peak-shape validation and signal-to-noise and blank cutoffs.",
        "paired_cells_excluded_by_PDC_mask": int((np.isfinite(abundance[:, eligible]) & ~observed).sum()),
    }
    return annotations.loc[eligible].reset_index(drop=True), retained, data


def stage(cptac, out, book, matched, previous):
    join_summary = load(out / "aml_specimen_summary.json")
    assets = load(out / "gdc_assets.json")
    vocab = previous / "registry" / "bulkformer_genes.csv"
    genes = pd.read_csv(vocab, dtype=str).ensembl_gene.to_numpy(str)
    if len(genes) != 19_973 or len(set(genes)) != len(genes):
        raise ValueError("Unexpected BulkFormer Latest vocabulary")
    transcriptomes = expression(assets, genes)
    prior, protected = groups_at(previous)
    result = {"verified_RNA_assets": len(transcriptomes), "panels": {}}
    for sheet, (accession, platform, endpoint) in ASSAYS.items():
        verified = [row for row in matched[sheet] if row["gdc_file_id"] in transcriptomes]
        donor_key = lambda row: key("tumor/" + row["case"])
        records = [row for row in verified if donor_key(row) not in protected]
        if not records:
            continue
        profiles = np.asarray(["GDC:" + row["gdc_file_id"] for row in records])
        donors = np.asarray(["tumor/" + row["case"] for row in records])
        rna = np.stack([transcriptomes[row["gdc_file_id"]] for row in records])
        if len(set(profiles)) != len(records) or len(set(donors)) != len(records):
            raise ValueError("The packet must contain one clear profile per AML participant")
        lipid = endpoint == "lipid_abundance"
        path = out / "review"
        path.mkdir(exist_ok=True)
        annotations, abundance = author_panel(book, sheet, records, lipid)
        selected = np.isfinite(abundance).any(axis=0)
        features = annotations.loc[selected, "target_id"].to_numpy(str)
        values = abundance[:, selected]
        output = path / f"{accession}_{platform}_author.npz"
        np.savez_compressed(output, profiles=profiles, donors=donors, features=features, targets=values,
                            rna=rna, genes=genes, label_mask=np.isfinite(values), rna_mask=np.isfinite(rna))
        annotation_path = output.with_suffix(".features.tsv")
        annotations.loc[selected].to_csv(annotation_path, sep="\t", index=False)
        status = {
            "accession": accession, "role": "review", "task": "abundance",
            "endpoint": endpoint, "platform": platform, "stage": "A4",
            "profile_count": len(records), "donor_count": len(set(donors)),
            "donors_overlapping_v11": sum(donor_key(row) in prior for row in records),
            "excluded_protected": len(verified) - len(records),
            "source_uses_mass_spectrometry": True, "imputation": "source_method_review",
            "rna_unit": "TPM", "rna_coverage_min": int(np.isfinite(rna).sum(1).min()),
            "observed_entries": int(np.isfinite(values).sum()), "feature_count": len(features),
            "packet": str(output), "packet_sha256": file_digest(output),
            "feature_metadata_sha256": file_digest(annotation_path),
            "identity_evidence": join_summary["match_rule"],
            "license_evidence": {"publisher_CC_BY_4_0": AML_PAPER, "publisher_supplement": AML_WORKBOOK,
                                 "PDC_study_terms": PDC_TERMS, "GDC_open_terms": GDC_TERMS},
            "assay_unit": ("author LC-MS relative intensity in original linear scale" if lipid
                           else "author transformed LC-MS relative abundance"),
            "source": {"workbook_sha256": join_summary["workbook_sha256"], "sheet": sheet,
                       "PDC_study": f"https://pdc.cancer.gov/pdc/study/{accession}"},
            "missing_policy": ("mask zero and explicit missing values; retain published positive intensities"
                               if lipid else "preserve explicit missing values and original transformed scale"),
        }
        status["blocker"] = (
            "Review packet retains the full source lipid feature axis. A separate fit candidate uses PDC corroboration."
            if lipid else
            "Exact aliquots are known. The author pipeline uses cohort-level correction and KNN for derived analyses. "
            "The explicit blanks in this table were retained, but the separate normalization and gap-fill lineage "
            "of its nonmissing cells was not established."
        )
        json_write(output.with_suffix(".json"), status)
        if lipid:
            fit_annot, fit_y, corroboration = corroborated_lipid(cptac, book, sheet, records, annotations, abundance)
            retained = np.isfinite(fit_y).any(0)
            fit_features = fit_annot.loc[retained, "target_id"].to_numpy(str)
            fit_y = fit_y[:, retained]
            fit_path = out / "packets"
            fit_path.mkdir(exist_ok=True)
            fit_file = fit_path / f"{accession}_{platform}_native_lipid.npz"
            np.savez_compressed(fit_file, profiles=profiles, donors=donors, features=fit_features, targets=fit_y,
                                rna=rna, genes=genes, label_mask=np.isfinite(fit_y), rna_mask=np.isfinite(rna))
            fit_meta = fit_file.with_suffix(".features.tsv")
            fit_annot.loc[retained].to_csv(fit_meta, sep="\t", index=False)
            fit = {k: v for k, v in status.items() if k != "blocker"}
            fit.update(stage="A5", role="fit", tier="A", measured=True, imputation="none",
                       feature_count=len(fit_features), observed_entries=int(np.isfinite(fit_y).sum()),
                       packet=str(fit_file), packet_sha256=file_digest(fit_file),
                       feature_metadata_sha256=file_digest(fit_meta), corroboration=corroboration,
                       missing_policy="Positive linear author intensity with an observed PDC counterpart. "
                                      "Explicit blanks, zeros and absent or ambiguous PDC observations are masked. "
                                      "PDC corrected numerical values are excluded from training labels.")
            json_write(fit_file.with_suffix(".json"), fit)
            status["fit_packet"] = fit
        result["panels"][sheet] = status
    json_write(out / "aml_quantification_receipt.json", result)
    print({s: (r["profile_count"], r["feature_count"], r["observed_entries"], r["role"])
           for s, r in result["panels"].items()})
    return result


def compare_previous(cptac, out, previous_cptac):
    v11 = load(previous_cptac / "clinical_receipt.json")
    source = out / "source"
    pdc = load(source / "stad_current_pdc.json")
    linked = load(cptac / "linked_gc_downloads.json")["metabolite"]
    if file_digest(Path(linked["path"])) != linked["sha256"]:
        raise ValueError("Changed LinkedOmics STAD source")
    for claim in (v11["PDC000621"]["metabolite_review_packet"],
                  *v11["PDC000544"]["metabolite_packets"].values()):
        if file_digest(Path(claim["packet"])) != claim["packet_sha256"]:
            raise ValueError("Changed v1.1 CPTAC packet")
    audit = {
        "STAD": {
            **v11["PDC000621"]["metabolite_review_packet"],
            "source": linked,
            "PDC_current_version": pdc["studyCatalog"],
            "PDC_file_categories": pdc["filesCountPerStudy"],
            "PDC_no_licence_matched_quantification": (
                "Current PDC file manifest has raw spectra, supporting publication tables and README. "
                "It identifies no processed per-specimen metabolite intensity matrix."
            ),
            "landing_page": "https://www.linkedomics.org/data_download/CPTAC-GC/",
            "permission_listing": "https://linkedomics.org/login.php",
            "permission_scope": (
                "The portal lists Permission=Y and offers the download. "
                "The page contains no licence text specifying downstream training or derivative reuse."
            ),
            "paper": "https://doi.org/10.1016/j.xcrm.2026.102756",
            "paper_licence": "CC-BY-NC-ND-4.0 for the article. The data statement points to a separate LinkedOmics deposit.",
            "PDC_terms": PDC_TERMS,
            "admission": "review",
        },
        "non_ccRCC": {
            **v11["PDC000544"]["metabolite_packets"]["fit"],
            "admission": "carried_forward_from_v1.1",
            "reason": "The native PDC peak-area packet already contains the passing, disjoint specimen set.",
            "withheld": v11["PDC000544"]["metabolite_packets"]["legacy_evaluation"],
        },
    }
    json_write(out / "stad_and_renal_receipt.json", audit)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cptac", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--refresh-metadata", action="store_true")
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--previous-cptac", type=Path)
    parser.add_argument("--workers", type=int, default=9)
    args = parser.parse_args()
    os.umask(0o077)
    if args.refresh_metadata:
        refresh_metadata(args.cptac, args.out)
    book, matched = map_aml(args.cptac, args.out)
    try:
        if args.download:
            assets = fetch_assets(args.out, matched, args.workers)
            print("Verified GDC RNA files", sum("error" not in x for x in assets.values()), "of", len(assets))
        if args.previous:
            stage(args.cptac, args.out, book, matched, args.previous)
    finally:
        book.close()
    if args.previous_cptac:
        compare_previous(args.cptac, args.out, args.previous_cptac)


if __name__ == "__main__":
    main()
