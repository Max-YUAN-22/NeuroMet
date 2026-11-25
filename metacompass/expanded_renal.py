"""Audit public UnitedMet and CAMP pairs and stage historical matrices for local reuse."""

import argparse
import csv
import hashlib
import json
import re
import tempfile
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from data_pipeline.metabolic_v3_extensions import release_members
from metacompass.unitedmet_reference import AUTHOR_REVISION, MET_FILES, STUDIES


CPTAC = re.compile(r"^(C3[LN]-\d{5})-([TA])$")
TCGA = re.compile(r"^(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})-[A-Z0-9]+(?:-.*)?$")
LOCAL_CAMP = ("BRCA1", "DLBCL", "ICC", "PRAD")
EXTERNAL_CAMP = ("BRCA2", "COAD", "GBM", "HCC", "HurthleCC", "OV", "PDAC", "ccRCC1")
UPSTREAM_PROCESSED = ("GBM", "HCC", "ICC", "OV")
CAMP_RNA_DUPLICATES = ("ccRCC2", "ccRCC3", "ccRCC4")
PAPERS = {
    "UnitedMet": "https://doi.org/10.1038/s43018-025-00943-0",
    "CAMP": "https://doi.org/10.1038/s42255-023-00817-8",
}
COEVO_BOOK = "Metabolomics and Sample Information Data.xlsx"
CAMP_ARCHIVE = "pancancer_metabolomics_v.0.3.4.tar.gz"
CAMP_TUTORIAL = "supplementary_dataset_v0.3.4.zip"
ZENODO_VERSIONS = {11286535: "v1", 8071888: "v6"}
UNITEDMET_MAPPING_SHA256 = "89d332e20d85b266b1d7a9c0170de1b2015ceb349a911d961b1a603425662b4c"


def digest(path, algorithm="sha256"):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def text_values(values):
    return np.asarray(list(values), dtype=str)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def release_receipts(metadata, local_paths, required):
    receipts = {}
    for item in metadata["files"]:
        name = item["key"]
        path = local_paths.get(name)
        expected_md5 = item["checksum"].removeprefix("md5:")
        if path and (path.stat().st_size != item["size"] or digest(path, "md5") != expected_md5):
            raise ValueError(f"Zenodo source checksum mismatch for {path}")
        receipts[name] = {
            "accession": metadata["doi"],
            "release": metadata["metadata"].get("version") or ZENODO_VERSIONS[metadata["id"]],
            "license": metadata["metadata"]["license"]["id"],
            "url": item["links"]["self"],
            "bytes": item["size"], "md5": expected_md5,
            "sha256": digest(path) if path else None,
            "local_path": str(path.resolve()) if path else None,
            "status": "verified_local" if path else "unneeded_auxiliary_release_file",
        }
    if not all(receipts[file]["local_path"] for file in required):
        raise ValueError("Required release sources are missing")
    return receipts


def matrix_csv(path, columns_are_specimens):
    # Read original labels before pandas disambiguates duplicate column names.
    with path.open(newline="") as stream:
        header = next(csv.reader(stream))[1:]
    data = pd.read_csv(path, index_col=0, dtype={0: str})
    data.columns = header
    data.index = data.index.map(str)
    data = data.T if columns_are_specimens else data
    if not data.index.is_unique:
        raise ValueError(f"Duplicate specimen IDs in {path}")
    return data


def camp_sheet(book, sheet, ids):
    # pandas normally appends '.1' to duplicate analyte labels at read time.
    frame = book.parse(sheet, header=None, dtype=object)
    header = frame.iloc[0, 1:].map(str)
    data = frame.iloc[1:, 1:].copy()
    data.columns = header
    data.index = frame.iloc[1:, 0].map(str)
    rows, cols = len(set(data.index) & ids), len(set(data.columns) & ids)
    if rows == cols:
        raise ValueError(f"Ambiguous sample orientation: {book.io} {sheet}")
    data = data if rows > cols else data.T
    if not data.index.is_unique:
        raise ValueError(f"Duplicate specimen IDs in {book.io} {sheet}")
    return data


def get_renal_donors(path):
    sheet = pd.read_excel(path, sheet_name="Multiregion Patients Sampling", dtype=str).fillna("")
    sheet["MetabID"] = sheet["Metabolomics ID"].str.replace(r"^MSKC\.", "MSKC-", regex=True)
    return sheet.set_index("MetabID", verify_integrity=True)


def get_cptac_cases(path):
    response = json.loads(path.read_text())["data"]
    hits = response["hits"]
    if len(hits) != response["pagination"]["total"]:
        raise ValueError("Incomplete GDC case inventory")
    return pd.DataFrame(hits).set_index("submitter_id", verify_integrity=True)


def assign_renal_donor(rows, coevo, cptac):
    rows = rows.join(coevo[["Patient", "RNA ID", "Tumor or Normal"]], on="MetabID")
    rows = rows.rename(columns={"Patient": "reported_donor", "RNA ID": "secondary_rna_id"})
    rows["donor"], rows["donor_evidence"], rows["case_uuid"] = "", "", ""
    cptac_id = rows.RNAID.str.extract(CPTAC)
    cptac_rows = cptac_id[0].notna()
    cases = cptac_id.loc[cptac_rows, 0]
    if not cptac.loc[cases, "primary_site"].eq("Kidney").all():
        raise ValueError("Unexpected site for UnitedMet CPTAC participants")
    if not rows.loc[cptac_rows, "RNAID"].eq(rows.loc[cptac_rows, "MetabID"]).all():
        raise ValueError("CPTAC identity namespaces disagree")
    if not cptac_id.loc[cptac_rows, 1].map({"T": "Tumor", "A": "Normal"}).eq(rows.loc[cptac_rows, "TN"]).all():
        raise ValueError("CPTAC tissue suffix differs from mapping")
    rows.loc[cptac_rows, "donor"] = "tumor/" + cases
    rows.loc[cptac_rows, "donor_evidence"] = "GDC CPTAC case prefix verified"
    rows.loc[cptac_rows, "case_uuid"] = cases.map(cptac.case_id)
    linked = rows.reported_donor.notna()
    concordant = linked & rows.RNAID.eq(rows.secondary_rna_id) & rows.TN.str.upper().eq(rows["Tumor or Normal"])
    rows.loc[concordant, "donor"] = "tumor/MSKCC-" + rows.loc[concordant, "reported_donor"]
    rows.loc[concordant, "donor_evidence"] = "Author workbook agrees on RNA, metabolite and tissue"
    rows.loc[linked & ~concordant, "donor_evidence"] = "Author crosswalk conflict; paired row quarantined"
    rows.loc[~linked & ~cptac_rows, "donor_evidence"] = "Specimen IDs only"
    return rows.drop(columns="Tumor or Normal").fillna("")


def assign_camp_donor(study, rows, renal, cptac, gbm):
    rows = rows.copy()
    rows["donor"], rows["donor_evidence"], rows["case_uuid"] = "", "Specimen IDs only", ""
    rows["secondary_rna_id"], rows["reported_donor"] = "", ""
    if study in CAMP_RNA_DUPLICATES:
        cols = ["donor", "donor_evidence", "case_uuid", "secondary_rna_id", "reported_donor"]
        crosswalk = renal.set_index(["RNAID", "MetabID"], verify_integrity=True)
        rows = rows.drop(columns=cols).join(crosswalk[cols], on=["RNAID", "MetabID"], validate="one_to_one")
    elif study == "BRCA2":
        barcodes = rows.RNAID.str.upper().str.replace(".", "-", regex=False).str.extract(TCGA)[0]
        rows["donor"] = ("tumor/" + barcodes).fillna("")
        rows.loc[barcodes.notna(), "donor_evidence"] = "GDC TCGA participant barcode"
    elif study == "COAD":
        sites = rows.MetabID.str.extract(r"^(\d+)([NT])$")
        matches = sites[1].map({"T": "Tumor", "N": "Normal"}).eq(rows.TN)
        rows.loc[matches, "donor"] = "tumor/GSE89076-" + sites.loc[matches, 0]
        rows.loc[matches, "donor_evidence"] = "Paired T/N patient numbers in GEO GSE89076"
    elif study == "GBM":
        case = rows.RNAID.map(gbm.PATIENT_ID)
        evidence = rows.MetabID.eq(case) & case.map(cptac.primary_site).eq("Brain")
        rows.loc[evidence, "donor"] = "tumor/" + case[evidence]
        rows.loc[evidence, "case_uuid"] = case[evidence].map(cptac.case_id)
        rows.loc[evidence, "donor_evidence"] = "cBioPortal patient ID and GDC brain case agree"
    return rows


def select_pairs(rows, rna, targets):
    paired = rows[rows.RNAID.isin(rna.index) & rows.MetabID.isin(targets.index)].copy()
    if not paired.RNAID.is_unique or not paired.MetabID.is_unique:
        raise ValueError("Pair mapping is not one-to-one")
    return paired


def drop_duplicate_features(frame):
    names = frame.columns.map(str)
    duplicates = names[names.duplicated(keep=False)].unique().tolist()
    frame = frame.loc[:, ~names.duplicated(keep=False)]
    return frame, duplicates


def finite_values(frame):
    values = frame.to_numpy(dtype=np.float32)
    if np.isinf(values).any():
        raise ValueError("An input contains infinite values")
    return values


def assess_imputation(book, pairs, targets):
    counts = {}
    for name, rows in pairs.groupby("MetabFile_sheet"):
        analyzed = camp_sheet(book, name, set(rows.MetabID))
        common = targets.columns.intersection(analyzed.columns)
        before = finite_values(targets.loc[rows.MetabID, common])
        after = finite_values(analyzed.loc[rows.MetabID, common])
        both = np.isfinite(before) & np.isfinite(after)
        counts[name] = {
            "pairs": len(rows), "shared_analytes": len(common),
            "missing_filled_in_author_analysis": int((np.isnan(before) & np.isfinite(after)).sum()),
            "finite_values_changed": int((both & (before != after)).sum()),
        }
    return counts


def study_status(source, study):
    if source == "UnitedMet":
        return "historical_benchmark_no_fit"
    if study in CAMP_RNA_DUPLICATES:
        return "duplicate_use_unitedmet"
    if study in EXTERNAL_CAMP:
        return "legacy_external_no_fit"
    if study in LOCAL_CAMP:
        return "legacy_development_preserve_inherited_split"
    raise ValueError(f"Unrecognized CAMP study {study}")


def stage(output, study, source, rows, rna, targets, info):
    export = output / "historical"
    export.mkdir(exist_ok=True)
    rna, rna_duplicates = drop_duplicate_features(rna)
    targets, target_duplicates = drop_duplicate_features(targets)
    x = finite_values(rna.loc[rows.RNAID])
    data = finite_values(targets.loc[rows.MetabID])
    observed = np.isfinite(data)
    direct = observed.copy()
    if source == "CAMP" and study in UPSTREAM_PROCESSED:
        direct[:] = False
    conflict = rows.donor_evidence.str.startswith("Author crosswalk conflict")
    direct[conflict.to_numpy()] = False

    path = export / f"{source.lower()}_{study}.local.npz"
    np.savez_compressed(path, rna=x, genes=text_values(rna.columns), profiles=text_values(rows.RNAID),
                        donors=text_values(rows.donor), targets=np.where(direct, data, np.nan),
                        features=text_values(targets.columns), measured=direct, source_values=data,
                        source_finite=observed, metabolite_specimens=text_values(rows.MetabID),
                        tissues=text_values(rows.TN), training_eligible=np.zeros(len(rows), dtype=bool))
    donors = rows[rows.donor.ne("")]
    by_donor = donors.groupby("donor").TN.agg(["size", "nunique"])
    return {
        "source": source, "study": study, "status": study_status(source, study),
        "admit_to_expanded_fit": False, "incremental_pairs": 0, "source_paper": PAPERS[source],
        "rna_rows": len(rna), "metabolite_rows": len(targets), "paired": len(rows),
        "tumors": int(rows.TN.eq("Tumor").sum()), "normals": int(rows.TN.eq("Normal").sum()),
        "donor_linked_pairs": len(donors), "unique_resolved_donors": len(by_donor),
        "quarantined_conflicting_specimens": int(conflict.sum()),
        "donors_with_multiple_specimens": int(by_donor["size"].gt(1).sum()),
        "donors_with_tumor_and_normal": int(by_donor["nunique"].gt(1).sum()),
        "rna_genes": x.shape[1], "rna_gene_id_kind": "author_gene_symbols_as_released",
        "metabolite_features": data.shape[1], "finite_cells_in_release": int(observed.sum()),
        "missing_cells_in_release": int((~observed).sum()),
        "direct_cells_allowed": int(direct.sum()), "true_label_type": "metabolite_abundance",
        "excluded_duplicate_genes": rna_duplicates, "excluded_duplicate_metabolite_labels": target_duplicates,
        "historical_array": str(path.relative_to(output)), "historical_array_sha256": digest(path),
        **info,
    }


def membership_rows(root, workspace):
    donor_by_fold = {}
    for prepared in sorted((workspace / "artifacts/v71").glob("prepared*/split.npz")):
        with np.load(prepared, allow_pickle=False) as split:
            reserved_path = prepared.with_name("PDC000180__transfer.npz")
            with np.load(reserved_path, allow_pickle=False) as reserve:
                donor_by_fold[prepared.parent.name + "_protein_transfer"] = set(split["donor"][reserve["rows"]])
            for name, mask in (("outer_development", split["held"]), ("fitting", ~split["held"])):
                donor_by_fold[f"{prepared.parent.name}_{name}"] = set(split["donor"][mask])
            for pack in sorted(prepared.parent.glob("PDC*__protein.npz")):
                with np.load(pack, allow_pickle=False) as panel:
                    donor_by_fold[f"{prepared.parent.name}_{pack.stem}"] = set(split["donor"][panel["rows"]])
    legacy_path = root / "artifacts/metabolic-v3-training/corpus/rna_split.local.csv"
    if not donor_by_fold:
        raise ValueError("No prepared donor splits were available")
    legacy = pd.read_csv(legacy_path, dtype=str)
    return donor_by_fold, {
        f"{study}/{subset}": set(group.case)
        for (study, subset), group in legacy.groupby(["study", "subset"])
    }


def cptac_panel_overlap(rows, root, workspace):
    """Compare legacy matrix axes and current PDC case/tissue records independently."""
    report = {}
    with ZipFile(root / "data/raw/Transcriptome.zip") as rna, ZipFile(root / "data/raw/Proteome.zip") as protein:
        for study in ("CPTAC", "CPTAC_val", "GBM"):
            candidates = rows[rows.study.eq(study) & rows.donor.ne("")]
            patients = set(candidates.donor.str.removeprefix("tumor/"))
            matrices = {}
            for archive in (rna, protein):
                for member in archive.namelist():
                    if not member.endswith("_tumor_tidy.csv"):
                        continue
                    with archive.open(member) as stream:
                        headers = set(next(csv.reader([stream.readline().decode("utf-8-sig")]))[1:])
                    common = headers & patients
                    if common:
                        matrices[member] = len(common)
            report[study] = {"existing_local_matrix_case_matches": matrices}
    for cohort, pdc_id in (("CPTAC", "PDC000534"), ("CPTAC_val", "PDC000535")):
        path = workspace / f"artifacts/expanded-corpus-v1/cptac/api/{pdc_id}.json"
        report[cohort]["pdc_study_id"] = pdc_id
        if not path.is_file():
            report[cohort]["pdc_biospecimen_match_status"] = "PDC API receipt unavailable"
            continue
        evidence = pd.DataFrame(json.loads(path.read_text())["biospecimenPerStudy"])
        evidence["TN"] = evidence.sample_type.map({"Primary Tumor": "Tumor", "Solid Tissue Normal": "Normal"})
        specimens = rows[rows.study.eq(cohort)].assign(case_submitter_id=lambda r: r.donor.str.removeprefix("tumor/"))
        linked = specimens.merge(evidence, on=["case_submitter_id", "TN"])
        report[cohort].update({
            "pdc_biospecimen_match_status": "case submitter ID and tissue type",
            "pdc_biospecimen_matching_pairs": linked.MetabID.nunique(),
            "pdc_biospecimen_matching_donors": linked.case_submitter_id.nunique(),
            "pdc_receipt_sha256": digest(path),
        })
    return report


def apply_overlap(rows, existing, groups, legacy, fuscc):
    result = rows.copy()
    result["v3_assay_duplicate"] = False
    result["existing_donor_folds"] = ""
    result["existing_rna_cohorts"] = ""
    result["fuscc_exact_accession_overlap"] = False
    for i, row in result.iterrows():
        source, study = row.source, row.study
        previous = existing[source, study]
        if row.RNAID in previous.index:
            record = previous.loc[row.RNAID]
            if isinstance(record, pd.DataFrame) or record.MetabID != row.MetabID:
                raise ValueError("Historical RNA registry disagrees with source crosswalk")
            result.at[i, "v3_assay_duplicate"] = True
        donor = row.donor
        tokens = {row.RNAID, row.MetabID, row.case_uuid, donor.removeprefix("tumor/")} - {""}
        historical_id = previous.loc[row.RNAID, "sample_id"] if row.RNAID in previous.index else ""
        donor_aliases = {donor, f"tumor/{historical_id}"} - {""}
        hashes = {hashlib.sha256(v.encode()).hexdigest() for v in donor_aliases}
        result.at[i, "existing_donor_folds"] = ";".join(key for key, members in groups.items() if hashes & members)
        result.at[i, "existing_rna_cohorts"] = ";".join(key for key, members in legacy.items() if tokens & members)
        result.at[i, "fuscc_exact_accession_overlap"] = bool(tokens & fuscc)
    return result


def run(root, output, sources, workspace):
    data = root / "data/v3"
    um_path = data / "source/unitedmet"
    camp_path = data / "source/camp"
    gbm_path = root / "data/v6/gdc/gbm_cptac_clinical.tsv"
    cptac_path = root / "data/v6/gdc/cptac_cases.json"
    coevo_path = sources / COEVO_BOOK
    catalog = {}
    paths = {
        11286535: {p.name: p for p in um_path.glob("matched_*.csv")},
        7874228: {name: camp_path / name for name in (CAMP_ARCHIVE, CAMP_TUTORIAL)},
        8071888: {COEVO_BOOK: coevo_path},
    }
    for record, files in paths.items():
        metadata = json.loads((sources / f"zenodo_{record}.json").read_text())
        catalog.update(release_receipts(metadata, files, tuple(files)))
    mapping_path = data / "author/UnitedMet/data/MasterMapping_ccRCC.csv"
    if digest(mapping_path) != UNITEDMET_MAPPING_SHA256:
        raise ValueError("UnitedMet crosswalk differs from the pinned author revision")
    catalog[mapping_path.name] = {
        "revision": AUTHOR_REVISION,
        "url": f"https://raw.githubusercontent.com/reznik-lab/UnitedMet/{AUTHOR_REVISION}/data/{mapping_path.name}",
        "local_path": str(mapping_path), "sha256": UNITEDMET_MAPPING_SHA256,
        "status": "pinned_author_mapping",
    }
    for p in (gbm_path, cptac_path):
        catalog[p.name] = {"local_path": str(p), "sha256": digest(p), "status": "reuse_v6_identity_audit"}
    catalog[COEVO_BOOK]["status"] = "downloaded_and_verified"
    write_json(output / "source_receipts.json", catalog)

    coevo = get_renal_donors(coevo_path)
    cptac = get_cptac_cases(cptac_path)
    gbm = pd.read_csv(gbm_path, sep="\t", comment="#", dtype=str)
    gbm = gbm[gbm.ONCOTREE_CODE.eq("GBM")].set_index("SAMPLE_ID", verify_integrity=True)
    mapping = pd.read_csv(mapping_path, dtype=str).fillna("")
    renal, tables, audit = [], [], []
    for study, met_file in zip(STUDIES, MET_FILES, strict=True):
        rna_file = f"matched_tpm_{study}.csv"
        rna = matrix_csv(um_path / rna_file, False)
        met = matrix_csv(um_path / met_file, False)
        rows = mapping[mapping.sub_dir.eq(study)].copy()
        pairs = select_pairs(rows, rna, met)
        if set(pairs.RNAID) != set(rna.index) or set(pairs.MetabID) != set(met.index) or len(pairs) != len(rows):
            raise ValueError(f"UnitedMet matrices do not fully match mapping for {study}")
        pairs = assign_renal_donor(pairs, coevo, cptac)
        pairs["release_duplicate"] = ""
        pairs["source"], pairs["study"] = "UnitedMet", study
        renal.append(pairs)
        audit.append(stage(output, study, "UnitedMet", pairs, rna, met, {
            "mapping_rows": len(rows), "rna_platform": "RNA-seq", "rna_unit": "TPM",
            "target_unit": "source_harmonized_relative_mass_spectrometry_ion_count",
            "target_imputation": "native reference matrix; retain censored/missing observations as NaN",
            "release": catalog[rna_file]["accession"], "release_version": catalog[rna_file]["release"],
            "license": catalog[rna_file]["license"],
            "rna_sha256": catalog[rna_file]["sha256"], "target_sha256": catalog[met_file]["sha256"],
            **({"primary_assay_methods": "https://pmc.ncbi.nlm.nih.gov/articles/PMC9839644/"}
               if study.startswith("CPTAC") else {}),
        }))
    renal = pd.concat(renal, ignore_index=True)
    tables.append(renal)

    with tempfile.TemporaryDirectory(prefix="metacompass-camp-audit-") as tmp:
        files, master = release_members(camp_path / CAMP_ARCHIVE, Path(tmp) / "members")
        camp_mapping = pd.read_csv(files[master], dtype=str).fillna("")
        if not camp_mapping.CommonID.is_unique or camp_mapping.Dataset.nunique() != 15:
            raise ValueError("CAMP master inventory mismatch")
        duplicate_lookup = renal.set_index(["RNAID", "MetabID"], verify_integrity=True).study
        for study, rows in camp_mapping.groupby("Dataset", sort=True):
            if rows.MetabFile.nunique() != 1 or rows.RNAFile.nunique() != 1:
                raise ValueError(f"Ambiguous release inputs for {study}")
            rna_path = files[rows.RNAFile.iat[0]]
            met_path = files[rows.MetabFile.iat[0]]
            rna = matrix_csv(rna_path, True)
            with pd.ExcelFile(met_path) as book:
                met = camp_sheet(book, "data", set(rows.MetabID))
                pairs = select_pairs(rows, rna, met)
                analysis = assess_imputation(book, pairs, drop_duplicate_features(met)[0])
            pairs = assign_camp_donor(study, pairs, renal, cptac, gbm)
            pairs["source"], pairs["study"] = "CAMP", study
            matched = duplicate_lookup.reindex(pd.MultiIndex.from_frame(pairs[["RNAID", "MetabID"]]))
            pairs["release_duplicate"] = matched.fillna("").to_numpy()
            if bool(pairs.release_duplicate.ne("").any()) != (study in CAMP_RNA_DUPLICATES):
                raise ValueError(f"Unexpected UnitedMet duplicate status for {study}")
            tables.append(pairs)
            tpm = ".tpm." in rna_path.name
            rna_unit = "TPM" if tpm else "Agilent_log2_expression" if study == "COAD" else "Affymetrix_RMA_expression"
            audit.append(stage(output, study, "CAMP", pairs, rna, met, {
                "mapping_rows": len(rows), "rna_platform": "RNA-seq" if tpm else "Microarray",
                "rna_unit": rna_unit, "target_sheet": "data",
                "target_unit": "author_preprocessed_relative_MS_signal" if study in UPSTREAM_PROCESSED
                else "author_PQN_normalized_log2_relative_MS_abundance",
                "target_imputation": "Prior source preprocessing lacks an independent direct-detection mask"
                if study in UPSTREAM_PROCESSED else "CAMP author pre-fill sheet; analysis fills kept separate",
                "author_analysis_imputation_audit": analysis,
                "release": catalog[CAMP_ARCHIVE]["accession"], "release_version": catalog[CAMP_ARCHIVE]["release"],
                "license": catalog[CAMP_ARCHIVE]["license"],
                "rna_sha256": digest(rna_path), "target_sha256": digest(met_path),
                "mapping_sha256": digest(files[master]),
            }))

    rows = pd.concat(tables, ignore_index=True)
    existing = {}
    camp_base = data / "converted_extensions/camp_atlas"
    um_previous = pd.read_csv(data / "processed/sample_registry.local.csv", dtype=str)
    for study, part in um_previous.groupby("study"):
        existing["UnitedMet", study] = part.set_index("RNAID", verify_integrity=True)
    for study in rows.loc[rows.source.eq("CAMP"), "study"].unique():
        previous = pd.read_csv(camp_base / study / "sample_registry.local.csv", dtype=str)
        existing["CAMP", study] = previous.set_index("RNAID", verify_integrity=True)
    groups, legacy = membership_rows(root, workspace)
    fuscc_path = root / "data/v6/processed/fuscc.local.npz"
    with np.load(fuscc_path, allow_pickle=False) as data:
        fuscc = set(data["sample_ids"])
        fuscc.update(v.removeprefix("FUSCC:") for v in data["sample_ids"])
    fuscc_runs = pd.read_csv(root / "data/v6/source/fuscc/SRP157974_runs.tsv", sep="\t", dtype=str)
    fuscc.update(fuscc_runs[["run_accession", "sample_alias", "library_name"]].stack())
    rows = apply_overlap(rows, existing, groups, legacy, fuscc)
    fields = ["source", "study", "CommonID", "RNAID", "MetabID", "TN", "Histology", "Identifier",
              "donor", "donor_evidence", "reported_donor", "secondary_rna_id", "case_uuid", "release_duplicate",
              "v3_assay_duplicate", "existing_donor_folds", "existing_rna_cohorts", "fuscc_exact_accession_overlap"]
    rows[fields].to_csv(output / "sample_registry.local.tsv", sep="\t", index=False)
    for item in audit:
        study_rows = rows[rows.source.eq(item["source"]) & rows.study.eq(item["study"])]
        item["v3_assay_duplicates"] = int(study_rows.v3_assay_duplicate.sum())
        item["duplicate_pairs_in_unitedmet"] = int(study_rows.release_duplicate.ne("").sum())
        item["fuscc_exact_accession_overlaps"] = int(study_rows.fuscc_exact_accession_overlap.sum())
        item["existing_donor_fold_counts"] = dict(Counter(
            v for keys in study_rows.existing_donor_folds for v in keys.split(";") if v
        ))
        item["legacy_rna_split_counts"] = dict(Counter(
            v for keys in study_rows.existing_rna_cohorts for v in keys.split(";") if v
        ))
        item["secondary_donor_link_conflicts"] = int(study_rows.donor_evidence.str.startswith("Author crosswalk conflict").sum())
    write_json(output / "study_audit.json", audit)
    write_json(output / "cptac_overlap.json", cptac_panel_overlap(rows, root, workspace))
    summary_fields = [k for k, value in audit[0].items() if isinstance(value, (int, str, bool))]
    pd.DataFrame(audit)[summary_fields].to_csv(output / "study_audit.tsv", sep="\t", index=False)
    overlap = rows[rows.donor.ne("") & rows.release_duplicate.eq("")]
    by_study = overlap.groupby("study").donor.agg(set)
    write_json(output / "overview.json", {
        "specimen_pairs": {str(k): int(v) for k, v in rows.groupby("source").size().items()},
        "exact_camp_unitedmet_duplicate_pairs": int(rows.release_duplicate.ne("").sum()),
        "existing_v3_pairs": int(rows.v3_assay_duplicate.sum()),
        "pairs_after_exact_release_deduplication": int(rows.release_duplicate.eq("").sum()),
        "expanded_fit_pairs": 0,
        "cross_study_known_donor_intersections_after_deduplication": {
            f"{left}/{right}": len(ids & by_study[right])
            for left, ids in by_study.items() for right in by_study.index if left < right
        },
        "donor_join": "Unresolved specimens and conflicting source assignments have empty donor IDs",
        "fold_join": "v71 hashes of verified canonical case IDs and inherited CAMP sample IDs",
        "fuscc_join": "Exact existing donor and source accession lookup; private cross-study aliases unavailable",
        "bulkformer_pretraining": "Published source families do not resolve sample-level membership",
        "analysis_hold": "The complete archive is historical-only and preserves the source's fit and held boundaries",
    })
    print(f"Audited {len(rows)} specimen pairs across {len(audit)} source studies")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "output", "sources", "workspace"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    run(args.root, args.output, args.sources, args.workspace)
