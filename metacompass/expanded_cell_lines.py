"""Reconcile released cell-line RNA and assay rows while preserving donor holdouts."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
import pandas as pd

from data_pipeline.download import file_digest
from metacompass.v7_data import align, gene_catalog, read_aligned_csv, unique_map

CMP_POLICY = "https://depmap.sanger.ac.uk/documentation/data-usage-policy/"
CHERKAOUI = "https://raw.githubusercontent.com/zamboni-lab/CCL180-analysis/b9b1cdc6f3730e8924321cc1ed62530c348fc040/"
DEPMAP_RNA = "OmicsExpressionProteinCodingGenesTPMLogp1.csv"
ACH = re.compile(r"ACH-\d{6}")
RRID = re.compile(r"CVCL_[A-Z0-9]{4}")
SOURCES = {
    "rnaseq_all_20260323.zip": ("https://cog.sanger.ac.uk/cmp/download/rnaseq_all_20260323.zip", "CMP custom terms"),
    "cmp_model_list_20261013.csv": ("https://cog.sanger.ac.uk/cmp/download/model_list_20261013.csv", "CMP custom terms"),
    "cmp_model_dataset_availability_20260727.csv": ("https://cog.sanger.ac.uk/cmp/download/model_dataset_availability_20260727.csv", "CMP custom terms"),
    "cmp_gene_list_20241212.csv": ("https://cog.sanger.ac.uk/cmp/download/gene_identifiers_20241212.csv", "CMP custom terms"),
    "cmp_synopsis_SIDM00023.json": ("https://api.cellmodelpassports.sanger.ac.uk/models/SIDM00023/datasets/rnaseq", "CMP custom terms"),
    "cellosaurus.txt": ("https://ftp.expasy.org/databases/cellosaurus/cellosaurus.txt", "CC-BY-4.0"),
    "depmap_catalogue.response": ("https://depmap.org/portal/api/no-captcha/download/files", "HTTP 200 HTML verification"),
    "depmap-legacy-catalogue.response": ("https://depmap.org/portal/api/download/files", "HTTP 200 HTML verification"),
    "ccle-li-supplement.xlsx": ("https://static-content.springer.com/esm/art%3A10.1038%2Fs41591-019-0404-8/MediaObjects/41591_2019_404_MOESM2_ESM.xlsx", "Publisher supplemental data terms unresolved"),
    "cherkaoui-nonnormalized.xlsx": (CHERKAOUI + "data/metabolomicsData_notNormalized.xlsx", "repository data terms unresolved"),
    "cherkaoui-lines.csv": (CHERKAOUI + "data/CellLines.csv", "repository data terms unresolved"),
    "cherkaoui-license.txt": (CHERKAOUI + "LICENSE", "MIT software license"),
    "cherkaoui-ccle.csv": (CHERKAOUI + "data/CellLinesMeta_CCLE.csv", "repository data terms unresolved"),
}
ASSAY = {
    "ProCan": ("DIA-MS relative protein abundance", "CC-BY-4.0", ["procan-matrix.tsv", "procan-mapping.tsv"]),
    "CCLE_TMT": ("TMT relative protein abundance", "deposited matrix terms unresolved", ["ccle-tmt.csv.gz", "ccle-tmt-samples.xlsx"]),
    "PRISM": ("PRISM viability log2 fold change", "CC-BY-4.0", ["prism-matrix.csv", "prism-lines.csv", "prism-compounds.csv"]),
    "CCLE_metabolomics": ("targeted LC-MS standardized peak area before imputation", "publisher supplemental data terms unresolved", []),
    "Cherkaoui": ("non-normalized untargeted ion intensity", "repository data terms unresolved", ["cherkaoui-CellosaurusRRID.tsv", "cherkaoui-metabolomicsData.xlsx"]),
}
FIGSHARE_IDS = {
    "procan-matrix.tsv": 34411151, "procan-mapping.tsv": 34411133,
    "prism-matrix.csv": 46630984, "prism-lines.csv": 46630978, "prism-compounds.csv": 46630981,
}


def read(path, **kwargs):
    return pd.read_csv(path, dtype=str, keep_default_na=False, **kwargs)


def short_digest(value):
    return hashlib.sha256(str(value).encode()).hexdigest()


def record(path, url, license_text, expected_md5=None):
    if expected_md5:
        with path.open("rb") as handle:
            if hashlib.file_digest(handle, "md5").hexdigest() != expected_md5:
                raise ValueError(f"Published MD5 mismatch for {path}")
    return {"file": str(path), "url": url, "license": license_text, "bytes": path.stat().st_size,
            "sha256": file_digest(path), "published_md5": expected_md5}


def cellosaurus(path):
    """Read controlled accessions, their superseded accessions, and identity flags."""
    aliases, risky, kin = {}, set(), []
    if not path.is_file():
        return aliases, risky, kin
    primary, secondary, is_problematic, relatives = "", [], False, []
    with path.open(encoding="utf-8") as file:
        for line in file:
            if line.startswith("AC   "):
                primary = line[5:].strip()
            elif line.startswith("AS   "):
                secondary = [item.strip() for item in line[5:].split(";") if item.strip()]
            elif line.startswith("CC   Problematic cell line:"):
                is_problematic = True
            elif line.startswith(("OI   ", "HI   ")):
                relatives.extend(RRID.findall(line))
            elif line.startswith("//"):
                if primary:
                    aliases.update({alias: primary for alias in [primary, *secondary]})
                    if is_problematic:
                        risky.add(primary)
                    kin.extend((primary, relative) for relative in relatives)
                primary, secondary, is_problematic, relatives = "", [], False, []
    return aliases, risky, kin


def identities(dep, cmp, aliases, kin):
    """Link release-backed ACH, SIDM and RRIDs, leaving contradictory bridges visible."""
    dep = dep.copy()
    cmp = cmp.copy()
    for frame in (dep, cmp):
        frame["rrid"] = frame.RRID.map(lambda value: aliases.get(value, value) if RRID.fullmatch(value) else "")
    dep_ach = set(dep.ModelID)
    by_sidm = defaultdict(set)
    by_rrid = defaultdict(set)
    by_ccle = defaultdict(set)
    sidm_to_ach = defaultdict(set)
    for row in dep.itertuples(index=False):
        if row.SangerModelID:
            by_sidm[row.SangerModelID].add(row.ModelID)
        if row.rrid:
            by_rrid[row.rrid].add(row.ModelID)
        if row.CCLEName:
            by_ccle[row.CCLEName].add(row.ModelID)
    for row in cmp.itertuples(index=False):
        ach = row.BROAD_ID
        if ACH.fullmatch(ach):
            by_sidm[row.model_id].add(ach)
            if row.rrid:
                by_rrid[row.rrid].add(ach)
            if row.CCLE_ID:
                by_ccle[row.CCLE_ID].add(ach)
    for row in cmp.itertuples(index=False):
        sidm_to_ach[row.model_id] |= by_sidm[row.model_id] | by_rrid[row.rrid]
    by_rrid_sidm = defaultdict(set)
    donors_by_rrid = defaultdict(set)
    donors_by_sidp = defaultdict(set)
    dep_patients = {row.ModelID: "depmap/" + row.PatientID for row in dep.itertuples() if row.PatientID}
    for r in dep.itertuples(index=False):
        if r.rrid and r.ModelID in dep_patients:
            donors_by_rrid[r.rrid].add(dep_patients[r.ModelID])
    for row in cmp.itertuples(index=False):
        if row.rrid:
            by_rrid_sidm[row.rrid].add(row.model_id)
        if row.patient_id:
            donors_by_sidp[row.patient_id] |= {dep_patients[a] for a in sidm_to_ach[row.model_id] if a in dep_patients}
    relatives = defaultdict(set)
    for first, second in kin:
        second = aliases.get(second, second)
        relatives[first].add(second)
        relatives[second].add(first)
    visited = set()
    for first in relatives:
        if first in visited:
            continue
        component, queue = set(), [first]
        while queue:
            current = queue.pop()
            if current not in component:
                component.add(current)
                queue.extend(relatives[current] - component)
        visited |= component
        donors = set().union(*(donors_by_rrid[member] for member in component))
        for member in component:
            donors_by_rrid[member] = donors
    by_ach_sidm = defaultdict(set)
    for sidm, ach_ids in sidm_to_ach.items():
        for ach in ach_ids:
            by_ach_sidm[ach].add(sidm)
    return (dep.set_index("ModelID", verify_integrity=True), cmp.set_index("model_id", verify_integrity=True),
            by_sidm, by_rrid, by_ccle, by_rrid_sidm, by_ach_sidm, donors_by_sidp, donors_by_rrid, dep_ach)


def assay_rows(raw, depdir, sources):
    """Return released assay rows with original identifiers and metadata evidence."""
    result = {}
    procan = pd.read_csv(raw / "procan-matrix.tsv", sep="\t", index_col="Project_Identifier")
    signup = read(raw / "procan-mapping.tsv", sep="\t").set_index("Project_Identifier", verify_integrity=True)
    result["ProCan"] = (procan, pd.DataFrame({"sidm": signup.SIDM.reindex(procan.index).fillna(""), "evidence": "author SIDM"}))
    tmt = pd.read_csv(raw / "ccle-tmt.csv.gz", low_memory=False)
    sample = pd.read_excel(raw / "ccle-tmt-samples.xlsx", sheet_name="Sample_Information", dtype=str)
    sample_keys = set(zip(sample["CCLE Code"], sample["Protein 10-Plex ID"].str.zfill(2), strict=True))
    tmt_cols = [column for column in tmt if re.fullmatch(r".+_TenPx\d+", column)]
    ccle = [column.rsplit("_TenPx", 1) for column in tmt_cols]
    symbols = tmt.Gene_Symbol.fillna("").astype(str)
    keep = symbols.ne("") & ~symbols.duplicated(keep=False)
    values = tmt.loc[keep, tmt_cols].T
    values.columns = symbols.loc[keep]
    result["CCLE_TMT"] = (values, pd.DataFrame(
        {"ccle": [code if (code, plex) in sample_keys else "" for code, plex in ccle],
         "evidence": ["author CCLE Code + 10-plex" if (code, plex) in sample_keys else "sample sheet mismatch"
                      for code, plex in ccle]}, index=tmt_cols))
    prism = pd.read_csv(raw / "prism-matrix.csv", index_col=0).T
    prism_lines = set(read(raw / "prism-lines.csv").depmap_id)
    known = prism.columns.isin(read(raw / "prism-compounds.csv").IDs)
    result["PRISM"] = (prism.loc[:, known], pd.DataFrame(
        {"ach": [item if item in prism_lines else "" for item in prism.index],
         "evidence": ["release ModelID" if item in prism_lines else "absent from screen metadata"
                      for item in prism.index]}, index=prism.index))
    metabs = pd.read_csv(depdir / "CCLE_metabolomics_20190502.csv", dtype={"CCLE_ID": str, "DepMap_ID": str})
    model = metabs.pop("DepMap_ID").fillna("")
    code = metabs.pop("CCLE_ID").fillna("")
    ccle_supplement = sources / "ccle-li-supplement.xlsx"
    raw_ccle_code = code.to_numpy()
    if ccle_supplement.is_file():
        with pd.ExcelFile(ccle_supplement) as book:
            measured = pd.read_excel(book, "1-raw data", index_col=0).rename(index={"TK10": "TK10_KIDNEY"})
            cleaned = pd.read_excel(book, "1-clean data", index_col=0)
        # The publisher and Broad use different tissue suffixes for some models.
        # Exact agreement of the cleaned release identifies those aliases; labels come from measured only.
        if (not measured.index.is_unique or not cleaned.index.is_unique or
                set(cleaned.index) != set(measured.index) or set(metabs.columns) != set(measured.columns) or
                list(cleaned.columns) != list(metabs.columns) or
                not np.array_equal(cleaned.to_numpy(np.float32), metabs.to_numpy(np.float32), equal_nan=True) or
                any(old.split("_", 1)[0] != new.split("_", 1)[0] for old, new in zip(cleaned.index, code, strict=True))):
            raise ValueError("CCLE original replicate or analyte identifiers differ from the Broad release")
        raw_ccle_code = cleaned.index.to_numpy()
        metabs = measured.reindex(index=cleaned.index, columns=metabs.columns)
    else:
        # Keep identities from the Broad release while withholding all imputed-export values.
        metabs[:] = np.nan
    metabs.index = pd.Index([f"{i}:{name}" for i, name in enumerate(code)])
    result["CCLE_metabolomics"] = (metabs, pd.DataFrame(
        {"ach": model.to_numpy(), "ccle": code.to_numpy(), "study_sample": raw_ccle_code,
         "evidence": "author DepMap_ID + CCLE_ID and exact publisher clean-to-raw row"}, index=metabs.index))

    rr = read(raw / "cherkaoui-CellosaurusRRID.tsv", sep="\t").set_index("Cell Line")["Cellosaurus RRID"]
    norm_file = raw / "cherkaoui-metabolomicsData.xlsx"
    with pd.ExcelFile(norm_file) as book:
        injected = pd.read_excel(book, "injections").set_index("dsIdx", verify_integrity=True)
        ions = pd.read_excel(book, "ions").set_index("ionIdx", verify_integrity=True)
        keys = pd.read_excel(book, "intensities1", nrows=0).columns
    sample_ids = {int(key.split(" / ", 1)[0]): key.split(" / ", 1)[1]
                  for key in keys if re.match(r"^\d+ / ", key)}
    injected["dsPert"] = injected.dsPert.astype(str)
    if any(injected.at[idx, "dsPert"] != name for idx, name in sample_ids.items()):
        raise ValueError("Cherkaoui injection and intensity headers disagree")
    approved = injected.loc[list(sample_ids)].query("dsActive == True")
    unnormalized = sources / "cherkaoui-nonnormalized.xlsx"
    if unnormalized.is_file():
        # Raw and normalized worksheets have independently numbered injections.
        labels = ["dsCode", "dsSampleName", "dsPert", "dsUser1", "dsUser3"]
        with pd.ExcelFile(unnormalized) as book:
            injections = pd.read_excel(book, "injections").set_index("dsIdx", verify_integrity=True)
            injections["dsPert"] = injections.dsPert.astype(str)
            keys = pd.read_excel(book, "intensities1", nrows=0).columns
            selected = {int(key.split(" / ", 1)[0]): key for key in keys if re.match(r"^\d+ / ", key)}
            passed = approved_pairs(approved, labels)
            cols = [col for idx, col in selected.items()
                    if idx in injections.index and injections.at[idx, "dsActive"]
                    and tuple(injections.loc[idx, labels]) in passed]
            raw_labels = pd.read_excel(book, "intensities1", usecols=["ionIdx", *cols]).set_index("ionIdx")
        active_ions = ions.index[ions.ionActive.eq(1)]
        values = raw_labels.loc[raw_labels.index.intersection(active_ions)].T
        values.columns = values.columns.map(lambda x: f"ion:{x}")
        groups = pd.Series([name.split(" / ", 1)[1] for name in values.index], index=values.index)
        resolved = groups.map(rr)
        metadata = injections.loc[[int(col.split(" / ", 1)[0]) for col in values.index]]
        result["Cherkaoui"] = (values, pd.DataFrame(
            {"rrid": resolved.fillna(""), "study_sample": metadata.dsSampleName.to_numpy(),
             "source_batch": metadata.dsUser1.to_numpy(), "source_condition": metadata.dsUser3.to_numpy(),
             "evidence": "author QC-active injection and Cellosaurus RRID"}, index=values.index))
    else:
        retained = sorted(set(approved.dsPert))
        result["Cherkaoui"] = (pd.DataFrame(index=retained), pd.DataFrame(
            {"rrid": rr.reindex(retained).fillna(""), "evidence": "author Cellosaurus RRID only"}, index=retained))
    return result


def approved_pairs(frame, labels):
    return set(frame[labels].itertuples(index=False, name=None))


def read_cmp_rna(path, models, axis):
    seen = defaultdict(int)
    if not path.is_file():
        return pd.DataFrame(), seen
    values, observations = {}, {}
    axis_index = {gene: i for i, gene in enumerate(axis)}
    columns = ["dataset_id", "model_id", "ensembl_gene_id", "rsem_tpm", "data_source", "duplicate"]
    groups = ["model_id", "data_source", "dataset_id"]
    with ZipFile(path) as archive:
        members = [name for name in archive.namelist() if name.endswith(".csv")]
        if len(members) != 1:
            raise ValueError(f"Unexpected CMP RNA archive members {members}")
        with archive.open(members[0]) as handle:
            for chunk in pd.read_csv(handle, usecols=columns, dtype={
                "dataset_id": str, "model_id": str, "ensembl_gene_id": str,
                "data_source": str, "duplicate": str, "rsem_tpm": np.float32,
            }, chunksize=600_000):
                for (model, origin), count in chunk[["model_id", "data_source"]].value_counts().items():
                    seen[(model, origin)] += count
                selected = chunk.model_id.isin(models) & chunk.ensembl_gene_id.isin(axis_index)
                for key, profile in chunk.loc[selected].groupby(groups, sort=False):
                    if key not in values:
                        values[key] = np.full(len(axis), np.nan, dtype=np.float32)
                        observations[key] = np.zeros(len(axis), dtype=np.uint16)
                    positions = profile.ensembl_gene_id.map(axis_index).to_numpy(np.int64)
                    values[key][positions] = profile.rsem_tpm.to_numpy(np.float32)
                    np.add.at(observations[key], positions, 1)
    if not values:
        return pd.DataFrame(), seen
    for key, vector in values.items():
        vector[observations[key] != 1] = np.nan
    frame = pd.DataFrame.from_dict(values, orient="index", columns=axis, dtype=np.float32)
    frame.index = pd.MultiIndex.from_tuples(frame.index, names=groups)
    return frame, seen


def audit_links(assays, dep, cmp, aliases, risky, relations, old_rows, old_donors, lung):
    by_sidm, by_rrid, by_ccle, by_rrid_sidm, by_ach_sidm, donors_by_sidp, donors_by_rrid, dep_ach = relations
    records = []
    for cohort, (values, table) in assays.items():
        for observation, meta in table.iterrows():
            ach, sidm, ccle = (meta.get(key, "") for key in ("ach", "sidm", "ccle"))
            raw_rrid = meta.get("rrid", "")
            rrid = aliases.get(raw_rrid, raw_rrid)
            tracks = [items for items in (by_sidm[sidm], by_rrid[rrid], by_ccle[ccle], {ach} if ACH.fullmatch(ach) else set()) if items]
            ach_ids = set.intersection(*tracks) if tracks else set()
            sidm_ids = {sidm} if sidm else by_rrid_sidm[rrid] | {
                item for candidate in ach_ids for item in by_ach_sidm[candidate]}
            possible_ach = next(iter(ach_ids)) if len(ach_ids) == 1 else ""
            if len(sidm_ids) > 1 and possible_ach in dep.index:
                expected = dep.at[possible_ach, "SangerModelID"]
                if expected and expected in sidm_ids:
                    sidm_ids = {expected}
            modeled_sidm = next(iter(sidm_ids)) if len(sidm_ids) == 1 else ""
            inferred_rrid = {rrid}
            if possible_ach in dep_ach:
                inferred_rrid.add(dep.at[possible_ach, "rrid"])
            if modeled_sidm in cmp.index:
                inferred_rrid.add(cmp.at[modeled_sidm, "rrid"])
            model = possible_ach
            patient = (dep.at[model, "PatientID"] if model in dep.index else "")
            sidp = cmp.at[modeled_sidm, "patient_id"] if modeled_sidm in cmp.index else ""
            bridged = {key for item in inferred_rrid for key in donors_by_rrid[item]} | donors_by_sidp[sidp]
            if patient:
                bridged.add("depmap/" + patient)
            groups = next(iter(bridged)) if len(bridged) == 1 else (f"cmp/{sidp}" if sidp and not bridged else "")
            missing_metadata = meta.evidence in {"absent from screen metadata", "sample sheet mismatch"}
            if missing_metadata:
                identity = "source_lookup_failed"
            elif (len(tracks) > 1 and not ach_ids) or len(ach_ids) > 1 or len(bridged) > 1:
                identity = "conflicting_identifiers"
            elif inferred_rrid & risky:
                identity = "cellosaurus_problematic"
            elif not groups:
                identity = "unresolved_donor"
            elif not possible_ach and not modeled_sidm:
                identity = "unresolved_model"
            else:
                identity = "resolved"
            old_model = (model in old_rows)
            hold = "none"
            if groups in lung or modeled_sidm in cmp.index and cmp.at[modeled_sidm, "tissue"] == "Lung":
                hold = "CCLE_Lung_historical"
            elif short_digest(groups) in old_donors and old_donors[short_digest(groups)]:
                hold = "inherited_outer_development"
            records.append({"cohort": cohort, "assay_row": str(observation), "model": model, "sidm": modeled_sidm,
                            "rrids": ";".join(sorted(inferred_rrid - {""})), "donor": groups, "identity": identity,
                            "source_identifier": str(ach or sidm or ccle or raw_rrid),
                            "study_sample": meta.get("study_sample", ""),
                            "source_batch": meta.get("source_batch", ""), "source_condition": meta.get("source_condition", ""),
                            "evidence": meta.evidence, "held_evidence": hold, "prior_rna_model": old_model})
    return pd.DataFrame(records)


def old_assignments(dep, prepared, previous_assays):
    with np.load(prepared / "split.npz", allow_pickle=False) as split:
        old_donors = {}
        for donor, held in zip(split["donor"], split["held"], strict=True):
            if donor in old_donors and old_donors[donor] != bool(held):
                raise ValueError("A donor crosses the frozen fitting and development split")
            old_donors[donor] = bool(held)
        old_index = dict(zip(split["row"], range(len(split["row"])), strict=True))
    old_rows = {}
    for row in dep.itertuples(index=False):
        donor = "depmap/" + row.PatientID if row.PatientID else "unresolved/" + row.ModelID
        key = short_digest(f"{donor}/{row.ModelID}")
        if key in old_index:
            old_rows[row.ModelID] = old_index[key]
    files = {cohort: previous_assays / (cohort + ".npz") for cohort in ("ProCan", "CCLE_TMT", "PRISM")}
    files["CCLE_metabolomics"] = prepared / "CCLE__abundance.npz"
    previous = {}
    for cohort, path in files.items():
        with np.load(path, allow_pickle=False) as assay:
            rows = set(assay["rows"])
        previous[cohort] = {model for model, row in old_rows.items() if row in rows}
        if len(previous[cohort]) != len(rows):
            raise ValueError(f"{cohort} panel and parent corpus row hashes disagree")
    return old_rows, old_donors, previous


def quality(frame):
    values = frame.to_numpy(np.float32)
    finite = np.isfinite(values)
    passed = (finite.mean(1) >= .85) & ~np.isinf(values).any(1)
    passed &= ~((values < 0) & finite).any(1) & ((values > 0) & finite).any(1)
    return pd.DataFrame({"genes_observed": finite.sum(1), "pass": passed}, index=frame.index)


def select_rna(ledger, old_rna, old_qc, cmp_qc, flags, previous, cmp_seen):
    cmp_by_sidm = defaultdict(list)
    for key in cmp_qc.index:
        cmp_by_sidm[key[0]].append(key)
    selections = []
    for row in ledger.itertuples(index=False):
        dep_genes = old_qc.at[row.model, "genes_observed"] if row.model in old_qc.index else 0
        dep_pass = row.model in old_qc.index and old_qc.at[row.model, "pass"]
        cmp_candidates = [key for key in cmp_by_sidm[row.sidm] if cmp_qc.at[key, "pass"]]
        cmp_source = [key for key in cmp_candidates if key[1] == "Sanger"]
        optional_cmp = cmp_source or cmp_candidates
        prior_panel = row.model in previous.get(row.cohort, ())
        alternate = ":".join(optional_cmp[0]) if len(optional_cmp) == 1 else ""
        cmp_gene_count = max([int(cmp_qc.at[key, "genes_observed"]) for key in cmp_by_sidm[row.sidm]], default=0)
        source = ""
        if dep_pass:
            profile = f"DepMap_24Q2:{row.model}"
            source = "DepMap_24Q2"
        elif len(optional_cmp) == 1:
            profile = "CMP_20260323:" + alternate
            source = "CMP_20260323"
        else:
            profile = ""
        if row.identity != "resolved":
            status = row.identity
        elif row.held_evidence != "none":
            status = row.held_evidence
        elif prior_panel:
            status = "existing_panel"
        elif not profile and len(optional_cmp) > 1:
            status = "ambiguous_rna_analysis"
        elif not profile and (row.model in old_rna.index or cmp_by_sidm[row.sidm]):
            status = "rna_qc_failed"
        elif not profile and row.sidm in flags:
            status = "cmp_flag_without_verified_rna"
        elif not profile:
            status = "rna_absent"
        elif source == "CMP_20260323":
            status = "eligible_rna_cmp_terms_pending"
        elif row.cohort in {"ProCan", "PRISM"}:
            status = "candidate_open"
        else:
            status = "eligible_rna_assay_review_pending"
        selections.append({"rna_source": source, "rna_profile": profile, "cmp_alternate": alternate,
                           "depmap_genes_observed": int(dep_genes), "cmp_genes_observed": cmp_gene_count,
                           "depmap_pass": bool(dep_pass), "cmp_matrix_present": bool(cmp_seen[row.sidm]),
                           "cmp_sanger_flag": row.sidm in flags,
                           "prior_panel_model": prior_panel, "status": status})
    return pd.concat([ledger, pd.DataFrame(selections)], axis=1)


def candidate_pack(folder, group, measures, dep_values, cmp_values, axis, purpose):
    folder.mkdir(parents=True, exist_ok=True)
    profiles = group[["rna_profile", "donor", "rna_source"]].drop_duplicates().sort_values("rna_profile")
    if profiles.rna_profile.duplicated().any():
        raise ValueError("An RNA profile resolved to more than one canonical donor")
    lookup = dict(zip(profiles.rna_profile, range(len(profiles)), strict=True))
    rna = []
    for row in profiles.itertuples(index=False):
        fields = row.rna_profile.split(":")
        if row.rna_source == "DepMap_24Q2":
            rna.append(dep_values.loc[fields[1]].to_numpy(np.float32))
        else:
            values = cmp_values.loc[tuple(fields[1:])].to_numpy(np.float32)
            rna.append(np.log1p(values) / np.float32(np.log(2)))
    y = measures.loc[group.assay_row].to_numpy(np.float32)
    y[~np.isfinite(y)] = np.nan
    observed = np.isfinite(y).any(1)
    if not observed.all():
        raise ValueError("All-missing assay rows must remain outside the candidate matrix")
    label_rows = group.rna_profile.map(lookup).to_numpy(np.int64)
    if not rna or label_rows.min() < 0 or label_rows.max() != len(rna) - 1:
        raise ValueError("Profile and label row arrays disagree")
    rna = np.stack(rna)
    destination = folder / "candidate.npz"
    with (folder / "candidate.npz.partial").open("wb") as file:
        np.savez_compressed(
            file, rna=rna, rna_mask=np.isfinite(rna), genes=np.asarray(axis),
            profiles=profiles.rna_profile.to_numpy(dtype=str), donors=profiles.donor.to_numpy(dtype=str),
            label_rows=label_rows, labels=y, label_mask=np.isfinite(y),
            label_features=measures.columns.to_numpy(dtype=str), observations=group.assay_row.to_numpy(dtype=str),
        )
    (folder / "candidate.npz.partial").replace(destination)
    cohort = group.cohort.iloc[0]
    endpoint, terms, _ = ASSAY[cohort]
    meta = {
        "cohort": cohort, "purpose": purpose, "rna_unit": "log2_TPM_plus_1",
        "bulkformer_native_transform": "multiply observed log2(TPM+1) values by ln(2); keep structural missingness mask",
        "rna_sources": sorted(set(profiles.rna_source)),
        "rna_license": "CC-BY-4.0" if set(profiles.rna_source) == {"DepMap_24Q2"} else "CMP custom terms",
        "assay_endpoint": endpoint, "assay_license": terms,
        "pairing": "exact authenticated cell-line identity; cross-assay collection conditions may differ",
        "external_donor_hits": int(group.held_evidence.ne("none").sum()),
        "profiles": len(profiles), "independent_canonical_groups": profiles.donor.nunique(),
        "assay_rows": len(group), "features_with_finite_measurements": int(np.isfinite(y).any(0).sum()),
        "finite_supervised_observations": int(np.isfinite(y).sum()),
        "rows_by_split": group.held_evidence.value_counts().to_dict(),
        "candidate_sha256": file_digest(destination),
    }
    (folder / "candidate.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def input_receipt(downloads, depdir, raw, package):
    paths = {
        name: record(downloads / name, url, terms, "bfd59f53b3c47808e977335dde40b817"
                     if name == "rnaseq_all_20260323.zip" else None)
        for name, (url, terms) in SOURCES.items() if (downloads / name).is_file()
    }
    for name, identifier, md5 in (
        ("Model.csv", 46489732, "e5b60d1ce7636542d93f45494019eded"),
        (DEPMAP_RNA, 46490878, "f00c434db50d811544ac4d047003979f"),
    ):
        paths[name] = record(depdir / name, f"https://ndownloader.figshare.com/files/{identifier}", "CC-BY-4.0", md5)
    name = "CCLE_metabolomics_20190502.csv"
    paths[name] = record(depdir / name, "https://data.broadinstitute.org/ccle/" + name, "Broad data terms unresolved")
    for release in ("procan", "prism"):
        meta = json.loads((raw / (release + "-release.json")).read_text())
        md5_by_id = {item["id"]: item["supplied_md5"] for item in meta["files"]}
        for name, identifier in FIGSHARE_IDS.items():
            if name.startswith(release):
                paths[name] = record(raw / name, f"https://ndownloader.figshare.com/files/{identifier}",
                                     "CC-BY-4.0", md5_by_id[identifier])
    for name, url in {
        "ccle-tmt.csv.gz": "https://gygi.hms.harvard.edu/data/ccle/protein_quant_current_normalized.csv.gz",
        "ccle-tmt-samples.xlsx": "https://gygi.hms.harvard.edu/data/ccle/Table_S1_Sample_Information.xlsx",
        "cherkaoui-CellosaurusRRID.tsv": CHERKAOUI + "data/CellosaurusRRID.tsv",
        "cherkaoui-metabolomicsData.xlsx": CHERKAOUI + "data/metabolomicsData.xlsx",
    }.items():
        paths[name] = record(raw / name, url, "data terms unresolved")
    for name in ("cmp_crosswalk_20261013.csv", "procan_lines_sanger_rna_only.csv"):
        paths[name] = record(package / name, "supplied expansion package", "derived identity metadata")
    return paths


def run(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    provenance = input_receipt(args.downloads, args.depmap_dir, args.raw, args.package)
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    dep = read(args.depmap_dir / "Model.csv")
    cmp = read(args.downloads / "cmp_model_list_20261013.csv")
    aliases, risky, kin = cellosaurus(args.downloads / "cellosaurus.txt")
    dep_index, cmp_index, *relations = identities(dep, cmp, aliases, kin)
    original_rows, original_donors, previous = old_assignments(dep, args.prepared, args.previous_assays)
    lung_donors = {"depmap/" + p for p in dep.loc[dep.OncotreeLineage.eq("Lung"), "PatientID"] if p}
    assays = assay_rows(args.raw, args.depmap_dir, args.downloads)
    ledger = audit_links(assays, dep_index, cmp_index, aliases, risky, relations, original_rows, original_donors, lung_donors)
    axis = tuple(read(args.vocab).ensembl_gene)
    if len(axis) != 19_973 or len(axis) != len(set(axis)):
        raise ValueError("Expected exactly 19,973 unique genes from the pinned BulkFormer release")
    dep_values = read_aligned_csv(args.depmap_dir / DEPMAP_RNA, gene_catalog(args.original), axis)
    dep_values = pd.DataFrame(align(dep_values, axis), index=dep_values.index, columns=axis)
    catalog = read(args.downloads / "cmp_model_dataset_availability_20260727.csv")
    flags = set(catalog.loc[catalog["RNASeq Sanger Cell Lines"].str.lower().eq("true"), "model_id"])
    dep_qc = quality(dep_values)
    cmp_archive = args.downloads / "rnaseq_all_20260323.zip"
    cmp_values, cmp_seen = read_cmp_rna(cmp_archive, set(ledger.sidm) - {""}, axis)
    cmp_values = cmp_values.reindex(columns=axis)
    cmp_qc = quality(cmp_values)
    cmp_counts = defaultdict(int)
    for (model, _), count in cmp_seen.items():
        cmp_counts[model] += count
    ledger = select_rna(ledger, dep_values, dep_qc, cmp_qc, flags, previous, cmp_counts)
    # The same exact numeric expression vector under another held model is additional exclusion evidence.
    held_models = {item.ModelID for item in dep.itertuples(index=False)
                   if item.PatientID and ("depmap/" + item.PatientID in lung_donors or
                       original_donors.get(short_digest("depmap/" + item.PatientID), False))}
    gene_rows = {
        identifier: hashlib.sha256(np.asarray(row, dtype="<f4").round(5).tobytes()).hexdigest()
        for identifier, row in zip(dep_values.index, dep_values.to_numpy(np.float32), strict=True)
    }
    held_vectors = {gene_rows[item] for item in held_models & gene_rows.keys()}
    duplicate = ledger.model.isin({model for model, digest in gene_rows.items()
                                   if model not in held_models and digest in held_vectors})
    ledger.loc[duplicate & ledger.status.str.match(r"^(candidate_open|eligible_rna_)"), "status"] = "exact_rna_duplicate_of_held"
    quick = read(args.package / "cmp_crosswalk_20261013.csv")
    procan_quick = set(read(args.package / "procan_lines_sanger_rna_only.csv").model_id)
    ledger["quick_procan_sanger_only"] = ledger.cohort.eq("ProCan") & ledger.sidm.isin(procan_quick)
    quick_ach = unique_map(quick.model_id, quick.BROAD_ID.replace("", None))
    ledger["quick_ach_disagreement"] = [bool(row.model and quick_ach.get(row.sidm) and row.model != quick_ach[row.sidm])
                                        for row in ledger.itertuples(index=False)]
    ledger.loc[ledger.quick_ach_disagreement & ledger.status.str.match(r"^(candidate_open|eligible_rna_)"), "status"] = "crosswalk_disagreement"
    ledger["observed_labels"] = 0
    for cohort, (values, _) in assays.items():
        observed = np.isfinite(values.to_numpy(np.float32)).sum(1)
        choose = ledger.cohort.eq(cohort)
        ledger.loc[choose, "observed_labels"] = observed
    ledger.loc[ledger.observed_labels.eq(0) & ledger.status.str.match(r"^(candidate_open|eligible_rna_)"), "status"] = "no_observed_labels"
    ledger.to_csv(out / "assay_link_audit.csv", index=False)
    qc = dep_qc.assign(rna_source="DepMap_24Q2")
    qc.rename_axis("model").to_csv(out / "depmap_rna_qc.csv")
    if cmp_archive.is_file():
        cmp_qc.to_csv(out / "cmp_rna_qc.csv")
    reports = {}
    for cohort, rows in ledger.groupby("cohort", sort=True):
        eligible = rows[rows.status.isin({"candidate_open", "eligible_rna_cmp_terms_pending",
                                        "eligible_rna_assay_review_pending"})]
        report = {
            "assay_rows": len(rows),
            "distinct_source_identifiers": rows.loc[rows.source_identifier.ne(""), "source_identifier"].nunique(),
            "resolved_assay_rows": int(rows.identity.eq("resolved").sum()),
            "existing_prepared_panel_models": len(previous.get(cohort, ())),
            "with_prepared_rna": int(rows.prior_rna_model.sum()),
            "candidate_assay_rows": len(eligible),
            "candidate_unique_donors": eligible.donor.nunique(),
            "new_donors_vs_prior_rna": len({item for item in eligible.donor if short_digest(item) not in original_donors}),
            "candidate_finite_supervision": int(eligible.observed_labels.sum()),
            "status": rows.status.value_counts().to_dict(),
            "matrix_packages": {},
        }
        for name, subset in eligible.groupby("status", sort=True):
            tier = "candidate_open" if name == "candidate_open" and aliases else "quarantine"
            purpose = name if aliases else "cellosaurus_crosscheck_pending"
            package = out / tier / cohort / name
            report["matrix_packages"][name] = candidate_pack(
                package, subset, assays[cohort][0], dep_values, cmp_values, axis, purpose,
            )
        reports[cohort] = report
    latest = (args.downloads / "depmap_catalogue.response")
    verified_response = latest.is_file() and "Quick check before you enter" in latest.read_text(errors="replace")
    summary = {
        "cohorts": reports,
        "source_release": {
            "depmap_24q2_rna_models": len(dep_values),
            "depmap_24q2_rna_qc_pass": int(dep_qc["pass"].sum()),
            "depmap_26q3_status": "portal verification" if verified_response else "download not verified",
            "cmp_archive_status": "verified" if cmp_archive.is_file() else "pending",
            "cmp_archived_models": len(cmp_counts),
            "cmp_archived_profiles_by_source": pd.Series([key[1] for key in cmp_seen], dtype=str).value_counts().to_dict(),
            "cmp_custom_terms": CMP_POLICY,
            "cellosaurus_status": "verified" if aliases else "pending",
            "cellosaurus_primary_and_secondary_accessions": len(aliases),
            "previous_rna_profiles": len(original_rows),
            "previous_donor_groups": len({dep_index.at[item, "PatientID"] or item for item in original_rows}),
            "previous_split_sha256": file_digest(args.prepared / "split.npz"),
            "bulkformer_gene_count": len(axis),
        },
        "quick_procan_candidate_sidm": len(procan_quick),
        "quick_procan_rows_passing_matrix_qc": int((ledger.quick_procan_sanger_only & ledger.cmp_genes_observed.ge(.85 * len(axis))).sum()),
        "historical_parallel_assay_records": int((~ledger.prior_rna_model).sum()),
        "new_unique_donors_open_across_cohorts": len({row.donor for row in ledger.itertuples(index=False)
            if row.status == "candidate_open" and short_digest(row.donor) not in original_donors}),
    }
    (out / "coverage.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for parameter in ("downloads", "depmap-dir", "raw", "out", "vocab", "prepared", "previous-assays", "original", "package"):
        cli.add_argument("--" + parameter, type=Path, required=True)
    run(cli.parse_args())


if __name__ == "__main__":
    main()
