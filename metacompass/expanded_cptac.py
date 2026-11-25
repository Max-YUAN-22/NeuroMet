"""Inventory PDC assays and reconcile public GDC STAR files at specimen level."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
import hashlib
import io
import re
import tarfile
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from urllib import error, parse, request

PDC = "https://pdc.cancer.gov/graphql"
GDC = "https://api.gdc.cancer.gov"
PDC_TERMS = "https://pdc.cancer.gov/pdc-docs/usage"
GDC_TERMS = "https://gdc.cancer.gov/about-gdc/gdc-policies"
PANEL = {
    "PDC000534": ("PDC000411", "PDC000412", "PDC000127", "PDC000128"),
    "PDC000535": ("PDC000411", "PDC000412", "PDC000127", "PDC000128"),
    "PDC000544": ("PDC000464", "PDC000465"),
    "PDC000546": ("PDC000446", "PDC000448"),
    "PDC000547": ("PDC000446", "PDC000448"),
    "PDC000552": ("PDC000204", "PDC000205"),
    "PDC000553": ("PDC000204", "PDC000205"),
    "PDC000561": ("PDC000554", "PDC000556"),
    "PDC000562": ("PDC000554", "PDC000556"),
    "PDC000621": ("PDC000614", "PDC000615"),
    "PDC000739": ("PDC000735", "PDC000733", "PDC000742"),
    "PDC000740": ("PDC000735", "PDC000733", "PDC000742"),
    "PDC000741": ("PDC000735", "PDC000733", "PDC000742"),
}

STUDY = """study({args}) {{
study_id pdc_study_id study_submitter_id study_name analytical_fraction experiment_type
cases_count aliquots_count disease_type primary_site project_name
}}"""
CATALOG = """studyCatalog({args}) {{
pdc_study_id versions {{ study_id study_submitter_id study_version is_latest_version }}
}}"""
BIO = """biospecimenPerStudy({args}) {{
aliquot_id sample_id case_id aliquot_submitter_id sample_submitter_id case_submitter_id
project_name sample_type disease_type primary_site pool taxon
}}"""
FILE_COUNT = """filesCountPerStudy({args}) {{
study_id pdc_study_id file_type files_count data_category
}}"""
FILES = """filesPerStudy({args}) {{
study_id pdc_study_id file_id file_name file_type md5sum file_location file_size data_category file_format
}}"""
DESIGN = """studyExperimentalDesign({args}) {{
study_id study_run_metadata_id study_run_metadata_submitter_id experiment_number
analyte acquisition_type polarity plex_dataset_name
label_free {{ aliquot_id aliquot_submitter_id }}
}}"""
CASES = """paginatedCasesSamplesAliquots({args}) {{
total casesSamplesAliquots {{
case_id case_submitter_id samples {{
sample_id sample_submitter_id sample_type gdc_sample_id gdc_project_id tissue_type tumor_descriptor
aliquots {{ aliquot_id aliquot_submitter_id }}
}}
}}
}}"""
GDC_FIELDS = (
    "file_id,file_name,md5sum,file_size,access,analysis.workflow_type,"
    "cases.case_id,cases.submitter_id,cases.project.project_id,"
    "cases.samples.sample_id,cases.samples.submitter_id,cases.samples.sample_type,"
    "cases.samples.tissue_type,cases.samples.tumor_descriptor,"
    "cases.samples.portions.analytes.aliquots.aliquot_id,"
    "cases.samples.portions.analytes.aliquots.submitter_id,"
    "associated_entities.entity_id,associated_entities.entity_submitter_id,associated_entities.entity_type,"
    "associated_entities.case_id"
)


def get_json(url, payload=None):
    headers = {"Accept": "application/json", "User-Agent": "MetaCOMPASS-expanded-corpus/1.0"}
    body = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        body = json.dumps(payload).encode()
    for attempt in range(3):
        try:
            with request.urlopen(request.Request(url, data=body, headers=headers), timeout=45) as response:
                data = json.load(response)
            if data.get("errors"):
                raise ValueError("; ".join(item["message"] for item in data["errors"]))
            return data
        except error.HTTPError as exc:
            if exc.code not in {429, 500, 502, 503, 504} or attempt == 2:
                details = exc.read()
                try:
                    parsed = json.loads(details)
                    details = "; ".join(item["message"] for item in parsed["errors"])
                except (ValueError, KeyError, TypeError):
                    details = details[:300].decode(errors="replace")
                raise ValueError(f"{url}: HTTP {exc.code}: {details}") from exc
        except (error.URLError, TimeoutError):
            if attempt == 2:
                raise
        time.sleep(2**attempt)
    raise AssertionError("unreachable")


def json_output(path, content):
    temp = path.with_suffix(path.suffix + ".part")
    temp.write_text(json.dumps(content, sort_keys=True, indent=1) + "\n")
    temp.replace(path)


def table_output(path, rows, fields):
    temp = path.with_suffix(path.suffix + ".part")
    with temp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def api_query(*selections):
    return get_json(PDC, {"query": "{ " + " ".join(selections) + " }"})["data"]


def fetch_study(study_id, primary, out):
    args = f"pdc_study_id: {json.dumps(study_id)}"
    data = api_query(STUDY.format(args=args), CATALOG.format(args=args),
                     BIO.format(args=args), FILE_COUNT.format(args=args))
    if len(data["study"]) != 1:
        raise ValueError(f"{study_id}: expected one PDC study, found {len(data['study'])}")
    # Use the UUID returned by study to keep all follow-up requests on the same version.
    fixed = f"study_id: {json.dumps(data['study'][0]['study_id'])}"
    files = []
    count = sum(row["files_count"] for row in data["filesCountPerStudy"])
    for offset in range(0, count, 500):
        page_args = f"{fixed}, offset: {offset}, limit: 500"
        files.extend(api_query(FILES.format(args=page_args))["filesPerStudy"])
    if len(files) != count or len({item["file_id"] for item in files}) != count:
        raise ValueError(f"{study_id}: incomplete file inventory ({len(files)} rows vs {count})")
    data["filesPerStudy"] = files
    if primary:
        data.update(api_query(DESIGN.format(args=fixed)))
        cases = []
        offset, total = 0, 1
        while offset < total:
            details = api_query(CASES.format(args=f"{fixed}, offset: {offset}, limit: 150"))
            page = details["paginatedCasesSamplesAliquots"]
            total = page["total"]
            values = page["casesSamplesAliquots"]
            if total and not values:
                raise ValueError(f"{study_id}: incomplete case inventory at offset {offset}")
            cases.extend(values)
            offset += len(values)
        if len(cases) != total or len({row["case_id"] for row in cases}) != total:
            raise ValueError(f"{study_id}: duplicate or incomplete case inventory")
        data["casesSamplesAliquots"] = cases
    json_output(out / f"{study_id}.json", data)
    return data


def gdc_filters(case_ids):
    filters = {
        "cases.submitter_id": case_ids,
        "data_type": ["Gene Expression Quantification"],
        "experimental_strategy": ["RNA-Seq"],
        "analysis.workflow_type": ["STAR - Counts"],
        "access": ["open"],
    }
    return {"op": "and", "content": [
        {"op": "in", "content": {"field": field, "value": values}}
        for field, values in filters.items()
    ]}


def fetch_gdc(case_ids, out):
    endpoint = f"{GDC}/files"
    hits = []
    for start in range(0, len(case_ids), 100):
        batch = case_ids[start:start + 100]
        offset, total = 0, 1
        while offset < total:
            payload = {"filters": gdc_filters(batch), "fields": GDC_FIELDS, "format": "JSON",
                       "size": 500, "from": offset, "sort": "file_id:asc"}
            response = get_json(endpoint, payload)
            page = response["data"]["hits"]
            total = response["data"]["pagination"]["total"]
            if total and not page:
                raise ValueError(f"GDC: incomplete file inventory at batch {start}, offset {offset}")
            hits.extend(page)
            offset += len(page)
    json_output(out / "gdc_files.json", sorted(hits, key=lambda item: item["file_id"]))
    return hits


def gdc_rna_rows(hits):
    """Resolve files using associated-entity IDs, then the GDC biospecimen hierarchy."""
    rows = {}
    unresolved = []
    for hit in hits:
        matched = {}
        for case in hit.get("cases", []):
            for sample in case.get("samples", []):
                aliquots = [item for portion in sample.get("portions", [])
                            for analyte in portion.get("analytes", [])
                            for item in analyte.get("aliquots", [])]
                entities = {"sample": {sample["sample_id"]},
                            "aliquot": {item["aliquot_id"] for item in aliquots}}
                source = [item for item in hit.get("associated_entities", [])
                          if item.get("case_id") == case["case_id"]
                          and item.get("entity_id") in entities.get(item.get("entity_type"), set())]
                if source:
                    key = (case["submitter_id"], sample["submitter_id"])
                    matched[key] = {
                        "case_submitter_id": key[0], "sample_submitter_id": key[1],
                        "gdc_case_uuid": case["case_id"], "gdc_sample_uuid": sample["sample_id"],
                        "gdc_project": case["project"]["project_id"],
                        "gdc_sample_type": sample.get("sample_type"),
                        "gdc_tissue_type": sample.get("tissue_type"),
                        "gdc_tumor_descriptor": sample.get("tumor_descriptor"),
                        "gdc_file_id": hit["file_id"], "gdc_file_name": hit["file_name"],
                        "md5sum": hit.get("md5sum"), "file_size": hit.get("file_size"),
                        "gdc_rna_url": f"{GDC}/data/{hit['file_id']}",
                        "gdc_associated_ids": ";".join(sorted({item["entity_id"] for item in source})),
                    }
        if len(matched) == 1:
            key, row = next(iter(matched.items()))
            rows[(*key, hit["file_id"])] = row
        else:
            unresolved.append({"file_id": hit["file_id"], "validated_specimen_count": len(matched)})
    return [rows[key] for key in sorted(rows)], unresolved


def biological(row):
    return (row["taxon"] == "Homo sapiens" and row["pool"] == "No"
            and row["sample_type"] not in {"Control Analyte", "Cell Lines", "Unknown"}
            and bool(row["case_submitter_id"]) and bool(row["sample_submitter_id"])
            and "," not in row["sample_submitter_id"] and ";" not in row["sample_submitter_id"])


def specimen_key(row):
    return row["case_submitter_id"], row["sample_submitter_id"]


def pair(studies, rna_rows):
    samples = {study: {specimen_key(row) for row in data["biospecimenPerStudy"] if biological(row)}
               for study, data in studies.items()}
    rna_files = defaultdict(list)
    for row in rna_rows:
        rna_files[specimen_key(row)].append(row["gdc_file_id"])
    matched_rows, summary = [], []
    for study_id, partners in PANEL.items():
        if study_id not in studies:
            continue
        bios = [row for row in studies[study_id]["biospecimenPerStudy"] if biological(row)]
        by_sample = defaultdict(list)
        for row in bios:
            by_sample[specimen_key(row)].append(row)
        fractions = {partner: studies[partner]["study"][0]["analytical_fraction"]
                     for partner in partners if partner in studies}
        met_meta = studies[study_id]["study"][0]
        counts = Counter()
        for key, rows in sorted(by_sample.items()):
            sample_types = {row["sample_type"] for row in rows}
            if len(sample_types) != 1:
                raise ValueError(f"{study_id}: inconsistent sample types for {key}")
            aliquots = sorted({row["aliquot_submitter_id"] for row in rows})
            protein = [partner for partner, fraction in fractions.items()
                       if fraction == "Proteome" and key in samples[partner]]
            phospho = [partner for partner, fraction in fractions.items()
                       if fraction == "Phosphoproteome" and key in samples[partner]]
            rna = rna_files.get(key, [])
            matched_rows.append({
                "pdc_study_id": study_id, "case_submitter_id": key[0], "sample_submitter_id": key[1],
                "pdc_sample_type": sample_types.pop(), "pdc_aliquot_ids": ";".join(aliquots),
                "gdc_rna_file_ids": ";".join(sorted(rna)), "gdc_rna_file_count": len(rna),
                "protein_biospecimen_studies": ";".join(protein),
                "phospho_biospecimen_studies": ";".join(phospho),
                "study_panel_evidence": "PDC_biospecimen_metadata_only",
                "holdout_status": "pending_historical_donor_audit",
                "train_eligible": False,
            })
            counts.update({"rna": bool(rna), "protein": bool(protein), "phospho": bool(phospho),
                           "triad": bool(rna and protein), "four_modal": bool(rna and protein and phospho)})
        summary.append({
            "pdc_study_id": study_id, "analytical_fraction": met_meta["analytical_fraction"],
            "study_name": met_meta["study_name"], "study_uuid": met_meta["study_id"],
            "study_versions": studies[study_id]["studyCatalog"],
            "pdc_biospecimen_rows": len(studies[study_id]["biospecimenPerStudy"]),
            "sample_type_counts": dict(Counter(row["pdc_sample_type"] for row in matched_rows
                                               if row["pdc_study_id"] == study_id)),
            "filtered_specimen_count": len(by_sample),
            "filtered_case_count": len({key[0] for key in by_sample}),
            "specimens_with_open_star_file": counts["rna"],
            "specimens_with_protein_biospecimen": counts["protein"],
            "specimens_with_phospho_biospecimen": counts["phospho"],
            "specimens_with_rna_protein_candidate_triad": counts["triad"],
            "specimens_with_rna_protein_phospho_plus_assay_biospecimen": counts["four_modal"],
            "verified_partner_fractions": fractions,
            "file_categories": dict(Counter(item["data_category"] for item in studies[study_id]["filesPerStudy"])),
            "processed_labels_status": "separate_file_content_audit_required",
            "holdout_status": "pending_historical_donor_audit",
            "train_eligible": False,
        })
    return matched_rows, summary


def inventory(root, refresh):
    raw = root / "api"
    raw.mkdir(parents=True, exist_ok=True)
    all_ids = sorted(set(PANEL).union(*(set(partners) for partners in PANEL.values())))
    def get(study_id):
        location = raw / f"{study_id}.json"
        if location.exists() and not refresh:
            return study_id, json.loads(location.read_text()), None
        try:
            return study_id, fetch_study(study_id, study_id in PANEL, raw), None
        except (ValueError, OSError, KeyError) as exc:
            return study_id, None, f"{type(exc).__name__}: {exc}"
    with ThreadPoolExecutor(max_workers=5) as pool:
        results = list(pool.map(get, all_ids))
    studies = {study_id: data for study_id, data, failure in results if failure is None}
    failures = {study_id: failure for study_id, _, failure in results if failure is not None}
    json_output(root / "pdc_errors.json", failures)
    if not studies:
        raise RuntimeError("All PDC study queries failed")
    file_rows = [dict(item, license="CC-BY-4.0", license_url=PDC_TERMS)
                 for data in studies.values() for item in data["filesPerStudy"]]
    table_output(root / "pdc_file_manifest.tsv", file_rows, list(file_rows[0]))
    case_ids = sorted({row["case_submitter_id"] for study_id, data in studies.items() if study_id in PANEL
                       for row in data["biospecimenPerStudy"] if biological(row)})
    release = get_json(f"{GDC}/status")
    hits = fetch_gdc(case_ids, raw)
    rna_rows, unresolved = gdc_rna_rows(hits)
    if rna_rows:
        table_output(root / "gdc_rna_files.tsv", rna_rows, list(rna_rows[0]))
    paired, summary = pair(studies, rna_rows)
    if paired:
        table_output(root / "pdc_gdc_specimens.tsv", paired, list(paired[0]))
    json_output(root / "summary.json", {
        "verified_at": datetime.now(timezone.utc).isoformat(),
        "pdc_graphql_method": "POST", "pdc_graphql_url": PDC,
        "pdc_expected_studies": len(PANEL), "pdc_verified_studies": len(set(PANEL) & set(studies)),
        "pdc_license": "CC-BY-4.0", "pdc_license_url": PDC_TERMS,
        "gdc_method": "POST", "gdc_rna_url": f"{GDC}/files",
        "gdc_release": release, "gdc_terms": GDC_TERMS,
        "gdc_case_ids_queried": len(case_ids), "gdc_rna_file_hits": len(hits),
        "gdc_rna_files_with_unique_sample": len(rna_rows),
        "gdc_unresolved_rna_files": unresolved,
        "pdc_study_query_failures": failures, "per_study": summary,
    })
    print(f"Verified {len(summary)}/{len(PANEL)} PDC studies and resolved {len(rna_rows)} GDC RNA files")
    return int(bool(failures))


def read_tsv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def workbook_rows(path, sheet):
    from openpyxl import load_workbook

    book = load_workbook(path, data_only=True, read_only=True)
    try:
        yield from book[sheet].values
    finally:
        book.close()


def member_rows(path, name):
    with tarfile.open(path) as archive:
        source = archive.extractfile(name)
        if source is None:
            raise ValueError(f"Missing tar member {name}")
        with gzip.open(source, "rt", newline="") as stream:
            yield from csv.reader(stream, delimiter="\t")


def delimited_rows(path, delimiter):
    opener = gzip.open if path.suffix == ".gz" else Path.open
    with opener(path, "rt", newline="") as stream:
        yield from csv.reader(stream, delimiter=delimiter)


def normalized_case(value):
    return re.sub(r"^(C3[LN])\.(\d{5})", r"\1-\2", str(value or "").strip())


def unique_values(records):
    candidates = defaultdict(set)
    for key, value in records:
        candidates[key].add(value)
    return {key: next(iter(values)) for key, values in candidates.items() if len(values) == 1}


def mapped_entity(row, evidence):
    case, specimen = specimen_key(row)
    if not biological(row):
        return case, "", "", "composite_or_ineligible_biospecimen"
    return case, specimen, row["aliquot_submitter_id"], evidence


def run_crosswalk(data, run_id, map_evidence):
    by_aliquot = {row["aliquot_id"]: row for row in data["biospecimenPerStudy"]}
    pairs = []
    for run in data["studyExperimentalDesign"]:
        key = run_id(run["study_run_metadata_submitter_id"])
        for aliq in run.get("label_free") or []:
            row = by_aliquot.get(aliq["aliquot_id"])
            if key and row:
                pairs.append((key, mapped_entity(row, map_evidence)))
    return unique_values(pairs)


def parse_peak_name(value):
    name = Path(value).stem
    return re.sub(r"_(?:MS2|Neg|Pos)(?=_|$)", "", name, flags=re.I).lower()


def gbm_paper_crosswalk(data, sample_rows):
    by_aliquot = {row["aliquot_submitter_id"]: row for row in data["biospecimenPerStudy"]}
    header = next(sample_rows)
    pairs = []
    for values in sample_rows:
        record = dict(zip(header, values))
        row = by_aliquot.get(record["aliquot_id"])
        if not row or row["case_submitter_id"] != record["case_id"]:
            continue
        authored_parents = set(re.split(r",\s*", record["parent_sample_ids"].strip()))
        pdc_parents = set(re.split(r",\s*", row["sample_submitter_id"].strip()))
        if authored_parents == pdc_parents:
            pairs.append((record["case_id"], mapped_entity(row, "author_sample_info_and_PDC_aliquot")))
    return unique_values(pairs)


def case_only(data):
    return {row["case_submitter_id"]: (row["case_submitter_id"], "", "", "case_only")
            for row in data["biospecimenPerStudy"]}


def stad_crosswalk(data, rows):
    by_aliquot = {row["aliquot_submitter_id"]: row for row in data["biospecimenPerStudy"]}
    header = next(rows)
    names = ["Sample_ID", "Aliquot_ID", "Case", "Parent.Sample.ID.s.", "Has_Metabol"]
    indices = [header.index(name) for name in names]
    pairs = []
    for record in rows:
        alias, aliquot, case, specimen, has_metabolite = [record[i] for i in indices]
        row = by_aliquot.get(re.sub(r"\s+", "", str(aliquot)))
        if not row or has_metabolite is not True or normalized_case(case) != row["case_submitter_id"]:
            continue
        if set(re.split(r",\s*", str(specimen))) == set(re.split(r",\s*", row["sample_submitter_id"])):
            pairs.append((alias, mapped_entity(row, "author_Derived_Features_and_PDC_aliquot")))
    return unique_values(pairs)


def stage_panel(out, name, study, task, source, table, identity, column_key, *, scale, imputation, excluded=()):
    """Store exact source values and a finite-entry mask. Admission is audited separately."""
    import numpy as np

    header = next(table)
    columns = [(i, str(label), column_key(label)) for i, label in enumerate(header) if i and label]
    keys = [(i, alias, key) for i, alias, key in columns if key]
    if not keys:
        raise ValueError(f"{name}: no source sample columns")
    annotations = [i for i, _, key in columns if not key]
    records, values = [], []
    for position, row in enumerate(table, start=2):
        if not row or not row[0]:
            continue
        record = {"target_id": f"{name}:{position}", "source_feature": str(row[0]), "source_row": position}
        record["annotation"] = json.dumps(
            {str(header[i]): str(row[i]) for i in annotations if i < len(row) and row[i] is not None},
            ensure_ascii=False, separators=(",", ":"),
        )
        parsed = []
        for i, _, _ in keys:
            value = row[i] if i < len(row) else None
            if value in (None, "", "NA", "NaN", "#N/A", "N/A", "NULL"):
                parsed.append(float("nan"))
            else:
                try:
                    parsed.append(float(value))
                except ValueError as exc:
                    raise ValueError(f"{name} row {position} column {i}: invalid abundance {value!r}") from exc
        records.append(record)
        values.append(parsed)
    matrix = np.asarray(values, dtype=np.float32).T
    finite = np.isfinite(matrix)
    samples = []
    for i, (_, alias, key) in enumerate(keys):
        case, specimen, aliquot, evidence = identity.get(key, ("", "", "", "unmapped"))
        samples.append({
            "panel": name, "pdc_study_id": study, "task": task, "source_column": alias,
            "case_submitter_id": case, "sample_submitter_id": specimen, "aliquot_submitter_id": aliquot,
            "identity_evidence": evidence, "finite_values": int(finite[i].sum()),
            "source_excluded": case in excluded, "train_eligible": False,
        })
    destination = out / name
    destination.mkdir(exist_ok=True)
    for filename, rows in (("samples.tsv", samples), ("features.tsv", records)):
        table_output(destination / filename, rows, list(rows[0]))
    np.savez_compressed(destination / "values.npz", abundance=matrix, finite_mask=finite)
    return samples, {
        "panel": name, "pdc_study_id": study, "task": task, "source": source, "scale": scale,
        "source_imputation": imputation, "data": str(destination / "values.npz"),
        "source_columns": len(samples), "features": len(records), "finite_values": int(finite.sum()),
        "exact_specimen_columns": sum(bool(x["sample_submitter_id"]) for x in samples),
        "case_only_or_composite_columns": sum(bool(x["case_submitter_id"]) and not x["sample_submitter_id"]
                                             for x in samples),
        "unmapped_columns": sum(not x["case_submitter_id"] for x in samples),
        "source_excluded_columns": sum(x["source_excluded"] for x in samples),
    }


def prepare_labels(root, vocab):
    out = root / "panels"
    out.mkdir(exist_ok=True)
    raw = root / "downloads"
    studies = {study: json.loads((root / "api" / f"{study}.json").read_text()) for study in PANEL}
    rows, reports = [], []

    def panel(name, study, task, source, table, identity, column_key, scale, imputation, excluded=()):
        axis, report = stage_panel(out, name, study, task, str(source), table, identity, column_key,
                                   scale=scale, imputation=imputation, excluded=excluded)
        rows.extend(axis)
        reports.append(report)

    for suffix, file_name, sheet in (
        ("534", "Metabolomics Data Analysis 1st batch.xlsx", "1st batch"),
        ("535", "Metabolomics Data Analysis - ccRCC Validation.xlsx", "Sheet1"),
        ("544", "Metabolomics Data Analysis 2nd batch.xlsx", "2nd batch"),
    ):
        study = f"PDC000{suffix}"
        path = raw / study / file_name
        identity = run_crosswalk(studies[study], parse_peak_name, "PDC_label_free_run_and_aliquot")
        def peak_column(label):
            match = re.match(r"Area: (.+\.raw) \(F\d+\)$", str(label))
            return parse_peak_name(match[1]) if match else None
        panel(study, study, "metabolite_abundance", path, workbook_rows(path, sheet), identity, peak_column,
              "compound-discoverer integrated peak areas; source annotation confidence varies",
              "not established; zeros and finite entries retained as supplied")

    gbm_exclusions = {"C3L-01839", "C3N-01370", "C3N-01817", "C3N-01850", "C3N-03187"}
    for suffix, directory, member, specific_exclusion in (
        ("552", "Metabolome", "metabolome_pnnl", "C3N-01366"),
        ("553", "Lipidome", "negative_lipidome_pnnl", "C3L-03968"),
        ("553", "Lipidome", "positive_lipidome_pnnl", "C3N-01370"),
    ):
        study = f"PDC000{suffix}"
        archive = raw / "PDC000204" / f"{directory}.tar.gz"
        sample_info = f"{directory}/{directory.lower()}_sample_info.v4.0.tsv.gz"
        identity = gbm_paper_crosswalk(studies[study], member_rows(archive, sample_info))
        member_path = f"{directory}/{member}.v4.0.tsv.gz"
        panel(f"{study}_{member}", study, f"{directory.lower()}_abundance", f"{archive}::{member_path}",
              member_rows(archive, member_path), identity, str,
              "author PNNL log2 median-normalized abundance",
              "no author imputation stated for these abundance tables",
              gbm_exclusions | {specific_exclusion})

    for suffix, kind, name in (
        ("546", "metabolite", "metabolome_pnnl_corrected_known.v4.0.tsv.gz"),
        ("547", "lipid", "lipidome_pnnl_corrected.v4.0.tsv.gz"),
    ):
        study = f"PDC000{suffix}"
        path = next((raw / "PDC000546" / "archive_members").rglob(name))
        panel(study, study, f"{kind}_abundance", path, delimited_rows(path, "\t"),
              case_only(studies[study]), str, "author PNNL log2 median normalized and batch corrected",
              "case columns from combined discovery and confirmatory cohorts; hold source")

    for suffix, kind, file_name in (
        ("561", "metabolite", "cptac.metabo.table.csv"), ("562", "lipid", "cptac.lipidomics.table.csv"),
    ):
        study = f"PDC000{suffix}"
        path = raw / study / file_name
        panel(study, study, f"{kind}_abundance", path, delimited_rows(path, ","),
              case_only(studies[study]), normalized_case,
              "author processed relative abundance; transform for this named file needs confirmation",
              "source cell-level observation provenance unavailable; ICA used additional imputation")

    for suffix, prefix, kind, book_name, sheets in (
        ("739", "M", "metabolite", "mela_metabs_log2.xlsx", ("RP_Negative", "RP_Positive")),
        ("740", "M", "metabolite", "mela_metabs_log2.xlsx", ("HILIC_Negative", "HILIC_Positive")),
        ("741", "L", "lipid", "mela_lipids_log2_sum.xlsx", ("Negative", "Positive")),
    ):
        study = f"PDC000{suffix}"
        source = next((raw / "PDC000739" / "archive_members").rglob(book_name))
        pattern = re.compile(rf"^(CPTAC4_Mela_PNL_\d+_C3[LN][.-]\d{{5}}_{prefix})(?:_|$)")
        def run_id(value):
            match = pattern.match(str(value))
            return match[1].replace(".", "-") if match else None
        identity = run_crosswalk(studies[study], run_id, "PDC_label_free_run_and_aliquot")
        rows_header = {
            "metabolite": set(next(workbook_rows(source, sheets[0]))[:14]),
            "lipid": set(next(workbook_rows(source, sheets[0]))[:14]),
        }[kind]
        def skcm_column(label):
            match = run_id(label)
            if match:
                return match
            if label in rows_header or not str(label).startswith("CPTAC4"):
                return None
            return str(label)
        for sheet in sheets:
            panel(f"{study}_{sheet}", study, f"{kind}_abundance", f"{source}::{sheet}",
                  workbook_rows(source, sheet), identity, skcm_column, "author log2 peak signals before run-order correction",
                  "author finite values retained; no additional imputation performed here")

    stad = raw / "PDC000621"
    path = stad / "linkedomics_metabolite.cct"
    if path.exists():
        identity = stad_crosswalk(studies["PDC000621"], workbook_rows(stad / "Figure1_Table_S1.xlsx", "Derived_Features"))
        panel("PDC000621", "PDC000621", "metabolite_abundance", path, delimited_rows(path, "\t"), identity, str,
              "author tissue-weight normalized log2 abundance",
              "LinkedOmics original matrix; explicit NA entries retained")

    joined = {(row["pdc_study_id"], *specimen_key(row)): row
              for row in read_tsv(root / "pdc_gdc_specimens.tsv")}
    protected_path = root.parent / "legacy-registry" / "protected_donors.csv"
    protected = defaultdict(set)
    if protected_path.is_file():
        with protected_path.open(newline="") as stream:
            for donor in csv.DictReader(stream):
                protected[donor["donor_sha256"]].add(donor["reason"])
    for row in rows:
        asset = joined.get((row["pdc_study_id"], *specimen_key(row)), {})
        row["gdc_rna_file_ids"] = asset.get("gdc_rna_file_ids", "")
        row["protein_biospecimen_studies"] = asset.get("protein_biospecimen_studies", "")
        row["phospho_biospecimen_studies"] = asset.get("phospho_biospecimen_studies", "")
        digest = hashlib.sha256(("tumor/" + row["case_submitter_id"]).encode()).hexdigest()
        reasons = protected.get(digest, set()) if row["case_submitter_id"] else set()
        row["historical_holdout"] = ";".join(sorted(reasons))
    table_output(root / "author_matrix_specimens.tsv", rows, list(rows[0]))
    for report in reports:
        audit = [row for row in rows if row["panel"] == report["panel"]]
        match = [row for row in audit if row["gdc_rna_file_ids"] and row["finite_values"] and not row["source_excluded"]]
        report["exact_gdc_rna_label_columns"] = len(match)
        report["exact_gdc_rna_label_cases"] = len({row["case_submitter_id"] for row in match})
        report["finite_values_on_exact_rna_columns"] = sum(row["finite_values"] for row in match)
        report["historical_protected_cases"] = len({row["case_submitter_id"] for row in audit if row["historical_holdout"]})
        report["gdc_rna_protein_metadata_and_assay_value_columns"] = sum(bool(row["protein_biospecimen_studies"]) for row in match)
    json_output(root / "author_matrix_summary.json", reports)
    if vocab:
        prepare_rna_smoke(root, vocab)


def prepare_rna_smoke(root, vocab):
    import numpy as np

    with vocab.open(newline="") as stream:
        axis = [row["ensembl_gene"] for row in csv.DictReader(stream)]
    if len(axis) != 19_973 or len(set(axis)) != len(axis):
        raise ValueError("Expected the BulkFormer Latest 19,973-gene axis")
    index = {gene: i for i, gene in enumerate(axis)}
    receipts = json.loads((root / "gdc_smoke_downloads.json").read_text())
    matrix = np.zeros((len(receipts), len(axis)), dtype=np.float32)
    observed = np.zeros_like(matrix, dtype=bool)
    for i, receipt in enumerate(receipts):
        path = Path(receipt["path"])
        payload = path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != receipt["sha256"]:
            raise ValueError(f"{path}: checksum mismatch")
        data = csv.DictReader(io.StringIO(payload.decode()), delimiter="\t")
        # The first line of the GDC file is the feature annotation version.
        if data.fieldnames and data.fieldnames[0].startswith("#"):
            data = csv.DictReader(io.StringIO(payload.decode().partition("\n")[2]), delimiter="\t")
        for row in data:
            identifier = row["gene_id"].split(".")[0]
            location = index.get(identifier)
            if location is None:
                continue
            if observed[i, location]:
                raise ValueError(f"Repeated input gene after version suffix removal: {identifier}")
            tpm = float(row["tpm_unstranded"])
            if not np.isfinite(tpm) or tpm < 0:
                raise ValueError(f"Invalid TPM for {identifier}")
            matrix[i, location] = tpm
            observed[i, location] = True
    values = np.where(observed, np.log1p(matrix), -10).astype(np.float32)
    np.savez_compressed(root / "gdc_bulkformer_smoke.npz", ln_tpm=values, observed=observed,
                        gene_ids=np.array(axis), case_ids=np.array([r["case_submitter_id"] for r in receipts]),
                        specimen_ids=np.array([r["sample_submitter_id"] for r in receipts]),
                        gdc_file_ids=np.array([r["gdc_file_id"] for r in receipts]))
    json_output(root / "gdc_bulkformer_smoke.json", {
        "sample_count": len(receipts), "gene_count": len(axis),
        "vocab_file_sha256": hashlib.sha256(vocab.read_bytes()).hexdigest(),
        "rna_scale": "ln(1 + GDC STAR tpm_unstranded)",
        "observation_counts": observed.sum(axis=1).tolist(),
        "measured_zeros": ((matrix == 0) & observed).sum(axis=1).tolist(),
        "missing_sentinel": -10,
    })

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prepare", action="store_true", help="Build local author assay matrices")
    parser.add_argument("--gene-vocab", type=Path, help="BulkFormer Latest axis for downloaded GDC smoke files")
    parser.add_argument("--refresh", action="store_true", help="Refresh cached version-pinned PDC responses")
    args = parser.parse_args()
    if args.prepare:
        prepare_labels(args.output, args.gene_vocab)
    else:
        raise SystemExit(inventory(args.output, args.refresh))


if __name__ == "__main__":
    main()
