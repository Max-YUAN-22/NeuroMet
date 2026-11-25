"""Audit official GEO and Workbench metadata for external cohort eligibility."""

import argparse
from collections import Counter
from datetime import date, datetime
import json
from pathlib import Path
import re

from data_pipeline.download import file_digest
from scripts.metabolic_cmuh_archs4 import CONTROLS, LATEST_INDEX, archs4_series
from scripts.metabolic_cmuh_eligibility import ANNOTATION_FIELDS, PREBULK_ROWS, PREBULK_SHA256, prebulk_overlap


CHECKPOINT_DATE = date(2026, 11, 6)
SEARCH_END = date(2026, 11, 25)
HEART_SERIES = "GSE334029"
HEART_ASSAY = "ST005210"
GEO_TISSUES = {
    "epicardial adipose tissue": "A",
    "left ventricular myocardium (basal anterior)": "M",
}
WORKBENCH_TISSUES = {
    "epicardial adipose tissue": "A",
    "LV myocardium": "M",
}


def geo_date(value):
    return datetime.strptime(value, "Public on %b %d %Y").date()


def values(lines, field):
    prefix = field + " = "
    return [line.removeprefix(prefix) for line in lines if line.startswith(prefix)]


def one_value(lines, field):
    value, = values(lines, field)
    return value


def search_accessions(path):
    result = json.loads(path.read_text())["esearchresult"]
    ids = result["idlist"]
    if (int(result["count"]) != len(ids) or len(set(ids)) != len(ids)
            or any(not re.fullmatch(r"200[0-9]{6}", item) for item in ids)):
        raise ValueError(f"Incomplete or invalid GEO search snapshot: {path.name}")
    return {f"GSE{int(item) - 200000000}" for item in ids}


def screen_geo(folder):
    queries = ("all", "direct", "updated", "positive_before",
               "positive_excluded_after", "positive_in_release_window")
    files = {key: folder / f"geo-esearch-{key}.json" for key in queries}
    results = {key: search_accessions(path) for key, path in files.items()}
    if (results["positive_before"] != {"GSE320365"}
            or results["positive_in_release_window"] != {"GSE320365"}
            or results["positive_excluded_after"]
            or not results["direct"]
            or not results["direct"] <= results["all"]):
        raise ValueError("GEO search controls disagree with the expected release dates")
    records = {}
    hashes = {p.name: file_digest(p) for p in files.values()}
    for accession in sorted(results["direct"] | results["updated"]):
        path = folder / f"{accession}.record.txt"
        lines = path.read_text().splitlines()
        if one_value(lines, "^SERIES") != accession:
            raise ValueError(f"GEO record does not match {accession}")
        released = geo_date(one_value(lines, "!Series_status"))
        if (accession in results["direct"]) != (CHECKPOINT_DATE < released <= SEARCH_END):
            raise ValueError(f"GEO release status conflicts with the release search: {accession}")
        records[accession] = {
            "title": one_value(lines, "!Series_title"),
            "geo_release_date": released.isoformat(),
            "release_query": accession in results["direct"],
            "update_query": accession in results["updated"],
        }
        hashes[path.name] = file_digest(path)
    return {
        "checkpoint_publication_date": CHECKPOINT_DATE.isoformat(),
        "through_date": SEARCH_END.isoformat(),
        "series_in_release_window": len(results["all"]),
        "term_matches_in_release_window": len(results["direct"]),
        "term_matches_in_update_window": len(results["updated"]),
        "records": records,
        "inputs_sha256": hashes,
    }


def heart_rna(path, expected_count):
    content = path.read_text()
    keys, accessions = {}, set()
    for block in content.split("^SAMPLE = ")[1:]:
        accession, *lines = block.splitlines()
        characteristics = dict(item.split(": ", 1) for item in values(lines, "!Sample_characteristics_ch1"))
        key = (characteristics["donor id"], GEO_TISSUES[characteristics["tissue"]])
        if (key in keys or accession in accessions or not re.fullmatch(r"GSM\d+", accession)
                or one_value(lines, "!Sample_geo_accession") != accession
                or f"!Sample_series_id = {HEART_SERIES}" not in lines):
            raise ValueError("Unexpected or repeated cardiac GEO specimen")
        keys[key] = (accession, geo_date(one_value(lines, "!Sample_status")), characteristics)
        accessions.add(accession)
    if len(keys) != expected_count:
        raise ValueError("Cardiac GEO family differs from the series sample listing")
    return keys


def heart_assay(path, expected_count):
    keys, accessions = {}, set()
    for row in json.loads(path.read_text()).values():
        local = re.fullmatch(r"(D\d+)([AM])", row["local_sample_id"])
        factors = dict(item.split(":", 1) for item in row["factors"].split(" | "))
        accession = row["mb_sample_id"]
        if (local is None or local.groups() in keys or accession in accessions
                or row["study_id"] != HEART_ASSAY or not re.fullmatch(r"SA\d+", accession)
                or WORKBENCH_TISSUES[factors["Tissue"]] != local[2]
                or factors["Targeted_metabolomics_QC"] not in {"pass", "fail"}):
            raise ValueError("Unexpected or repeated cardiac Workbench specimen")
        keys[local.groups()] = factors
        accessions.add(accession)
    if len(keys) != expected_count:
        raise ValueError("Cardiac Workbench factors differ from the study sample count")
    return keys


def support(keys):
    tissues = Counter(tissue for _, tissue in keys)
    return {
        "specimens": len(keys),
        "epicardial_adipose": tissues["A"],
        "left_ventricular_myocardium": tissues["M"],
        "donors": len({donor for donor, _ in keys}),
        "donors_with_both": sum(tissue == "A" and (donor, "M") in keys for donor, tissue in keys),
    }


def prebulk_membership(path, candidates):
    if file_digest(path) != PREBULK_SHA256:
        raise ValueError("PreBULK author map does not match the audited release")
    overlap = prebulk_overlap(path, {HEART_SERIES}, candidates)
    if sum(overlap["rows_by_split"].values()) != PREBULK_ROWS:
        raise ValueError("PreBULK author map is incomplete")
    return overlap


def target_coverage(path, analysis_ids, cmuh_eligibility):
    prior = json.loads(cmuh_eligibility.read_text())
    targets = prior["frozen_lipid_coordinate_candidates"]["same_reported_adduct_refmet_ids"]
    if (prior["assay_values_accessed"] is not False or len(set(targets)) != len(targets)
            or not targets or any(not re.fullmatch(r"RM\d+", target) for target in targets)):
        raise ValueError("Expected the CMUH outcome-blind target eligibility report")
    annotations = list(json.loads(path.read_text()).values())
    if not annotations or any(set(row) != ANNOTATION_FIELDS or row["study_id"] != HEART_ASSAY
                              or row["analysis_id"] not in analysis_ids for row in annotations):
        raise ValueError("Unexpected cardiac compound annotation metadata")
    matched = [row for row in annotations if row["refmet_id"] in targets]
    return {
        "annotation_rows_by_analysis": dict(Counter(row["analysis_id"] for row in annotations)),
        "candidate_refmet_ids": targets,
        "refmet_matches": matched,
        "candidate_refmet_ids_without_annotation": sorted(set(targets) - {row["refmet_id"] for row in matched}),
    }


def audit_heart(folder, prebulk, cmuh_eligibility):
    files = {name: folder / name for name in (
        f"{HEART_SERIES}.record.txt", f"{HEART_SERIES}-family-meta.txt", f"{HEART_ASSAY}-summary.json",
        f"{HEART_ASSAY}-factors.json", f"{HEART_ASSAY}-analysis.json", f"{HEART_ASSAY}-target-annotations.json",
        f"{HEART_SERIES}-archs4.json", f"{HEART_SERIES}-archs4-snapshot.json",
        *(f"{accession}-archs4.json" for accession in CONTROLS),
    )}
    series = files[f"{HEART_SERIES}.record.txt"].read_text().splitlines()
    series_ids = values(series, "!Series_sample_id")
    rna = heart_rna(files[f"{HEART_SERIES}-family-meta.txt"], len(series_ids))
    candidates = {accession for accession, _, _ in rna.values()}
    if candidates != set(series_ids):
        raise ValueError("Cardiac GEO series and family accessions disagree")
    summary = json.loads(files[f"{HEART_ASSAY}-summary.json"].read_text())
    assay = heart_assay(files[f"{HEART_ASSAY}-factors.json"], int(summary["number_of_samples"]))
    joined = rna.keys() & assay.keys()
    fields = (("Sex", "Sex"), ("hypertension", "Hypertension"),
              ("coronary artery_disease", "CAD"), ("diabetes", "Diabetes"))
    for key in joined:
        for rna_field, assay_field in fields:
            if rna[key][2][rna_field].replace("not available", "NA") != assay[key][assay_field]:
                raise ValueError("Cardiac specimen join disagrees on public metadata")
    passed = {key for key in joined if assay[key]["Targeted_metabolomics_QC"] == "pass"}
    if any(bool(archs4_series(files[f"{acc}-archs4.json"])) != expected
           for acc, expected in zip(CONTROLS, (True, False), strict=True)):
        raise ValueError("Cardiac ARCHS4 search controls did not verify")
    hits = archs4_series(files[f"{HEART_SERIES}-archs4.json"])
    snapshot = json.loads(files[f"{HEART_SERIES}-archs4-snapshot.json"].read_text())
    if (hits - candidates or set(snapshot["accessions"]) != hits or snapshot["source"] != LATEST_INDEX
            or snapshot["dataset"] != "/meta/samples/geo_accession" or snapshot["n"] != 1133451):
        raise ValueError("Cardiac ARCHS4 search differs from the official snapshot")
    matched_keys = {key for key, (acc, _, _) in rna.items() if acc in hits}
    sample_dates = [released for _, released, _ in rna.values()]
    analyses = json.loads(files[f"{HEART_ASSAY}-analysis.json"].read_text()).values()
    analysis_units = {row["analysis_id"]: row["units"] for row in analyses}
    return {
        "geo_series": HEART_SERIES,
        "geo_series_release": geo_date(one_value(series, "!Series_status")).isoformat(),
        "geo_specimen_release_range": [min(sample_dates).isoformat(), max(sample_dates).isoformat()],
        "geo_specimens_released_by_checkpoint": sum(released <= CHECKPOINT_DATE for released in sample_dates),
        "workbench_study": HEART_ASSAY,
        "workbench_release": summary["release_date"],
        "rna": support(rna),
        "assays": support(assay),
        "joined": support(joined),
        "joined_passing_depositor_targeted_qc": support(passed),
        "workbench_analysis_units": analysis_units,
        "reference_lipid_annotation_coverage": target_coverage(
            files[f"{HEART_ASSAY}-target-annotations.json"], analysis_units.keys(), cmuh_eligibility
        ),
        "archs4_snapshot_metadata_rows": snapshot["n"],
        "archs4_rna_hits": support(matched_keys),
        "archs4_joined_hits": support(matched_keys & joined),
        "archs4_joined_qc_pass_hits": support(matched_keys & passed),
        "published_prebulk_map": prebulk_membership(prebulk, candidates),
        "exact_checkpoint_training_overlap": "unresolved",
        "quantitative_assay_values_accessed": False,
        "inputs_sha256": {**{p.name: file_digest(p) for p in (*files.values(), cmuh_eligibility)},
                          prebulk.name: PREBULK_SHA256},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("metadata", "prebulk", "cmuh-eligibility", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    result = {"geo_screen": screen_geo(args.metadata),
              "cardiac_candidate": audit_heart(args.metadata, args.prebulk, args.cmuh_eligibility)}
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
