"""Audit availability of CMUH RNA accessions in the public ARCHS4 search index."""

import argparse
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path
import re
from xml.etree import ElementTree

from data_pipeline.download import file_digest
from scripts.metabolic_cmuh_audit import CROSSWALK_SHA256, RNA_SOURCES, geo_samples


SEARCH = "https://maayanlab.cloud/sigpy/meta/quicksearch"
LATEST_INDEX = "https://s3.k8s.maayanlab.cloud/archs4/files/human_gene_v2.latest.h5"
CONTROLS = ("GSE30017", "GSE000000000")


def archs4_series(path):
    data = json.loads(path.read_text())
    samples = set(data["samples"])
    if (data["species"] != "human" or data["series_count"] != int(bool(samples))
            or len(samples) != len(data["samples"]) or any(not re.fullmatch(r"GSM\d+", item) for item in samples)):
        raise ValueError(f"Unexpected human ARCHS4 series response: {path}")
    return samples


def geo_alias_summary(path, verified_samples, sra=None):
    with gzip.open(path, "rt") as source:
        content = source.read()
    projects = set(re.findall(r"!Series_relation = BioProject: .*?/(PRJNA\d+)\b", content))
    records = {}
    for block in content.split("\n^SAMPLE = ")[1:]:
        sample, _, body = block.partition("\n")
        biosample = set(re.findall(r"!Sample_relation = BioSample: .*?/(SAMN\d+)\b", body))
        experiments = set(re.findall(r"!Sample_relation = SRA: .*?(SRX\d+)\b", body))
        if sample in records or len(biosample) != 1 or len(experiments) != 1:
            raise ValueError("GEO expected one distinct biological and sequencing alias per accession")
        records[sample] = (next(iter(biosample)), next(iter(experiments)))
    if set(records) != set(verified_samples) or len(projects) != 1:
        raise ValueError("GEO aliases cannot be linked to the complete series")
    biosamples, experiments = zip(*records.values(), strict=True)
    if len(set(biosamples)) != len(records) or len(set(experiments)) != len(records):
        raise ValueError("Multiple GEO accessions share the same biological or sequencing alias")
    project = next(iter(projects))
    result = {"bioproject": project, "unique_biosamples": len(records), "unique_sra_experiments": len(records)}
    if sra is not None:
        result["ncbi_sra"] = ncbi_run_summary(sra, project, records)
    return result


def ncbi_run_summary(folder, project, expected):
    observed, dates, runs, hashes = {}, [], set(), {}
    for path in sorted(folder.glob(f"{project}-ncbi-sra-*.xml")):
        for panel in ElementTree.parse(path).iter("EXPERIMENT_PACKAGE"):
            sample = panel.find("SAMPLE")
            experiment = panel.find("EXPERIMENT").attrib["accession"]
            name = sample.attrib["alias"]
            bio, = [x.text for x in sample.iter("EXTERNAL_ID") if x.attrib["namespace"] == "BioSample"]
            run, = panel.iter("RUN")
            accession, published = run.attrib["accession"], run.attrib["published"]
            if (name in observed or accession in runs or run.attrib["is_public"] != "true"
                    or not re.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}", published)):
                raise ValueError("Unexpected repeated or nonpublic NCBI sequencing accession")
            observed[name] = (bio, experiment)
            dates.append(published)
            runs.add(accession)
        hashes[path.name] = file_digest(path)
    if observed != expected:
        raise ValueError("NCBI SRA metadata do not reproduce the GEO specimen aliases")
    return {"runs": len(runs), "published_time_range": [min(dates), max(dates)], "input_sha256": hashes}


def audit(cmuh, index, sra=None, snapshot=None):
    crosswalk = cmuh / "sample_crosswalk_public.csv"
    if file_digest(crosswalk) != CROSSWALK_SHA256:
        raise ValueError("CMUH author crosswalk differs from the audited release")
    with crosswalk.open(newline="") as source:
        rows = list(csv.DictReader(source))
    series_report, input_hashes, paired = {}, {crosswalk.name: CROSSWALK_SHA256}, defaultdict(list)
    all_hits = set()
    for positive, control in zip((True, False), CONTROLS, strict=True):
        path = index / f"{control}.json"
        if bool(archs4_series(path)) != positive:
            raise ValueError("ARCHS4 positive or negative control did not verify")
        input_hashes[path.name] = file_digest(path)

    for tissue, (_, series, _, geo_tissue) in RNA_SOURCES.items():
        path, soft = index / f"{series}.json", cmuh / f"{series}.soft.gz"
        geo, status = geo_samples(soft, series, geo_tissue)
        members = [r for r in rows if r["tissue_type"] == tissue and r["has_transcriptome"] == "Y"]
        if set(geo) != {r["transcriptome_gsm"] for r in members} or len(geo) != len(members):
            raise ValueError("GEO and CMUH author accessions disagree")
        found = archs4_series(path)
        if found - geo.keys():
            raise ValueError(f"ARCHS4 returned unrelated accessions for {series}")
        all_hits.update(found)
        linked = [r for r in members if r["has_lipidomics"] == "Y"]
        for row in linked:
            paired[row["anonymized_patient_id"]].append(row["transcriptome_gsm"] in found)
        series_report[series] = {"geo_public_status": status, "geo_rna_samples": len(geo), "archs4_hits": len(found),
                                 "lipidomics_linked": len(linked),
                                 "linked_archs4_hits": sum(row["transcriptome_gsm"] in found for row in linked),
                                 **geo_alias_summary(soft, geo, sra)}
        input_hashes.update({p.name: file_digest(p) for p in (path, soft)})

    versions = index / "versions.json"
    version = max((v for v in json.loads(versions.read_text())["versionfiles"]
                   if v["species"] == "human" and v["data_level"] == "gene"), key=lambda r: r["id"])
    input_hashes[versions.name] = file_digest(versions)
    snapshot_comparison = None
    if snapshot is not None:
        checked = json.loads(snapshot.read_text())
        if (checked["n"] != version["samples"] or checked["source"] != LATEST_INDEX
                or checked["dataset"] != "/meta/samples/geo_accession"
                or set(checked["accessions"]) != all_hits or len(checked["accessions"]) != len(all_hits)):
            raise ValueError("ARCHS4 snapshot sample index contradicts the live search")
        snapshot_comparison = {"source": checked["source"], "field": checked["dataset"], "scanned": checked["n"],
                               "same_candidate_accessions_as_live_index": True}
        input_hashes[snapshot.name] = file_digest(snapshot)
    return {"source": SEARCH, "latest_gene_download_record": version, "snapshot_comparison": snapshot_comparison,
            "series": series_report, "cohort_rna_specimens": sum(r["geo_rna_samples"] for r in series_report.values()),
            "public_archs4_index_hits": sum(r["archs4_hits"] for r in series_report.values()),
            "linked_specimens": sum(map(len, paired.values())), "linked_archs4_hits": sum(sum(x) for x in paired.values()),
            "linked_donors": len(paired), "linked_donors_with_archs4_hit": sum(any(x) for x in paired.values()),
            "both_tissue_donors_with_both_hits": sum(len(x) == 2 and all(x) for x in paired.values()),
            "checkpoint_specific_pretraining_overlap": "unresolved", "assay_values_accessed": False,
            "inputs_sha256": input_hashes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cmuh", "index", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--sra", type=Path)
    parser.add_argument("--snapshot", type=Path)
    args = parser.parse_args()
    result = audit(args.cmuh, args.index, args.sra, args.snapshot)
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
