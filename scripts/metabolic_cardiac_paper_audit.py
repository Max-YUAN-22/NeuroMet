"""Match cardiac transfer accessions to the author-released PreBULK map."""

import argparse
import json
from pathlib import Path
import re

from data_pipeline.download import file_digest
from metacompass.metabolic_cardiac_transfer import query_roster, registered, verify
from metacompass.metabolic_heart_kernel import RNA_META, protocol, roster
from scripts.metabolic_cmuh_eligibility import PREBULK_ROWS, PREBULK_SHA256, prebulk_overlap
from scripts.metabolic_external_cohort_audit import one_value


def specimen_aliases(path, samples, series):
    records = {}
    for block in path.read_text().split("^SAMPLE = ")[1:]:
        accession, *lines = block.splitlines()
        if accession not in samples:
            continue
        relations = set(re.findall(r"\b(?:SAMN|SRX)\d+\b", "\n".join(
            line for line in lines if line.startswith("!Sample_relation = "))))
        if (accession in records or f"!Sample_series_id = {series}" not in lines or len(relations) != 2
                or {tag[:3] for tag in relations} != {"SAM", "SRX"}):
            raise ValueError(f"Ambiguous RNA provenance in {series}")
        records[accession] = relations, one_value(lines, "!Sample_status")
    aliases = {alias for relations, _ in records.values() for alias in relations}
    if records.keys() != samples or len(aliases) != 2 * len(samples):
        raise ValueError(f"Incomplete or shared RNA aliases in {series}")
    return aliases, sorted({status for _, status in records.values()})


def audit(washington, query, prebulk, washington_spec, query_spec):
    protocol(washington_spec, washington)
    registered(query_spec, query)
    verify(prebulk, PREBULK_SHA256)
    rna, _, matched = roster(washington)
    sydney, _ = query_roster(query)
    sources = [("GSE334029", washington / RNA_META, {rna[key][0] for key in matched if key[1] == "M"}, 28),
               ("GSE263566", query / "GSE263566-samples.txt", {r["geo"] for r in sydney.values()}, 16)]
    results = {}
    for series, path, samples, expected in sources:
        if len(samples) != expected:
            raise ValueError(f"Unexpected cardiac fitting or query roster for {series}")
        aliases, public = specimen_aliases(path, samples, series)
        hits = prebulk_overlap(prebulk, {series}, samples | aliases)
        if sum(hits["rows_by_split"].values()) != PREBULK_ROWS:
            raise ValueError("Author's PreBULK map is incomplete")
        results[series] = {"geo_samples": len(samples), "biological_and_sra_aliases": len(aliases),
                           "geo_status_dates": public, "metadata_sha256": file_digest(path), **hits}
    return {"prebulk_sha256": PREBULK_SHA256, "accession_audit": results,
            "audit_scope": "Direct accession matches in the original PreBULK map",
            "excludes_undocumented_cross_accession_duplicate_donors": False,
            "audits_bulkformer_latest_training_membership": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("washington", "query", "prebulk", "washington-spec", "query-spec", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = vars(parser.parse_args())
    path = args.pop("out")
    report = audit(**args)
    with path.open("x") as handle:
        handle.write(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
