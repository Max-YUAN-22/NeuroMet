"""Audit source-collection overlap for the exact archived BulkFormer release."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

from data_pipeline.download import file_digest
from metacompass.v8_upstream import CHECKPOINT, WEIGHTS


HISTORICAL = "bd01091143b52a82eb7d9b77b1dda2d75297c2cf"
FINAL = "cec8b90587691341f44e9ac6b46ce18c82c60bcd"
EPOCH19 = "latest-20261104-epoch19-update140885"
SOURCE_PATTERN = (
    r"The corpus contains ([\d,]+) profiles after source processing: "
    r"([\d,]+) ARCHS4, ([\d,]+) DiSignAtlas, ([\d,]+) GDC and ([\d,]+) GTEx\."
)


def upstream_file(repository, commit, path):
    return subprocess.run(["git", "-C", str(repository), "show", f"{commit}:{path}"], check=True,
                          stdout=subprocess.PIPE).stdout


def source_partition(card, config):
    match = re.search(SOURCE_PATTERN, card)
    if match is None:
        raise ValueError("Historical model card lacks the documented source breakdown")
    total, *counts = [int(value.replace(",", "")) for value in match.groups()]
    sources = dict(zip(("ARCHS4", "DiSignAtlas", "GDC", "GTEx"), counts, strict=True))
    sizes = {name: config[f"{name}_samples"] for name in ("train", "id_validation", "ood_validation")}
    if total != sum(sources.values()) or total != sum(sizes.values()):
        raise ValueError("Corpus and split sizes disagree across the historical card and training config")
    outside = total - sizes["train"]
    bounds = {name: [max(0, count - outside), min(count, sizes["train"])] for name, count in sources.items()}
    return {"total_profiles": total, "source_counts": sources, "split_counts": sizes,
            "conditional_training_count_bounds_by_source": bounds}


def audit(upstream, training_config, skcm_trace):
    card = upstream_file(upstream, HISTORICAL, "docs/models/latest.md")
    config = upstream_file(upstream, HISTORICAL, "configs/latest_training.json")
    old = json.loads(upstream_file(upstream, FINAL, f"model/downloads/archive/{EPOCH19}.json"))
    new = json.loads(upstream_file(upstream, FINAL, "model/downloads/latest.json"))
    declared = hashlib.sha256(config).hexdigest()
    if (old["checkpoint_id"] != EPOCH19 or new["checkpoint_id"] != CHECKPOINT
            or new["downloads"]["model.pt"]["sha256"] != WEIGHTS
            or old["downloads"]["model.pt"]["sha256"] == WEIGHTS
            or len({declared, file_digest(training_config), old["downloads"]["training_config.json"]["sha256"],
                    new["downloads"]["training_config.json"]["sha256"]}) != 1):
        raise ValueError("The historical and final BulkFormer release provenance does not match")

    skcm = json.loads(skcm_trace.read_text())
    trace = skcm["specimen_trace"]
    joins = trace["common_specimen_file_joins"]
    if (skcm["assay_and_rna_arrays_decoded"] or joins <= 0 or any(
            panel["gdc_project_and_sample_type"] != {"CPTAC-3 / Primary Tumor": joins}
            for panel in trace["studies"].values())):
        raise ValueError("Unexpected SKCM public metadata trace")
    return {"final_checkpoint": CHECKPOINT, "prior_checkpoint": EPOCH19,
            "historical_source_card_commit": HISTORICAL, "final_checkpoint_release_commit": FINAL,
            "historical_source_card_sha256": hashlib.sha256(card).hexdigest(), "shared_training_config_sha256": declared,
            "historical_config_identical_in_both_releases": True,
            "historical_documented_corpus": source_partition(card.decode(), json.loads(config)),
            "archive_skcm_source_collection_overlap": {
                "collection": "GDC", "project": "CPTAC-3", "candidate_skcm_rna_files": joins,
                "candidate_donors": trace["common_distinct_donors"], "metadata_receipt_sha256": file_digest(skcm_trace),
                "exact_fitting_membership_verified": trace["archived_fit_membership_verified"],
            },
            "exact_checkpoint_training_membership_verified": False,
            "epoch20_source_roster_verified_identical_to_epoch19": False,
            "assay_and_rna_arrays_decoded": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("upstream", "training-config", "skcm-trace", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    audit_receipt = audit(args.upstream, args.training_config, args.skcm_trace)
    with args.out.open("x") as handle:
        handle.write(json.dumps(audit_receipt, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
