"""Verify the original v1.2 replay assets against published PR #26 receipts."""

import hashlib
import json
from pathlib import Path

import numpy as np

from data_pipeline.download import file_digest
from metacompass.metabolic_bulkformer_cache import KIND
from metacompass.v8_upstream import CHECKPOINT, WEIGHTS


EVIDENCE = Path(__file__).resolve().parents[1] / "docs/metabolic-performance-results"


def read_json(path):
    return json.loads(path.read_text())


def evidence():
    archive = read_json(EVIDENCE / "round2/nested-bulkformer.json")
    formal = read_json(EVIDENCE / "results/legacy-statistical-and-external.json")["baseline_summary"]
    run = read_json(EVIDENCE / "results/program-curves/omniple-metabolic-program-pilot-3019-1.json")
    data = run["met/fine-tune"]["configuration"]["data"]
    if (archive["scope_sha256"] != formal["scope_sha256"] or formal["scope_sha256"] != data["scope"]
            or formal["manifest_sha256"] != data["prepared"] or formal["split_sha256"] != data["split"]
            or formal["strata_sha256"] != data["strata"] or set(formal["panels"]) != set(archive["panels"])):
        raise ValueError("Published v1.2 receipts disagree")
    return archive, formal, data["protected_registry"]


def check_file(path, expected):
    if path is None or not path.is_file():
        return {"status": "missing", "expected_sha256": expected}
    actual = file_digest(path)
    return {"status": "verified" if actual == expected else "different", "expected_sha256": expected,
            "observed_sha256": actual}


def cache_audit(frozen, packet, archive, formal):
    receipt_path = frozen / "completed.json"
    values, rows = (frozen / name for name in ("pooled.npy", "rows.npy"))
    original = archive["frozen_sources"]
    if not receipt_path.is_file():
        return {"status": "missing", "reason": "Missing BulkFormer cache receipt"}
    if not values.is_file() or not rows.is_file():
        return {"status": "missing", "reason": "Missing BulkFormer arrays"}
    receipt = read_json(receipt_path)
    if (receipt.get("weight_sha256") != WEIGHTS or original["weight_sha256"] != WEIGHTS
            or receipt.get("upstream", {}).get("checkpoint") != CHECKPOINT
            or receipt.get("upstream", {}).get("trainable_parameters") != 0
            or receipt.get("width") != original["width"] or receipt.get("pooling") != original["pooling"]
            or receipt.get("numeric") != original["numeric"]):
        return {"status": "different", "reason": "BulkFormer checkpoint or pooling differs"}
    report = {"source": "regenerated" if receipt.get("kind") == KIND else "archived",
              "features": check_file(values, receipt.get("feature_sha256"))}
    if report["source"] == "regenerated":
        fingerprints = {"scope_sha256": formal["scope_sha256"], "bulk_sha256": formal["bulk_sha256"],
                        "prepared_manifest_sha256": formal["manifest_sha256"], "donor_split_sha256": formal["split_sha256"]}
        report["rows"] = check_file(rows, receipt.get("rows_sha256"))
        report["status"] = "verified" if (all(receipt.get(k) == v for k, v in fingerprints.items())
            and all(report[x]["status"] == "verified" for x in ("features", "rows"))) else "different"
    else:
        report["packet"] = check_file(packet, original["input_sha256"])
        report["status"] = report["packet"]["status"]
        if any(receipt.get(k) != original[k] for k in ("input_sha256", "feature_sha256", "profiles")):
            report["status"] = "different"
        if report["status"] == "verified":
            with np.load(packet, allow_pickle=False) as source:
                aligned = np.array_equal(source["row"], np.load(rows, allow_pickle=False))
            if not aligned or report["features"]["status"] != "verified":
                report["status"] = "different"
    return report


def audit(release, scope, frozen, legacy_packet=None, *, reference=None):
    archive, formal, protected_hash = evidence() if reference is None else reference
    prepared = release / "prepared"
    checks = {
        "scope_contract": check_file(scope / "contract.json", formal["scope_sha256"]),
        "target_strata": check_file(scope / "target_strata.json", formal["strata_sha256"]),
        "prepared_manifest": check_file(prepared / "manifest.json", formal["manifest_sha256"]),
        "donor_split": check_file(prepared / "split.npz", formal["split_sha256"]),
        "prepared_rna": check_file(prepared / "bulk.npy", formal["bulk_sha256"]),
        "protected_registry": check_file(release / "registry/protected_donors.csv", protected_hash),
    }
    coverage = release / "assays/coverage.json"
    checks["added_assay_ledger"] = {"status": "missing"}
    if coverage.is_file():
        linked = read_json(coverage).get("prepared_rna_sha256") == formal["manifest_sha256"]
        checks["added_assay_ledger"] = {"status": "verified" if linked else "different",
                                         "observed_sha256": file_digest(coverage)}
    manifest = read_json(prepared / "manifest.json") if checks["prepared_manifest"]["status"] == "verified" else None
    assays = {}
    for panel, details in formal["panels"].items():
        if manifest is None:
            choices = (prepared / f"{panel}.npz", release / "assays" / f"{panel}.npz")
            path = next((p for p in choices if p.is_file()), None)
        else:
            path = (prepared if panel in manifest["sources"] else release / "assays") / f"{panel}.npz"
        assays[panel] = check_file(path, details["assay_sha256"])
    cache = cache_audit(frozen, legacy_packet, archive, formal)
    ready = all(check["status"] == "verified" for check in (*checks.values(), *assays.values(), cache))
    return {"scope_sha256": formal["scope_sha256"], "ready": ready, "files": checks, "panel_files": assays,
            "frozen_cache": cache, "assay_arrays_decoded": False}


def check_panel(panel, original):
    positions = hashlib.sha256(panel.targets.astype("<i8").tobytes()).hexdigest()
    if (positions != original["probe_sha256"] or panel.assay_sha256 != original["assay_sha256"]
            or len(panel.fit_donors) != original["fit_profiles"] or len(set(panel.fit_donors)) != original["fit_donors"]
            or panel.task != original["task"] or len(panel.dev_donors)):
        raise ValueError(f"Original fitting panel differs for {panel.name}")
