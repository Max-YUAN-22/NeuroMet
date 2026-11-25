"""Extend immutable v1.0 data and construct nested, frozen comparisons."""
import argparse
import csv
from collections import Counter
import json
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np

from data_pipeline.download import file_digest
from metacompass.expanded_corpus import pack
from metacompass.expanded_registry import csv_write, key
from metacompass.v71_data import json_write


VERSION = "MetaCOMPASS_Expanded_Corpus_v1.1"
V1_CORE = "84211c3c7f7d0a81f64d43d2a8ec5c819d77ad960bfc97b3f95261bf1c863bae"
V1_ACADEMIC = "786748aaefc3bc50ad9dd8e3bb0d7be4e2e4c48d371ed5807f5f79b8c5f12b7f"


def verify_fingerprint(v1, expected):
    record = json.loads((v1 / "fingerprint.json").read_text())
    files = record["file_sha256"]
    digest = key(json.dumps(files, sort_keys=True, separators=(",", ":")))
    if record["sha256"] != digest or digest != expected:
        raise ValueError("The source corpus does not match the expected frozen release")
    for name, checksum in files.items():
        if file_digest(v1 / name) != checksum:
            raise ValueError(f"Frozen parent file changed: {name}")
    return digest


def verify_release(v1, academic):
    return verify_fingerprint(v1, V1_ACADEMIC if academic else V1_CORE)


def build(v1, root, output, extra_packets, attachments, perturbation, academic=False, ledger=None,
          *, version=VERSION, parent_version="v1.0", parent_fingerprint=None, protected_appendix=None):
    os.umask(0o077)
    source_digest = (verify_fingerprint(v1, parent_fingerprint) if parent_fingerprint is not None
                     else verify_release(v1, academic))
    prepared = v1 / "prepared"
    with tempfile.TemporaryDirectory(dir=root) as directory:
        temporary = Path(directory)
        registry = temporary / "registry"
        shutil.copytree(v1 / "registry", registry)
        previous_links = registry / "new_source_links.private.csv"
        registry_name = "v1" if parent_version == "v1.0" else parent_version
        previous_links.rename(registry / f"{registry_name}_source_links.private.csv")
        if protected_appendix:
            with (registry / "protected_donors.csv").open(newline="") as handle:
                blocked = {r["donor_sha256"]: r["reason"] for r in csv.DictReader(handle)}
            with protected_appendix.open(newline="") as handle:
                supplement = {r["sha256"]: r["reason"] for r in csv.DictReader(handle, delimiter="\t")
                              if r["identity_type"] == "canonical_donor"}
            with np.load(prepared / "split.npz", allow_pickle=False) as info:
                if (supplement.keys() - blocked.keys()) & set(info["donor"]):
                    raise ValueError("Newly protected donor appears in the frozen parent RNA. Audit that conflict separately.")
            blocked = supplement | blocked
            csv_write(registry / "protected_donors.csv", ("donor_sha256", "reason"),
                      ({"donor_sha256": k, "reason": v} for k, v in sorted(blocked.items())))
        freeze = json.loads((registry / "freeze.json").read_text())
        freeze["parent_corpus_fingerprint"] = source_digest
        freeze["legacy_manifest_sha256"] = file_digest(prepared / "manifest.json")
        freeze["legacy_split_sha256"] = file_digest(prepared / "split.npz")
        freeze["artifacts"] = {p.name: file_digest(p) for p in registry.glob("*.csv")}
        json_write(registry / "freeze.json", freeze)
        provenance = temporary / "parent_release.json"
        json_write(provenance, {"parent_version": parent_version, "fingerprint": source_digest,
                               "prepared": freeze["legacy_manifest_sha256"], "split": freeze["legacy_split_sha256"]})
        inherited = {p.parent.name: p for p in (v1 / "perturbation").glob("*/conditions.npz")}
        if inherited.keys() & perturbation.keys():
            raise ValueError("A new perturbation source must have a distinct name")
        for path in perturbation.values():
            receipt_file = path.with_name("conditions.json")
            if not receipt_file.exists():
                continue  # Inherited v8-style packets use a separate coverage contract.
            receipt = json.loads(receipt_file.read_text())
            if receipt["sha256"] != file_digest(path) or receipt.get("tier") not in ({"A", "B"} if academic else {"A"}):
                raise ValueError(f"Perturbation checksum or release terms do not match: {path}")
        return pack(prepared, v1 / "assays", registry, ledger or v1, extra_packets, inherited | perturbation,
                    output, academic, attachments | {"parent_release.json": provenance}, version)


def compare(v1, release):
    base = v1 / "prepared"
    with (v1 / "data_inventory.json").open() as stream:
        baseline = json.load(stream)
    after = json.loads((release / "data_inventory.json").read_text())
    with np.load(base / "split.npz", allow_pickle=False) as a, np.load(
            release / "prepared/split.npz", allow_pickle=False) as b:
        n = len(a["row"])
        for field in ("row", "donor", "held"):
            if not np.array_equal(a[field], b[field][:n]):
                raise ValueError("A legacy RNA ordering or outer split changed")
    for filename in ("bulk.npy", "gem.npy", "rna_observed_bits.npy"):
        rna_path = Path(filename) if filename.endswith("bits.npy") else Path("prepared") / filename
        old = np.load(v1 / rna_path, mmap_mode="r")
        new = np.load(release / rna_path, mmap_mode="r")
        if any(not np.array_equal(old[i:i+128], new[i:min(i+128, n)], equal_nan=True) for i in range(0, n, 128)):
            raise ValueError(f"Inherited RNA values or observation bits changed: {filename}")
    with (v1 / "split_and_dedup.csv").open(newline="") as a, (release / "split_and_dedup.csv").open(newline="") as b:
        previous, current = csv.DictReader(a), csv.DictReader(b)
        if any(first != next(current, None) for first in previous):
            raise ValueError("A legacy donor training or holdout partition changed")
    for name in baseline["assays"]:
        try:
            a = next(p / f"{name}.npz" for p in (base, v1 / "assays") if (p / f"{name}.npz").exists())
            b = release / a.relative_to(v1)
        except StopIteration as exc:
            raise ValueError(f"Missing inherited assay {name}") from exc
        with np.load(a, allow_pickle=False) as old, np.load(b, allow_pickle=False) as new:
            if any(not np.array_equal(old[k], new[k], equal_nan=True) for k in ("rows", "targets")):
                raise ValueError(f"Inherited panel row order or raw target values changed: {name}")
    added = {name: x for name, x in after["assays"].items() if name not in baseline["assays"]}
    details = {}
    observations = Counter()
    fitting_observations = Counter()
    for panel, x in added.items():
        endpoint = x.get("provenance", {}).get("endpoint", x["task"])
        observations[endpoint] += x["observations"]
        fitting_observations[endpoint] += x["splits"]["fitting"]["labels"]
        details[panel] = {"endpoint": endpoint, "tier": x["tier"], "rows": x["rows"], "targets": x["targets"],
                          "total_values": x["observations"], "by_split": x["splits"]}
    def fitting_donors(root):
        with (root / "split_and_dedup.csv").open(newline="") as stream:
            return {row["canonical_donor_sha256"] for row in csv.DictReader(stream) if row["split"] == "fitting"}
    before_fit, after_fit = fitting_donors(v1), fitting_donors(release)
    return {"parent_profiles": baseline["rna"]["profiles"], "parent_donors": baseline["rna"]["donors"],
            "profiles": after["rna"]["profiles"], "donors": after["rna"]["donors"],
            "added_profiles": after["rna"]["profiles_added"], "added_donors": after["rna"]["donors_added"],
            "fit_profiles": after["profiles_by_split"]["fitting"],
            "added_fit_profiles": after["profiles_by_split"]["fitting"]-baseline["profiles_by_split"]["fitting"],
            "fit_donors": len(after_fit), "added_fit_donors": len(after_fit - before_fit),
            "all_panels": len(after["assays"]), "inherited_panels_verified_equal": len(baseline["assays"]),
            "additional_observations_by_endpoint": dict(observations),
            "additional_fitting_observations_by_endpoint": dict(fitting_observations),
            "new_panels": details, "split_counts": after["profiles_by_split"],
            "protected_overlap_in_fit": after["protected_donor_overlap_in_fit"]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for option in ("v1", "root", "output"):
        p.add_argument(f"--{option}", type=Path, required=True)
    p.add_argument("--packets", type=Path, nargs="+", required=True)
    p.add_argument("--evidence", type=Path, nargs=2, action="append", default=[])
    p.add_argument("--perturbation", type=Path, nargs=2, action="append", default=[])
    p.add_argument("--academic", action="store_true")
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--ledger", type=Path)
    a = p.parse_args()
    fp = build(a.v1, a.root, a.output, a.packets, {str(k): v for k, v in a.evidence},
               {str(k): v for k, v in a.perturbation}, a.academic, a.ledger)
    report = compare(a.v1, a.output)
    report.update(fingerprint_sha256=fp["sha256"], fingerprinted_files=len(fp["file_sha256"]))
    json_write(a.report, report)
    print(report["fingerprint_sha256"], report["profiles"], report["fit_profiles"])


if __name__ == "__main__":
    main()
