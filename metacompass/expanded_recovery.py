"""Convert previously absent, source-verified DepMap RNA joins into fit-eligible packets."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from data_pipeline.download import file_digest
from metacompass.expanded_registry import key
from metacompass.v71_data import json_write


PANELS = {"ProCan": ("protein", "DIA-MS relative protein abundance"),
          "PRISM": ("drug", "PRISM viability log2 fold change")}


def prepare(root, registry, out):
    report = json.loads((root / "coverage.json").read_text())
    provenance = json.loads((root / "provenance.json").read_text())
    if report["source_release"]["cellosaurus_status"] != "verified":
        raise ValueError("Source crosswalk lacks a verified Cellosaurus register")
    protected = set(pd.read_csv(registry / "protected_donors.csv").donor_sha256)
    ledger = pd.read_csv(root / "assay_link_audit.csv", dtype=str).fillna("")
    frozen = pd.read_csv(registry / "profiles.csv", dtype=str)
    existing = set(frozen.profile_sha256)
    out.mkdir(parents=True, exist_ok=True)
    overall = {}
    for name, (task, unit) in PANELS.items():
        folder = root / "candidate_open" / name / "candidate_open"
        path = folder / "candidate.npz"
        receipt = json.loads((folder / "candidate.json").read_text())
        if (receipt["external_donor_hits"] or receipt["rna_license"] != "CC-BY-4.0"
                or receipt["assay_license"] != "CC-BY-4.0"
                or receipt["candidate_sha256"] != file_digest(path)):
            raise ValueError(f"Candidate matrix is not source-cleared: {name}")
        with np.load(path, allow_pickle=False) as f:
            data = dict(f)
        index = data["label_rows"]
        raw_profiles = [str(p).removeprefix("DepMap_24Q2:") for p in data["profiles"][index]]
        raw_donors = data["donors"][index]
        identities = list(zip(raw_donors, raw_profiles, strict=True))
        if len(set(identities)) != len(identities) or len(set(raw_donors)) != len(raw_donors):
            raise ValueError(f"Duplicate or inconsistent biological labels in {name}")
        actual = ledger.loc[ledger.cohort.eq(name) & ledger.status.eq("candidate_open")]
        evidence = set(zip(actual.donor, actual.model, strict=True))
        if set(identities) != evidence or any(key(d) in protected for d in raw_donors):
            raise ValueError(f"Identity evidence or protected block disagrees for {name}")
        reuse = np.array([key(f"{d}/{p}") in existing for d, p in identities])
        label = f"{name}_recovered"
        destination = out / f"{label}.npz"
        np.savez_compressed(destination, profiles=np.asarray(raw_profiles), donors=raw_donors,
                            targets=data["labels"], features=data["label_features"], rna=data["rna"][index],
                            genes=data["genes"], reuse_rna=reuse)
        sources = [p for n, p in provenance.items() if n.lower().startswith(name.lower())
                   or n.startswith("OmicsExpression") or n == "Model.csv"]
        meta = {"stage": "A5", "tier": "A", "role": "fit", "task": task, "measured": True,
                "imputation": "none", "assay_unit": unit, "rna_unit": "log2_TPM_plus_1",
                "uses_registered_rna": bool(reuse.any()),
                "license_evidence": [{"url": r["url"], "license": r["license"], "sha256": r["sha256"]}
                                     for r in sources],
                "identity_evidence": "Release-backed exact DepMap ACH / donor, CMP and Cellosaurus audit, "
                                     "old assay and donor-fold deduplication with frozen holdout exclusion.",
                "packet_sha256": file_digest(destination), "profiles": len(identities),
                "profiles_reusing_registered_rna": int(reuse.sum()),
                "finite_labels": int(np.isfinite(data["labels"]).sum())}
        json_write(destination.with_suffix(".json"), meta)
        overall[label] = meta
    json_write(out / "recovered.json", overall)
    return overall


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "registry", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    print(json.dumps(prepare(**vars(p.parse_args())), indent=2))


if __name__ == "__main__":
    main()
