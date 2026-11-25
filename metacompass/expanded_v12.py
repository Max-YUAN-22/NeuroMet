"""Freeze the metabolism-focused v1.2 corpus and audit its biological sample scale."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from metacompass.expanded_v11 import build, compare, verify_release
from metacompass.v71_data import json_write


V11_CORE = "a61624437aa3a9164b5cd287220e5807cf369cd812166b5b37577abc777a240f"
V11_ACADEMIC = "46214779c7c5746dc32526158a6f920f584ecdab9e9c9364a5112397e7726080"
VERSION = "MetaCOMPASS_Expanded_Corpus_v1.2"
ASSAY_KEYS = ("metabolite_abundance", "lipid_abundance")
STABLE_ID = re.compile(r"(?i)\b(?:HMDB\d{5,7}|CHEBI:\d+|C\d{5}|MAM\d{5}(?![A-Za-z0-9])|LM[A-Z]{2}\d{8})\b")
SUM_LIPID = re.compile(r"(?i)\b(?:PC|PE|PS|PG|PI|TG|DG|FA|SM|CER|CE)[ (:_-]*\d{1,3}[:_]\d+")


def family(meta):
    endpoint = meta.get("provenance", {}).get("endpoint")
    if endpoint in ASSAY_KEYS:
        return endpoint
    return {"abundance": "metabolite_abundance", "protein": "protein_abundance"}.get(meta["task"], meta["task"]) if endpoint is None else endpoint


def target_annotations(release, name, features, legacy_evidence):
    # Stage a one-row-per-target author descriptor, with ambiguous identities kept separate.
    target_file = next((p / f"{name}.features.tsv" for p in (release / "evidence", legacy_evidence)
                        if p is not None and (p / f"{name}.features.tsv").is_file()), release / "evidence/missing")
    if target_file.is_file():
        annotated = pd.read_csv(target_file, sep="\t", dtype=str).fillna("")
        feature_col = next((c for c in ("feature", "target_id", "label_feature") if c in annotated), None)
        if feature_col is not None and annotated[feature_col].is_unique:
            annotated = annotated.set_index(feature_col).reindex(features).fillna("")
            trusted = annotated.get("identity_status", pd.Series("", index=features)).astype(str)
            verified = annotated.get("canonical_id", pd.Series("", index=features)).astype(str)
            traits = annotated.get("annotation_level", pd.Series("", index=features)).astype(str)
            names = annotated.get("display", pd.Series(features, index=features)).astype(str)
            if "annotation" in annotated:
                data = [json.loads(s) if s else {} for s in annotated.annotation]
                names = [str(row.get("Standardized.name") or row.get("original_name") or "")
                         for row in data]
                traits = []
                for n, row in zip(names, data, strict=True):
                    label = n.strip()
                    confirmed = "confirmed id" in str(row.get("Tags", "")).lower()
                    if not label or label.lower().startswith(("unknown", "unidentified", "without")):
                        traits.append("unidentified")
                    elif confirmed and not re.search(r"[/;|]|^\d+$", label):
                        traits.append("validated named analyte")
                    elif SUM_LIPID.search(label):
                        traits.append("lipid sum composition")
                    else:
                        traits.append("tentative or ambiguous source annotation")
            return verified.where(trusted.eq("verified"), "").to_list(), list(traits), list(names)
    names = [str(k) for k in features]
    # A database-looking token on an unverified source label is only a candidate.
    stable = [n for n in names if STABLE_ID.fullmatch(n)]
    attrs = ["database accession" if n in stable else
             "lipid sum composition" if SUM_LIPID.search(n) else
             "unidentified" if re.match(r"(?i)^(?:unknown|unidentified|feature[_-]?\d|ion:\d)", n) else
             "source feature without verified canonical identifier" for n in names]
    return [""] * len(features), attrs, names


def scale(release, legacy_evidence=None):
    receipt = json.loads((release / "data_inventory.json").read_text())
    manifest = json.loads((release / "prepared/manifest.json").read_text())
    split = pd.read_csv(release / "split_and_dedup.csv", dtype=str).sort_values("rna_row", key=lambda a: a.astype(int))
    donor = split.canonical_donor_sha256.to_numpy()
    fitting = split.split.eq("fitting").to_numpy()
    all_met, fit_met, all_protein, fit_protein = set(), set(), set(), set()
    met_rows, fitting_rows, verified, identified = set(), set(), set(), set()
    shape, details = Counter(), {}
    for name, meta in receipt["assays"].items():
        endpoint = family(meta)
        if endpoint not in (*ASSAY_KEYS, "protein_abundance"):
            continue
        assay = release / "prepared" / f"{name}.npz"
        if not assay.is_file():
            assay = release / "assays" / f"{name}.npz"
        with np.load(assay, allow_pickle=False) as a:
            rows, y = a["rows"], a["targets"]
        observed = np.isfinite(y)
        seen = observed.any(1)
        fit = fitting[rows]
        if endpoint == "protein_abundance":
            all_protein.update(donor[rows[seen]])
            fit_protein.update(donor[rows[seen & fit]])
            continue
        all_met.update(donor[rows[seen]])
        fit_met.update(donor[rows[seen & fit]])
        met_rows.update(rows[seen])
        fitting_rows.update(rows[seen & fit])
        with np.load(release / "sparse" / f"{name}.axes.npz", allow_pickle=False) as d:
            features = d["targets"].astype(str)
        canonical, annotations, names = target_annotations(release, name, features, legacy_evidence)
        support = observed.any(0)
        verified.update(c for c, ok in zip(canonical, support, strict=True) if c and ok)
        for feature, ok in zip(features, support, strict=True):
            if ok and manifest["assay_status"].get(feature) == "mapped":
                chemicals = {m[:8] for m in manifest["assay_mapping"].get(feature, ()) if re.fullmatch(r"MAM\d{5}[a-z]", m)}
                if len(chemicals) == 1:
                    verified.update(chemicals)
        identified.update(n.casefold().strip() for n, a, ok in zip(names, annotations, support, strict=True)
                          if n and ok and a in {"targeted named compound", "validated named analyte"})
        unresolved = sum(ok and a == "unidentified" for a, ok in zip(annotations, support, strict=True))
        unclassified = sum(ok and a not in {"unidentified", "validated named analyte", "targeted named compound",
                                            "database accession", "lipid sum composition"}
                           for a, ok in zip(annotations, support, strict=True))
        details[name] = {"endpoint": endpoint, "paired_profiles": int(seen.sum()),
                         "paired_donors": len(set(donor[rows[seen]])),
                         "fitting_profiles": int((seen & fit).sum()),
                         "observed_features": int(support.sum()),
                         "explicitly_unidentified_features": int(unresolved),
                         "unclassified_features": int(unclassified),
                         "finite_observations": int(observed.sum()),
                         "fitting_observations": int(observed[fit].sum())}
        shape[endpoint] += 1
    return {"labelled_metabolic_donors": len(all_met), "fitting_metabolic_donors": len(fit_met),
            "labelled_metabolic_profiles": len(met_rows), "fitting_metabolic_profiles": len(fitting_rows),
            "RNA_protein_metabolite_shared_donors": len(all_protein & all_met),
            "RNA_protein_metabolite_shared_fitting_donors": len(fit_protein & fit_met),
            "panels_by_endpoint": dict(shape), "verified_deduplicated_canonical_metabolites": len(verified),
            "distinct_high_confidence_author_names_lower_bound": len(identified),
            "explicitly_unidentified_MS_features": sum(p["explicitly_unidentified_features"] for p in details.values()),
            "unclassified_features": sum(p["unclassified_features"] for p in details.values()),
            "finite_observations": sum(p["finite_observations"] for p in details.values()),
            "fitting_observations": sum(p["fitting_observations"] for p in details.values()), "panels": details}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("parent", "root", "output", "report"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--packets", type=Path, nargs="*", default=[])
    p.add_argument("--evidence", type=Path, nargs=2, action="append", default=[])
    p.add_argument("--perturbation", type=Path, nargs=2, action="append", default=[])
    p.add_argument("--ledger", type=Path)
    p.add_argument("--protected-appendix", type=Path)
    p.add_argument("--frozen-v1-evidence", type=Path, help="v1.0 open release directory, for frozen external and feature evidence")
    p.add_argument("--academic", action="store_true")
    a = p.parse_args()
    assets = {str(n): f for n, f in a.evidence}
    legacy = None
    if a.frozen_v1_evidence:
        verify_release(a.frozen_v1_evidence, False)
        legacy = a.frozen_v1_evidence / "evidence"
        for name in ("bezwada_glucose_validation.npz", "scott_tumor_isotope_validation.npz",
                     "nci60_exchange_validation.npz", "ortmayr_intracellular_validation.npz"):
            if name in assets:
                raise ValueError(f"Frozen functional validation asset may not be replaced: {name}")
            assets[name] = legacy / name
        assets.update({p.name: p for p in legacy.glob("PDC*.features.tsv")})
    # v1.0 assay features and immutable functional validation are carried through by source checksum.
    parent_hash = V11_ACADEMIC if a.academic else V11_CORE
    result = build(a.parent, a.root, a.output, a.packets, assets,
                   {str(n): f for n, f in a.perturbation}, a.academic, a.ledger, version=VERSION,
                   parent_version="v1.1", parent_fingerprint=parent_hash, protected_appendix=a.protected_appendix)
    report = compare(a.parent, a.output)
    report["fingerprint"] = result["sha256"]
    report["metabolic_parent"] = scale(a.parent, legacy)
    report["metabolic_v12"] = scale(a.output, legacy)
    json_write(a.report, report)
    print(result["sha256"], report["metabolic_v12"]["finite_observations"])


if __name__ == "__main__":
    main()
