"""Link the reserved CAMP GBM specimen rows to published CPTAC cases before scoring."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from metacompass.v5_data import Cohort, V5Data, _annotation_rows, _clean, _expression_to_axis, rank_targets
from data_pipeline.download import file_digest


def case_ids(value):
    return {s.upper() for s in re.findall(r"C3[LN]-[0-9]{5}(?![0-9])", str(value), re.I)}


def audit(data, root):
    gdc_path = root/"cptac_cases.json"
    cbio_path = root/"gbm_cptac_clinical.tsv"
    if file_digest(cbio_path) != "ee5fa1c23306a2376d605b90cc944114c6676fed93169d8d48c63077d40fba7c":
        raise ValueError("cBioPortal clinical file differs from published LFS object")
    response = json.loads(gdc_path.read_text())["data"]
    hits = response["hits"]
    if len(hits) != response["pagination"]["total"]:
        raise ValueError("Incomplete GDC case index")
    gdc = defaultdict(set)
    brain = set()
    for hit in hits:
        donor = hit["case_id"]
        for alias in [donor, hit["submitter_id"], *[s["submitter_id"] for s in hit.get("samples", [])]]:
            gdc[alias.upper()].add(donor)
        if hit["primary_site"] == "Brain":
            brain.add(donor)
    clinical = pd.read_csv(cbio_path, sep="\t", comment="#", dtype=str)
    clinical = clinical[clinical.ONCOTREE_CODE.eq("GBM")].set_index("SAMPLE_ID",verify_integrity=True)
    file = data.camp_root/"GBM"/"sample_registry.local.csv"
    frame = pd.read_csv(file, dtype=str).fillna("")
    selected = frame.tissue.eq("Tumor") & ~frame.sample_id.isin(data.excluded)
    cohort_ids = []
    for row in frame[selected].itertuples():
        # Perform independent RNA-to-patient and metabolomics-to-GDC lookups.
        patient = clinical.loc[row.RNAID, "PATIENT_ID"]
        metabolite_case = gdc[row.MetabID.upper()]
        if len(metabolite_case) != 1 or gdc[patient.upper()] != metabolite_case or not metabolite_case <= brain:
            raise ValueError("Ambiguous or discordant CAMP→cBioPortal→GDC patient")
        cohort_ids.extend(metabolite_case)
    if len(cohort_ids) != len(set(cohort_ids)) or not cohort_ids:
        raise ValueError("Duplicated or empty GBM donor set")
    protected = set(cohort_ids)
    aliases = {"rna_pretrain": pd.read_csv(data.corpus/"rna_split.local.csv",dtype=str)["case"].tolist()}
    for study in sorted(data.camp_root.iterdir()):
        path = study/"sample_registry.local.csv"
        if study.name != "GBM" and path.exists():
            table = pd.read_csv(path,dtype=str).fillna("")
            aliases[study.name] = table[["RNAID","MetabID","CommonID","ITHID"]].to_numpy().ravel()
    detail = {}
    for source, rows in aliases.items():
        known = set()
        for row in rows:
            for token in {str(row).upper(), *case_ids(row)}:
                known.update(gdc.get(token, set()))
        if protected & known:
            raise ValueError(f"GBM patient present in {source}")
        detail[source] = len(known)
    report = dict(tumors=len(cohort_ids), unique_patient_uuids=len(protected),
                  gdc_cases=len(hits), non_tumor_excluded=int((~frame.tissue.eq("Tumor")).sum()),
                  order_sha256=hashlib.sha256("\n".join(cohort_ids).encode()).hexdigest(),
                  gdc_sha256=file_digest(gdc_path), clinical_sha256=file_digest(cbio_path),
                  manifest_sha256=file_digest(file), gdc_resolved_cases=detail,
                  resolved_cross_release_collisions=0)
    return frame, selected.to_numpy(), report


def cohort(data, scoring=False):
    frame, take, proof = audit(data, Path("data/v6/gdc"))
    folder = data.camp_root/"GBM"
    values = _expression_to_axis(folder, data.axis, frame.rna_unit.iloc[0])[take]
    registry = json.loads((folder/"metabolite_registry.json").read_text())
    features = [r["feature"] for r in registry]
    rows = _annotation_rows(data.camp_root/"source_members"/"PreprocessedData_GBM.xlsx",features)
    identifiers = [{_clean(v) for v in rows[f].get("H_MetabolonID",[]) if _clean(v)} for f in features]
    unique = [next(iter(s)) if len(s)==1 else None for s in identifiers]
    counts = Counter(unique)
    # Fill missing vendor IDs only through a unique, identifier-supported biochemical parent.
    # A fallback must never override or duplicate a vendor target in this assay.
    parent_keys = defaultdict(set)
    for target in data.targets.values():
        if target["gem_parent"]:
            parent_keys[target["gem_parent"]].add(target["identity_key"])
    direct = ["camp:"+s if s and counts[s]==1 else "" for s in unique]
    reserved = set(direct)
    fallback = []
    for item, vendor in zip(registry, unique):
        candidates = parent_keys[item.get("gem_parent","")] if item.get("status")=="matched_identifier" and not vendor else set()
        fallback.append(next(iter(candidates)) if len(candidates)==1 and not candidates & reserved else "")
    substitutions = Counter(fallback)
    keys = tuple(v or (k if k and substitutions[k]==1 else "camp-local:GBM:"+f)
                 for f,v,k in zip(features,direct,fallback))
    y = None
    group = np.repeat("GBM", len(values))
    if scoring:
        with np.load(folder/"metabolite.local.npz") as a:
            y = a["value"][take].astype("f")
            if not np.array_equal(np.isfinite(y), a["observed"][take]):
                raise ValueError("GBM label mask mismatch")
        y = rank_targets(y, group)
    return Cohort("GBM","GBM",frame.loc[take,"sample_id"].to_numpy(),group,values,y,keys,tuple(features),
                  {"case_linkage":proof["order_sha256"],"rna":file_digest(folder/"rna.local.npz")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    data = V5Data("data/v3")
    _, _, proof = audit(data,Path("data/v6/gdc"))
    sample = cohort(data)
    proof["chemistry_registry"] = dict(total=len(sample.target_keys),resolved_cross_study_keys=sum(not k.startswith("camp-local:GBM:") for k in sample.target_keys))
    args.out.write_text(json.dumps(proof,indent=2)+"\n")
