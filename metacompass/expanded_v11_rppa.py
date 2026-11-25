"""Verify RPPA/Xena biospecimen granularity and prepare separate supervised panels."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
import pandas as pd

from data_pipeline.download import file_digest
from metacompass.expanded_registry import key
from metacompass.v71_data import json_write


TCGA = re.compile(
    r"^(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})-([0-9]{2})([A-Z])?(?:-([0-9]{2})([A-Z])?(?:-([A-Z0-9]{4}))?(?:-([0-9]{2}))?)?$")
SOURCE_URL = "https://api.gdc.cancer.gov/data/fcbb373e-28d4-4818-92f3-601ede3da5e1"
TOIL_MAP = "https://github.com/jvivian/ipython_notebooks/blob/master/tcga_rnaseq_analysis/unaligned.tsv"


def barcode(value):
    m = TCGA.fullmatch(str(value).strip().upper())
    if m is None:
        return None
    return m.groups()


def sample_key(record):
    return "-".join(record[:2])


def transform_toil(raw):
    """Convert explicitly documented log2(TPM + .001) into log2(TPM + 1)."""
    x = np.asarray(raw, np.float32)
    if np.isinf(x).any():
        raise ValueError("Infinite Xena source expression")
    with np.errstate(invalid="ignore"):
        tpm = np.exp2(x) - np.float32(.001)
    observed = np.isfinite(x)
    if not np.isfinite(tpm[observed]).all() or np.any(tpm[observed] < -1e-5):
        raise ValueError("Values are inconsistent with UCSC Toil TPM decoding")
    return np.log2(1 + np.maximum(tpm, 0.))


def source_index(toil, assets):
    rna = pd.read_csv(toil, sep="\t", usecols=["barcode", "library_type", "analyte_type", "aliquot_id"],
                      dtype=str).fillna("")
    by_sample = defaultdict(set)
    for row in rna.itertuples(index=False):
        b = barcode(row.barcode)
        if b and row.analyte_type == "RNA" and row.library_type == "RNA-Seq":
            by_sample[sample_key(b)].add(row.barcode)
    gdc = json.loads(assets.read_text())["data"]
    if gdc["pagination"]["total"] != len(gdc["hits"]):
        raise ValueError("Incomplete GDC RPPA manifest")
    gdc_assets = defaultdict(list)
    for item in gdc["hits"]:
        raw = item["file_name"].removesuffix("_RPPA_data.tsv")
        b = barcode(raw)
        if b is None:
            continue
        parents = {obj["entity_submitter_id"] for obj in item.get("associated_entities", [])
                   if obj["entity_type"] == "portion"}
        if b[2] and b[3] and len(parents) == 1 and parents == {f"{sample_key(b)}{b[2]}-{b[3]}"}:
            gdc_assets[raw].append(item)
    return by_sample, gdc_assets


def pairing_level(protein, candidate_rna, exact_gdc_file):
    matches = [barcode(x) for x in candidate_rna]
    if not matches or any(m is None or not m[2] for m in matches) or not protein[2]:
        return "case_sample_type"
    vials = {m[2] for m in matches}
    if len(vials) != 1:
        return "rna_vial_ambiguous"
    if vials != {protein[2]}:
        return "cross_vial"
    portions = {m[3] for m in matches}
    if exact_gdc_file and protein[3] and portions == {protein[3]}:
        return "same_vial_same_portion"
    return "same_vial"


def compare_source_scales(labels, raw_dir, assets, tcpa):
    """Record changes across source processing levels without merging them."""
    rows = []
    matrix = pd.read_csv(labels, sep="\t").set_index("SampleID")
    for path in sorted(raw_dir.glob("*.tsv")):
        hit = assets.get(path.stem)
        if hit is None:
            continue
        expected = hit["md5sum"]
        with path.open("rb") as f:
            actual = hashlib.file_digest(f, "md5").hexdigest()
        if actual != expected:
            raise ValueError(f"Source MD5 mismatch: {path.name}")
        full = hit["file_name"].removesuffix("_RPPA_data.tsv")
        if full not in matrix.index:
            continue
        native = pd.read_csv(path, sep="\t")
        native = native.loc[~native.peptide_target.duplicated(keep=False)].set_index("peptide_target")
        norm = pd.Series(matrix.loc[full].drop("TumorType"), dtype=float)
        overlap = native.index.intersection(norm.index)
        values = np.c_[native.loc[overlap, "protein_expression"].to_numpy(), norm.loc[overlap].to_numpy()]
        valid = np.isfinite(values).all(1)
        if valid.any():
            rows.append({"common_antibody_names": int(valid.sum()),
                         "numerically_equal": int(np.isclose(*values[valid].T, atol=1e-5, rtol=0).sum()),
                         "nonzero_median_absolute_shift": float(np.median(np.abs(np.diff(values[valid], axis=1)))),
                         "file_sha256": file_digest(path)})
    with ZipFile(tcpa) as z:
        if z.testzip() is not None:
            raise ValueError("TCPA RPPA500 ZIP CRC mismatch")
        source = pd.read_csv(z.open("TCPA_TCGA_RPPA500.tsv"), sep="\t")
    return {"GDC_verified_portion_examples": rows, "TCPA_RPPA500_rows": len(source),
            "TCPA_RPPA500_endpoint_count": len(source.columns)-1,
            "TCPA_RPPA500_sha256": file_digest(tcpa),
            "PanCanAtlas_and_TCPA_RPPA500_labels_pooled": False}


def describe_targets(targets, annotation, axis):
    genes = pd.read_csv(annotation, usecols=["gene_name", "ensid"], dtype=str).dropna().drop_duplicates()
    names = genes.loc[~genes.gene_name.duplicated(keep=False)].set_index("gene_name").ensid
    positions = {g: j for j, g in enumerate(axis)}
    out, anchors = [], []
    for t in targets:
        match = re.match(r"^(.+?)_p([STY][0-9][A-Z0-9]*)$", t)
        symbol, site = match.groups() if match else (t, "")
        ensembl = names.get(symbol, "")
        anchors.append(positions.get(ensembl, -1))
        out.append({"target_id": f"TCGA_PanCanAtlas_RPPA/{t}", "published_antibody_name": t,
                    "assay_type": "RPPA", "capture_signal": "phosphorylation_site" if site else "published_antigen",
                    "explicit_site_suffix": site, "exact_gene_symbol_anchor": symbol if ensembl else "",
                    "ensembl_id": ensembl})
    return out, np.asarray(anchors, dtype=np.int64)[:, None]


def prepare(v1, old_validation, labels, toil, gdc, tcpa, annotation, out):
    os.umask(0o077)
    out.mkdir(parents=True, exist_ok=True)
    packets = out / "packets"
    packets.mkdir(exist_ok=True)
    protected = set(pd.read_csv(v1 / "registry/protected_donors.csv").donor_sha256)
    existing = pd.read_csv(v1 / "split_and_dedup.csv", dtype=str)
    v1_donors = set(existing.canonical_donor_sha256)
    frozen_split = existing.drop_duplicates("canonical_donor_sha256").set_index("canonical_donor_sha256").split
    manifest = json.loads((v1 / "prepared/manifest.json").read_text())
    with np.load(old_validation, allow_pickle=False) as f:
        data = dict(f)
    identifiers = data["identifiers"]
    ty = pd.read_csv(labels, sep="\t")
    ty["sample_key"] = [sample_key(b) if (b := barcode(t)) else "" for t in ty.SampleID]
    ty = ty.loc[~ty.sample_key.duplicated(keep=False)].set_index("sample_key").loc[identifiers]
    y = ty[data["protein_features"].tolist()].to_numpy(np.float32)
    if not np.array_equal(y, data["y"], equal_nan=True):
        raise ValueError("Published RPPA labels disagree with the frozen A4 matrix")
    if not np.array_equal(data["observed"], np.isfinite(y)):
        raise ValueError("RPPA A4 observation mask disagrees with the labels")
    by_sample, gdc_assets = source_index(toil, gdc)
    gdc_by_id = {v["file_id"]: v for values in gdc_assets.values() for v in values}
    audit = []
    raw_donors = [f"tumor/{t}" for t in data["donor"]]
    hashes = [key(t) for t in raw_donors]
    for idx, (sid, h, rp_barcode) in enumerate(zip(identifiers, hashes, ty.SampleID, strict=True)):
        source = tuple(sorted(by_sample.get(sid, ())))
        files = gdc_assets.get(rp_barcode, ())
        match = pairing_level(barcode(rp_barcode), source, len(files) == 1)
        old = frozen_split.get(h, "")
        exclude = h in protected or old == "reserved_external"
        audit.append({"identifier": sid, "canonical_donor": raw_donors[idx], "original_RPPA_barcode": rp_barcode,
                      "Toil_source_RNA_candidates": ";".join(source), "GDC_portion_file_count": len(files),
                      "GDC_portion_asset": files[0]["file_id"] if len(files) == 1 else "",
                      "type": match, "protected": exclude, "v1_split": old})
    pd.DataFrame(audit).to_csv(out / "rppa_crosswalk.private.csv", index=False, lineterminator="\n")
    descriptors, anchor = describe_targets(data["protein_features"], annotation, manifest["bulk_axis"])
    pd.DataFrame(descriptors).to_csv(out / "target_descriptors.csv", index=False, lineterminator="\n")
    paired = np.asarray([a["type"] for a in audit])
    safe = np.asarray([not a["protected"] for a in audit])
    strict = np.isin(paired, ["same_vial", "same_vial_same_portion"])
    tracks = {"TCGA_RPPA_Vial": strict, "TCGA_RPPA_WeakPair": ~strict}
    weights = np.asarray([key(d) for d in raw_donors])
    results = {}
    for name, track in tracks.items():
        selected = safe & track & np.isfinite(y).any(1)
        if not selected.any():
            continue
        idx = np.flatnonzero(selected)
        raw = data["rna_native"][idx]
        measured = np.isfinite(raw)
        x = transform_toil(raw)
        if not np.array_equal(measured, np.isfinite(x)):
            raise ValueError("Toil scale transformation altered observability")
        path = packets / f"{name}.npz"
        np.savez_compressed(path, profiles=np.array([f"UCSC_Toil:{t}" for t in identifiers[idx]]),
                            donors=np.asarray(raw_donors)[idx], rna=x, genes=data["genes"],
                            features=np.array([d["target_id"] for d in descriptors]),
                            targets=y[idx], gene_anchor=anchor)
        receipt = {"stage": "A5", "tier": "A", "role": "fit", "task": "protein",
                   "assay_type": "RPPA", "endpoint": "RPPA_antibody_signal", "measured": True, "imputation": "none",
                   "rna_unit": "log2_TPM_plus_1", "label_unit": "PanCanAtlas normalized relative antibody signal",
                   "identity_evidence": "UCSC expression keyed by case and sample type; separate verified common-vial and weak/cross-vial strata.",
                   "pairing_scope": "shared source vial" if name.endswith("_Vial") else "unique case and sample type",
                   "source_batch": "Published SuperCurve, median polishing and replicate-based normalization. "
                                   "Reference controls, per-antibody processing and cross-cohort calibration fixed by data producer. "
                                   "No independent retrospective batch fit. Evaluate RPPA in a separate source-normalized track.",
                   "license_evidence": {"open_TCGA_policy": "https://gdc.cancer.gov/about-gdc/gdc-policies",
                                        "official_data": SOURCE_URL,
                                        "RNA_publication": "https://doi.org/10.1038/nbt.3772",
                                        "author_source_crosswalk": TOIL_MAP},
                   "packet_sha256": file_digest(path),
                   "target_descriptor_sha256": file_digest(out / "target_descriptors.csv")}
        json_write(path.with_suffix(".json"), receipt)
        results[name] = {"profiles": len(idx), "donors": len(set(weights[idx])),
                         "novel_donors": len(set(weights[idx]) - v1_donors),
                         "observations": int(np.isfinite(y[idx]).sum()),
                         "pairing_levels": dict(Counter(paired[idx])),
                         "target_descriptors": len(descriptors),
                         "exact_gene_anchors": int((anchor >= 0).sum())}
    raw_manifest = {"source_PanCanAtlas_sha256": file_digest(labels), "author_mapping_sha256": file_digest(toil),
                    "GDC_file_index_sha256": file_digest(gdc), "v1_A4_RNA_labels_sha256": file_digest(old_validation)}
    audit_report = {"source": raw_manifest,
                    "profile_rows_before_historical_filter": len(audit), "donors_before": len(set(hashes)),
                    "case_donor_overlap_with_v1": len(set(hashes) & v1_donors),
                    "protected_rows_excluded": int((~safe).sum()), "protected_donors_excluded": len(set(weights[~safe])),
                    "exact_GDC_protein_barcode_rows": sum(r["GDC_portion_file_count"]==1 for r in audit),
                    "RNA_aliquot_candidates_available": sum(bool(r["Toil_source_RNA_candidates"]) for r in audit),
                    "paired_aliquot_equivalence": "Different analytes, aliquot equivalence not established",
                    "new_unique_safe_donors": len(set(weights[safe]) - v1_donors),
                    "tracks": results, "source_scale_review": compare_source_scales(labels, out / "raw-examples", gdc_by_id, tcpa)}
    json_write(out / "rppa_audit.json", audit_report)
    print(json.dumps(audit_report, indent=2))
    return audit_report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for option in ("v1", "old_validation", "labels", "toil", "gdc", "tcpa", "annotation", "out"):
        p.add_argument(f"--{option.replace('_','-')}", required=True, type=Path)
    prepare(**vars(p.parse_args()))


if __name__ == "__main__":
    main()
