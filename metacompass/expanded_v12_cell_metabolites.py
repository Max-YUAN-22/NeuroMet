"""Recover source-measured cell-line panels and retain their original missingness."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from data_pipeline.download import file_digest
from metacompass.expanded_cell_lines import CHERKAOUI, DEPMAP_RNA, assay_rows, read_cmp_rna
from metacompass.expanded_registry import key
from metacompass.v71_data import json_write
from metacompass.v7_data import align, gene_catalog, read_aligned_csv
from metacompass.v8_optimization import internal_donor_mask


SOURCE = {
    "CCLE_metabolomics": "https://doi.org/10.1038/s41591-019-0404-8",
    "Cherkaoui": "https://doi.org/10.15252/msb.202211033",
}


def target_axis(workbook, features, cohort):
    if cohort == "CCLE_metabolomics":
        polar = pd.read_excel(workbook, "1-LC-MS parameters (polar)")["Name"].dropna()
        lipids = pd.read_excel(workbook, "1-LC-MS parameters (lipid)")["Lipid"].dropna()
        f = pd.DataFrame({"feature": features})
        f["panel"] = np.select([f.feature.isin(lipids), f.feature.isin(polar)],
                               ["lipid_abundance", "metabolite_abundance"], default="unclassified")
        f["annotation_level"] = np.select(
            [f.panel.eq("metabolite_abundance"), f.panel.eq("lipid_abundance")],
            ["targeted named compound", "targeted lipid sum composition"], default="unclassified source label")
        f["display"] = f.feature
    else:
        ion = pd.read_excel(workbook, "ions").set_index("ionIdx", verify_integrity=True)
        f = ion.reindex([int(s.removeprefix("ion:")) for s in features]).reset_index()
        if f.ionMz.isna().any():
            raise ValueError("Missing source annotation for active FIA-MS ion")
        f["feature"] = features
        f["panel"] = "metabolite_abundance"
        f["display"] = f["Top annotation name"].fillna("")
        f["annotation_level"] = np.where(f.display.ne(""), "tentative exact-mass match", "unidentified MS feature")
    return f


def select_profiles(group, parent, axis, original, cmp_archive):
    indexed = pd.read_csv(parent / "split_and_dedup.csv", dtype={"rna_row": int}).set_index("profile_sha256")
    # Preserve the exact existing input profile whenever the assay model has one.
    profiles = indexed.index.to_series().to_dict()
    aliases = {}
    for name in ("new_source_links.private.csv", "v1_source_links.private.csv", "v1.1_source_links.private.csv"):
        path = parent / "registry" / name
        if path.exists():
            crosswalk = pd.read_csv(path, usecols=["profile_id", "canonical_donor"], dtype=str)
            for record in crosswalk.drop_duplicates().itertuples(index=False):
                p = key(f"{record.canonical_donor}/{record.profile_id}")
                if p in profiles:
                    aliases[p] = record.profile_id
    has = set(indexed.index)
    dep_candidates = group.loc[group.rna_source.eq("DepMap_24Q2")]
    has_registered = {r.rna_profile for r in dep_candidates.itertuples(index=False)
                      if key(f"{r.donor}/{r.model}") in has or key(f"{r.donor}/{r.rna_profile}") in has}
    dep_dir = original / "data/v3/source/ccle"
    dep = None
    if set(dep_candidates.rna_profile) - has_registered:
        counts = read_aligned_csv(dep_dir / DEPMAP_RNA, gene_catalog(original), axis)
        dep = pd.DataFrame(align(counts, axis), index=counts.index, columns=axis)
    cmp_ids = set(group.loc[group.rna_source.eq("CMP_20260323"), "sidm"])
    cmp_counts, _ = read_cmp_rna(cmp_archive, cmp_ids, axis) if cmp_ids else (pd.DataFrame(), {})
    bulk = np.load(parent / "prepared/bulk.npy", mmap_mode="r")
    results = {}
    for r in group.itertuples(index=False):
        profile = r.model if r.rna_source == "DepMap_24Q2" and key(f"{r.donor}/{r.model}") in has else r.rna_profile
        signature = key(f"{r.donor}/{profile}")
        if signature in has:
            row = int(indexed.at[signature, "rna_row"])
            values = np.asarray(bulk[row])
            profile = aliases.get(signature, profile)
            split = indexed.at[signature, "split"]
        elif r.rna_source == "DepMap_24Q2" and dep is not None and r.model in dep.index:
            row, split, values = -1, "", dep.loc[r.model].to_numpy(np.float32)
        elif r.rna_source == "CMP_20260323":
            identity = tuple(r.rna_profile.split(":")[1:])
            if identity not in cmp_counts.index:
                continue
            row, split = -1, ""
            values = np.log2(1 + cmp_counts.loc[identity].reindex(axis).to_numpy(np.float32))
        else:
            continue
        if np.isinf(values).any() or np.nanmin(values) < 0 or np.isfinite(values).mean() < .85:
            continue
        if not split:
            d = key(r.donor)
            prior = indexed.loc[indexed.canonical_donor_sha256.eq(d), "split"].unique()
            if len(prior) > 1:
                raise ValueError("An inherited donor crosses partitions")
            if len(prior):
                split = prior[0]
            else:
                outer = np.array([int(d[:2], 16) < 51])
                inner = internal_donor_mask([d], outer)
                split = "outer_development" if outer[0] else "inner_validation" if inner[0] else "fitting"
        results[r.assay_row] = (profile, row, split, values)
    return results


def prepare(parent, v1_links, original, raw, sources, out):
    os.umask(0o077)
    out.mkdir(parents=True, exist_ok=True)
    dep_dir = original / "data/v3/source/ccle"
    axis = tuple(json.loads((parent / "prepared/manifest.json").read_text())["bulk_axis"])
    ledger = pd.read_csv(v1_links, dtype=str).fillna("")
    protected = set(pd.read_csv(parent / "registry/protected_donors.csv").donor_sha256)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unknown extension is not supported")
        all_assays = assay_rows(raw, dep_dir, sources)
    receipts = {}
    for cohort, study in SOURCE.items():
        y, labels = all_assays[cohort]
        table = ledger.loc[ledger.cohort.eq(cohort)].copy()
        if not table.assay_row.is_unique or set(y.index) != set(table.assay_row):
            raise ValueError(f"{cohort} published matrix and frozen identity ledger disagree")
        table["observed"] = np.isfinite(y.reindex(table.assay_row)).sum(axis=1).to_numpy()
        reason = np.select([
            table.donor.map(key).isin(protected) | table.held_evidence.eq("CCLE_Lung_historical"),
            table.identity.ne("resolved"), table.rna_profile.eq(""),
            table.status.isin({"exact_rna_duplicate_of_held", "crosswalk_disagreement"}),
            table.observed.eq(0)],
            ["protected", table.identity, "missing_or_failed_rna", table.status, "all_missing_assay"],
            default="pending_pair")
        table["reason"] = reason
        valid = table.loc[table.reason.eq("pending_pair")].copy()
        resolution = select_profiles(valid, parent, axis, original, sources / "rnaseq_all_20260323.zip")
        table.loc[table.reason.eq("pending_pair") & ~table.assay_row.isin(resolution), "reason"] = "RNA_axis_QC"
        table.loc[table.assay_row.isin(resolution), "reason"] = "paired_matrix_permission_review"
        valid = valid.loc[valid.assay_row.isin(resolution)].copy()
        if valid.empty:
            raise ValueError(f"No QC-passing pairs for {cohort}")
        pairs = [resolution[x] for x in valid.assay_row]
        profiles, rows, split, values = zip(*pairs, strict=True)
        descriptor_file = sources / "ccle-li-supplement.xlsx" if cohort == "CCLE_metabolomics" else raw / "cherkaoui-metabolomicsData.xlsx"
        descriptor = target_axis(descriptor_file, y.columns, cohort)
        descriptor.to_csv(out / f"{cohort}_descriptors.csv", index=False, lineterminator="\n")
        targets = y.loc[valid.assay_row].to_numpy(np.float32)
        # Each independently observed injection remains separate. The fit gate may later choose
        # a fixed medium/replicate design. No study-condition pooling is performed here.
        destination = out / f"{cohort}_measured_review.npz"
        np.savez_compressed(destination, rna=np.stack(values), genes=np.asarray(axis), profiles=np.asarray(profiles),
                            donors=valid.donor.to_numpy(dtype=str), rows=np.asarray(rows), proposed_split=np.asarray(split),
                            targets=targets, observed=np.isfinite(targets), features=y.columns.to_numpy(dtype=str),
                            source_rows=valid.assay_row.to_numpy(dtype=str),
                            assay_batches=valid.source_batch.to_numpy(dtype=str),
                            assay_conditions=valid.source_condition.to_numpy(dtype=str),
                            rna_source=valid.rna_source.to_numpy(dtype=str))
        table.to_csv(out / f"{cohort}_funnel.private.csv", index=False, lineterminator="\n")
        recovered_old = valid.prior_panel_model.str.lower().eq("true").to_numpy()
        previously = table.prior_panel_model.str.lower().eq("true")
        receipts[cohort] = {"role": "matrix_permission_review", "source": study, "matrix_dimension": list(y.shape),
                            "source_observed_labels": int(np.isfinite(y).sum().sum()), "paired_rows": len(valid),
                            "paired_profiles": len(set(profiles)), "paired_donors": valid.donor.nunique(),
                            "historical_panel_rows": int(previously.sum()), "historical_rows_recovered": int(recovered_old.sum()),
                            "original_panel_by_reason": table.loc[previously, "reason"].value_counts().to_dict(),
                            "paired_finite_observations": int(np.isfinite(targets).sum()),
                            "fitting_rows_if_terms_clear": Counter(split)["fitting"],
                            "fitting_values_if_terms_clear": int(np.isfinite(targets[np.asarray(split)=="fitting"]).sum()),
                            "RNA_sources": valid.rna_source.value_counts().to_dict(),
                            "source_conditions": valid.source_condition.value_counts().to_dict() if cohort == "Cherkaoui" else {},
                            "exclusion_funnel": table.reason.value_counts().to_dict(),
                            "annotations": descriptor.annotation_level.value_counts().to_dict(),
                            "source_sha256": {"descriptors": file_digest(descriptor_file),
                                              "raw_matrix": file_digest(descriptor_file if cohort == "CCLE_metabolomics"
                                                                        else sources / "cherkaoui-nonnormalized.xlsx"),
                                              "identity_ledger": file_digest(v1_links)},
                            "paired_matrix_sha256": file_digest(destination),
                            "methods": ("Original author raw sheet, Broad cleaned export used only to prove the row alignment."
                                        if cohort == "CCLE_metabolomics" else
                                        "Original non-normalized ion intensities and author QC-active injection crosswalk."),
                            "terms_sources": (["https://sites.broadinstitute.org/ccle/datasets",
                                               "https://forum.depmap.org/t/ccle-terms-and-conditions/1372"]
                                              if cohort == "CCLE_metabolomics" else
                                              [CHERKAOUI + "LICENSE", "https://doi.org/10.3929/ethz-b-000511784"])}
    json_write(out / "cell_metabolite_funnels.json", receipts)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("parent", "v1-links", "original", "raw", "sources", "out"):
        p.add_argument(f"--{flag}", type=Path, required=True)
    prepare(**vars(p.parse_args()))


if __name__ == "__main__":
    main()
