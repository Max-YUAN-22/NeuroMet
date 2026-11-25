"""Reconstruct CAMP/UnitedMet exposure and export the donor-disjoint native-array view."""

import argparse
import hashlib
import json
import os
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from metacompass.expanded_renal import EXTERNAL_CAMP, LOCAL_CAMP, digest


GEO_URL = "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE37751&targ=gsm&form=text&view=brief"
TIGER_LC_GEO = "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE76297&targ=gsm&form=text&view=brief"
LICENSE_URL = "https://creativecommons.org/licenses/by/4.0/"
NATIVE_TRACK = "native_microarray_development"
CAMP = dict(zip(("BRCA1", "BRCA2", "COAD", "DLBCL", "GBM", "HurthleCC", "HCC", "ICC", "OV",
                 "PDAC", "PRAD", "ccRCC1"), (f"M01{suffix}" for suffix in "abcdefghijkl"), strict=True))
CAMP.update({f"ccRCC{number}": f"CAMP-ccRCC{number}" for number in (2, 3, 4)})
UNITED = {"RC18": "M14", "RC20": "M15", "CPTAC": "UM-CPTAC-DISC", "CPTAC_val": "UM-CPTAC-VAL"}


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def hashed(value):
    return hashlib.sha256(value.encode()).hexdigest()


def read_table(path, **kwargs):
    return pd.read_csv(path, dtype=str, keep_default_na=False, **kwargs)


def registry_index(path):
    profiles = read_table(path / "profiles.csv").set_index("row", verify_integrity=True)
    combined = path.parent / "split_and_dedup.csv"
    split_by_row = profiles.split
    if combined.is_file():
        split_by_row = read_table(combined).set_index("rna_row", verify_integrity=True).split
        current = split_by_row.loc[profiles.index]
        if (current.ne(profiles.split) & current.ne("reserved_external")).any():
            raise ValueError(f"Expanded registry changed a split beyond holdout protection at {path}")
    role_by_alias = defaultdict(set)
    inherited_by_alias = defaultdict(set)
    protected = read_table(path / "protected_donors.csv")
    for name, row_col in (("raw_aliases.private.csv", "row"), ("v1_source_links.private.csv", "rna_row"),
                          ("new_source_links.private.csv", "rna_row")):
        aliases = path / name
        if not aliases.is_file():
            continue
        for row in read_table(aliases).to_dict("records"):
            for alias in (row["profile_id"], row["canonical_donor"]):
                role_by_alias[alias].add(split_by_row.loc[row[row_col]])
                if row[row_col] in profiles.index:
                    inherited_by_alias[alias].add(profiles.at[row[row_col], "split"])
    return role_by_alias, set(protected.donor_sha256), inherited_by_alias


def brca_donors(path, records):
    """Join original GEO GSM labels to the exact released CAMP RNA specimen IDs."""
    crosswalk = {}
    for record in path.read_text().split("^SAMPLE = ")[1:]:
        accession = record.splitlines()[0]
        match = re.search(r"^!Sample_title = (Tumor|Normal) (\d+)$", record, re.M)
        if not match or accession in crosswalk:
            raise ValueError("Unexpected original GSE37751 specimen metadata")
        tissue, code = match.groups()
        race = re.search(r"^!Sample_characteristics_ch1 = race: (.+)$", record, re.M)
        age = re.search(r"^!Sample_characteristics_ch1 = age: (.+)$", record, re.M)
        crosswalk[accession] = (tissue, code, race.group(1), age.group(1))
    identities = []
    phenotype = defaultdict(set)
    for row in records.itertuples(index=False):
        gsm = row.RNAID.removesuffix(".CEL.gz")
        tissue, code, race, age = crosswalk[gsm]
        if row.TN != tissue:
            raise ValueError(f"CAMP and GEO disagree on tissue for {gsm}")
        phenotype[code].add((race, age))
        identities.append(f"tumor/GSE37751-{code}")
    if len(records) != len(crosswalk) or any(len(values) != 1 for values in phenotype.values()):
        raise ValueError("Incomplete or discordant breast tumor/normal GEO specimen grouping")
    return pd.Series(identities, index=records.index, dtype=str)


def liver_donors(path, records):
    prefix = {"ICC": "CCA", "HCC": "HCC"}
    crosswalk = {}
    for record in path.read_text().split("^SAMPLE = ")[1:]:
        accession = record.splitlines()[0]
        individual = re.search(r"^!Sample_characteristics_ch1 = individual: (LCS_\d+)$", record, re.M)
        tumor = re.search(r"^!Sample_title = (CCA|HCC) Tumor Tissue (LCS_\d+)A$", record, re.M)
        if individual and tumor and individual.group(1) == tumor.group(2):
            if accession in crosswalk:
                raise ValueError("Repeated TIGER-LC GEO sample annotation")
            crosswalk[accession] = tumor.groups()
    identities = []
    for row in records.itertuples(index=False):
        diagnosis, donor = crosswalk[row.RNAID.split("_", 1)[0]]
        if diagnosis != prefix[row.study] or donor != row.MetabID or row.TN != "Tumor":
            raise ValueError("TIGER-LC GEO sample, phenotype and CAMP metabolite identity disagree")
        identities.append(f"tumor/GSE76297-{donor}")
    return pd.Series(identities, index=records.index, dtype=str)


def get_sources(workspace, original, registry_v1, registry_v11):
    root = original / "artifacts"
    local = original / "data/v3"
    v1 = workspace / "artifacts/expanded-corpus-v1"
    documents = {
        "v3_donor_splits": root / "metabolic-v3/inductive/splits.local.json",
        "v3_camp_role": root / "metabolic-v3-training/extensions/camp_split.local.csv",
        "v3_upstream_donors": root / "metabolic-v3-training/corpus/rna_split.local.csv",
        "v4_unitedmet_forecast_lock": root / "metabolic-v4/kernels-locked/lock.json",
        "v6_upstream_donors": original / "data/v6/pretrain/split.local.tsv",
        "v5_roles": root / "metabolic-v5/development-confirmatory/sample_manifest.json",
        "v6_external": root / "metabolic-v6/baselines/baseline_lock.json",
        "v7_native_input_coverage": workspace / "docs/metabolic_v7_prototype.md",
        "v8_frozen_registry": registry_v1 / "freeze.json",
        "v8_frozen_rows": registry_v1 / "profiles.csv",
        "v8_frozen_aliases": registry_v1 / "raw_aliases.private.csv",
        "v8_frozen_protection": registry_v1 / "protected_donors.csv",
        "v1_combined_split": registry_v1.parent / "split_and_dedup.csv",
        "v11_frozen_registry": registry_v11 / "freeze.json",
        "v11_frozen_protection": registry_v11 / "protected_donors.csv",
        "v11_frozen_rows": registry_v11 / "profiles.csv",
        "v11_combined_split": registry_v11.parent / "split_and_dedup.csv",
        "v11_frozen_aliases": registry_v11 / "raw_aliases.private.csv",
        "v11_v1_aliases": registry_v11 / "v1_source_links.private.csv",
        "v11_new_aliases": registry_v11 / "new_source_links.private.csv",
        "v11_candidate_manifest": registry_v11.parent / "Dataset_Manifest_v4.csv",
        "original_audit": v1 / "renal_camp/study_audit.json",
        "original_pair_registry": v1 / "renal_camp/sample_registry.local.tsv",
        "source_receipts": v1 / "renal_camp/source_receipts.json",
        "unitedmet_historical_registry": local / "processed/sample_registry.local.csv",
    }
    screen = root / "metabolic-v6/screen-balanced"
    documents.update({f"v6_loso_{name}": screen / f"joint-gem-rank-{name}-3019.json" for name in LOCAL_CAMP})
    return documents, local, v1


def exposure_rows(paths, local, geo, geo_liver, v8, v11):
    rows = read_table(paths["original_pair_registry"], sep="\t")
    breast = rows.study.eq("BRCA1")
    rows.loc[breast, "donor"] = brca_donors(geo, rows.loc[breast])
    rows.loc[breast, "donor_evidence"] = "GSE37751 GSM, paired title number, tissue and demographic concordance"
    liver = rows.study.isin(("ICC", "HCC"))
    rows.loc[liver, "donor"] = liver_donors(geo_liver, rows.loc[liver])
    rows.loc[liver, "donor_evidence"] = "GSE76297 GEO individual, tissue, histology and metabolite ID agree"
    previous = [read_table(paths["unitedmet_historical_registry"])[["study", "RNAID", "MetabID", "sample_id"]]]
    for study in CAMP:
        path = local / "converted_extensions/camp_atlas" / study / "sample_registry.local.csv"
        previous.append(read_table(path)[["study", "RNAID", "MetabID", "sample_id"]])
        paths[f"v3_{study}_registry"] = path
    rows = rows.merge(pd.concat(previous), on=["study", "RNAID", "MetabID"], validate="one_to_one")
    if len(rows) != 1329:
        raise ValueError("Historical specimen rows did not map exactly")
    v3 = read_table(paths["v3_camp_role"]).set_index("sample_id", verify_integrity=True)
    rows["v3_camp_declaration"] = rows.sample_id.map(v3.role).fillna("")
    splits = read_json(paths["v3_donor_splits"])
    fold_by_id = defaultdict(set)
    for study, roles in splits.items():
        for role in ("fit", "test"):
            for sample in roles[role]:
                fold_by_id[sample].add(f"{study}/{role}")
        for validation_source, selected in roles["validation"].items():
            for sample in selected:
                fold_by_id[sample].add(f"{study}/inner_validation/{validation_source}")
    rows["v3_unitedmet_actual"] = rows.sample_id.map(lambda s: ";".join(sorted(fold_by_id[s])))
    v4 = read_json(paths["v4_unitedmet_forecast_lock"])
    for study, expected in v4["forecasts"].items():
        path = paths["v4_unitedmet_forecast_lock"].with_name(study + ".local.npz")
        if digest(path) != expected:
            raise ValueError(f"Historical UnitedMet forecast changed for {study}")
        paths[f"v4_{study}_forecast"] = path
        with np.load(path, allow_pickle=False) as forecasts:
            if len(forecasts["rna_ridge"]) != len(splits[study]["test"]):
                raise ValueError(f"v3/v4 UnitedMet query sizes differ for {study}")
    rows["v4_unitedmet_query"] = rows.v3_unitedmet_actual.str.contains("/test")
    v5 = read_json(paths["v5_roles"])
    v5_dev = {sample for entry in v5["development"].values() for sample in entry["sample_ids"]}
    v5_query = {sample for samples in v5["reserved_camp"].values() for sample in samples}
    v6 = read_json(paths["v6_external"])
    v6_query = {sample for samples in v6["query_sample_ids"].values() for sample in samples}
    v6_folds = {study: read_json(paths[f"v6_loso_{study}"])["configuration"] for study in LOCAL_CAMP}
    pre_v3 = read_table(paths["v3_upstream_donors"])
    pre_v6 = read_table(paths["v6_upstream_donors"], sep="\t")
    pre_v3_roles = pre_v3.groupby("case").subset.agg(lambda x: ";".join(sorted(set(x))))
    pre_v6_roles = pre_v6.groupby("donor").subset.agg(lambda x: ";".join(sorted(set(x))))
    rows["v3_upstream"] = rows.donor.str.removeprefix("tumor/").map(pre_v3_roles).fillna("")
    rows["v6_upstream"] = rows.donor.str.removeprefix("tumor/").map(pre_v6_roles).fillna("")
    rows["v5_development"] = rows.sample_id.isin(v5_dev)
    rows["v5_external"] = rows.sample_id.isin(v5_query)
    rows["v5_identity_exclusion"] = rows.sample_id.map(
        lambda s: ";".join(v5["identity_exclusions"].get(s, ()))
    )
    rows["v6_loso_query"] = rows.study.where(rows.v5_development & rows.study.isin(LOCAL_CAMP), "")
    rows["v6_loso_fitting_folds"] = [
        ";".join(study for study, receipt in v6_folds.items() if row.study in receipt["fit"])
        if row.v5_development else "" for row in rows.itertuples(index=False)
    ]
    rows["v6_locked_external"] = rows.sample_id.isin(v6_query)
    rows["v7_prototype_input"] = rows.v5_development & rows.study.isin(LOCAL_CAMP)
    rows["canonical_aliases"] = [
        {row.donor, f"tumor/{row.sample_id}", row.sample_id, row.RNAID} - {""}
        for row in rows.itertuples(index=False)
    ]
    for tag, (roles, protected, inherited) in (("v1", v8), ("v11", v11)):
        rows[f"{tag}_split"] = rows.canonical_aliases.map(
            lambda keys: ";".join(sorted(set().union(*(roles.get(k, set()) for k in keys))))
        )
        rows[f"{tag}_protected"] = rows.canonical_aliases.map(
            lambda keys: bool({hashed(k) for k in keys} & protected)
        )
        if tag == "v1":
            rows["v8_inherited_split"] = rows.canonical_aliases.map(
                lambda keys: ";".join(sorted(set().union(*(inherited.get(k, set()) for k in keys))))
            )
    rows["historical_query_cohort"] = rows.source.eq("UnitedMet") | rows.study.isin(EXTERNAL_CAMP + ("ccRCC2", "ccRCC3", "ccRCC4"))
    manifest = read_table(paths["v11_candidate_manifest"]).set_index("id", verify_integrity=True)
    manifest_ids = [CAMP[study] if source == "CAMP" else UNITED[study] for source, study in zip(rows.source, rows.study, strict=True)]
    rows["v11_manifest_state"] = manifest.loc[manifest_ids, "state"].to_numpy()
    rows["v11_manifest_admitted"] = manifest.loc[manifest_ids, "admitted"].str.lower().eq("true").to_numpy()
    return rows.drop(columns="canonical_aliases")


def get_arrays(root, audit):
    path = root / audit["historical_array"]
    if digest(path) != audit["historical_array_sha256"]:
        raise ValueError(f"Historical matrix fingerprint changed for {path}")
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def coverage_category(study, source):
    if source == "UnitedMet":
        return "protected_historical_benchmark"
    return {
        "BRCA1": "native_array_development",
        "BRCA2": "protected_historical_rna_pretraining_overlap",
        "COAD": "protected_historical_external",
        "DLBCL": "measured_inherited_panel_keep_split",
        "GBM": "protected_gbm_endpoint",
        "HurthleCC": "protected_historical_external",
        "HCC": "protected_historical_external_source_imputation",
        "ICC": "verified_donors_source_imputation",
        "OV": "protected_historical_external_source_preprocessing",
        "PDAC": "protected_historical_external",
        "PRAD": "measured_patient_linkage_unresolved",
        "ccRCC1": "protected_historical_external",
        "ccRCC2": "historical_unitedmet_duplicate",
        "ccRCC3": "historical_unitedmet_duplicate",
        "ccRCC4": "historical_unitedmet_duplicate",
    }[study]


def prad_provisional(cohort, observed):
    coded = cohort.RNAID.str.extract(r"^[A-Z]\d+_(CAPT\d+)_\d+([TN])[.]CEL$")
    group = coded[0]
    if group.isna().any() or not coded[1].map({"T": "Tumor", "N": "Normal"}).eq(cohort.TN).all():
        raise ValueError("PRAD sample identifiers differ from their published tissue labels")
    return {
        "candidate_local_group_prefixes": group.nunique(),
        "prefixes_reused_across_batches": int(cohort.groupby(group).Identifier.nunique().gt(1).sum()),
        "prefixes_with_both_tissues": int(cohort.groupby(group).TN.nunique().gt(1).sum()),
        "unused_normal_specimens": int(cohort.TN.eq("Normal").sum()),
        "unused_normal_measured_values_before_admission": int(observed[cohort.TN.eq("Normal")].sum()),
        "identity_status": "Grouping suggested by CEL labels; independent author donor namespace absent.",
    }


def native_view(rows, audit, renal, out):
    if audit["license"] != "cc-by-4.0" or audit["rna_platform"] != "Microarray":
        raise ValueError("Unexpected rights or assay platform for the BRCA1 view")
    if rows.donor.eq("").any() or rows.historical_query_cohort.any():
        raise ValueError("Unresolved or external specimen in the native development view")
    # Every specimen of any protected donor inherits the exclusion.
    restricted = rows.v1_protected | rows.v11_protected | rows.v1_split.ne("") | rows.v11_split.ne("")
    reserved = set(rows.loc[restricted, "donor"])
    retained = rows.loc[~rows.donor.isin(reserved)].copy()
    roles = {donor: ("development" if int(hashed(f"camp-v12/3019/{donor}")[:8], 16) < .20 * 2**32 else "fit")
             for donor in sorted(set(retained.donor))}
    retained["view_split"] = retained.donor.map(roles)
    arrays = get_arrays(renal, audit)
    index = pd.Index(arrays["profiles"]).get_indexer(retained.RNAID)
    if (index < 0).any() or not np.array_equal(arrays["metabolite_specimens"][index], retained.MetabID):
        raise ValueError("Native view matrix pairing is inconsistent")
    targets, measured = arrays["targets"][index], arrays["measured"][index]
    if not np.array_equal(np.isfinite(targets), measured) or not measured.any(1).all():
        raise ValueError("Native view must contain measured relative abundance with an explicit mask")
    genes = arrays["genes"]
    rna = arrays["rna"][index]
    if not np.isfinite(rna).all():
        raise ValueError("Unexpected missing Affymetrix expression cell")
    donor_hash = np.array([hashed(d) for d in retained.donor])
    fit = retained.view_split.eq("fit").to_numpy()
    if not fit.any() or fit.all() or set(donor_hash[fit]) & set(donor_hash[~fit]):
        raise ValueError("Native microarray development view is not donor-disjoint")
    same_donor = retained.groupby("donor").TN.nunique().gt(1)
    previously_used_donors = set(retained.loc[retained.v5_development, "donor"])
    recovered = ~retained.v5_development.to_numpy()
    normal_on_old_donor = recovered & retained.donor.isin(previously_used_donors).to_numpy()
    matrix = out / "BRCA1_native_microarray.private.npz"
    np.savez_compressed(
        matrix, rna_native=rna, genes=genes, targets=targets, observed=measured, features=arrays["features"],
        profile_sha256=np.array([hashed(v) for v in retained.sample_id]), donor_sha256=donor_hash,
        tissue=retained.TN.to_numpy(dtype=str), fit=fit, development=~fit,
        inherited_loso_tumor=retained.v5_development.to_numpy(),
        new_specimen_in_local_development_view=recovered,
    )
    return {
        "study": "BRCA1", "role": NATIVE_TRACK, "fit_to_core": False, "blind_test": False,
        "rna_unit": audit["rna_unit"], "target_unit": audit["target_unit"],
        "license": "CC-BY-4.0", "license_url": LICENSE_URL, "source": "https://zenodo.org/records/7874228",
        "source_donor_metadata": GEO_URL, "matrix": matrix.name, "matrix_sha256": digest(matrix),
        "specimens": len(retained), "donors": len(roles), "donors_with_both_tissues": int(same_donor.sum()),
        "protected_rows_excluded": len(rows) - len(retained),
        "fit_profiles": int(fit.sum()), "fit_donors": len(set(donor_hash[fit])),
        "development_profiles": int((~fit).sum()), "development_donors": len(set(donor_hash[~fit])),
        "previous_v5_v6_development_tumor_profiles": int((~recovered).sum()),
        "additional_adjacent_normal_profiles": int(recovered.sum()),
        "additional_normals_from_already_seen_donors": int(normal_on_old_donor.sum()),
        "additional_donors_in_native_view": len(set(retained.donor) - previously_used_donors),
        "measured_values": int(measured.sum()), "measured_values_from_recovered_profiles": int(measured[recovered].sum()),
        "observed_metabolite_features": int(measured.any(0).sum()), "native_gene_features": len(genes),
        "preprocessing": "Author RMA, author pre-imputation data, native axes, no local refitting before split",
        "donor_split": "SHA-256 grouped by confirmed study participant, seed 3019",
        "limit": "All specimens were inventoried in v3; prior supervised v5/v6 use makes this a development view only.",
    }


def panel_kernel(x_fit, x_query):
    variance = x_fit.std(axis=0, dtype=np.float64)
    keep = variance > 1e-8
    mean = x_fit[:, keep].mean(axis=0, dtype=np.float64)
    fit = (x_fit[:, keep] - mean) / variance[keep]
    query = (x_query[:, keep] - mean) / variance[keep]
    return fit @ fit.T / keep.sum(), query @ fit.T / keep.sum(), int(keep.sum())


def ridge_predictions(x_fit, x_query, y_fit, donors_fit, penalties):
    fit_kernel, query_kernel, features = panel_kernel(x_fit, x_query)
    predictions = {p: np.full((len(x_query), y_fit.shape[1]), np.nan) for p in penalties}
    for col, values in enumerate(y_fit.T):
        keep = np.isfinite(values)
        if len(set(donors_fit[keep])) < 8 or np.ptp(values[keep]) <= 1e-8:
            continue
        observed = values[keep].astype(np.float64)
        kernel = fit_kernel[np.ix_(keep, keep)]
        cross = query_kernel[:, keep]
        center = np.mean(observed)
        for penalty in penalties:
            beta = np.linalg.solve(kernel + penalty * np.eye(len(observed)), observed - center)
            predictions[penalty][:, col] = cross @ beta + center
    return predictions, features


def assay_scores(y, prediction, donors, minimum=8):
    spearman, rmse = [], []
    for actual, estimated in zip(y.T, prediction.T, strict=True):
        valid = np.isfinite(actual) & np.isfinite(estimated)
        if len(set(donors[valid])) < minimum or np.ptp(actual[valid]) <= 1e-8:
            continue
        truth, pred = actual[valid], estimated[valid]
        rho = np.corrcoef(rankdata(truth), rankdata(pred))[0, 1] if np.ptp(pred) > 1e-8 else 0.
        spearman.append(float(rho))
        rmse.append(float(np.mean((truth - pred)**2)**.5))
    return {"metabolites": len(spearman), "median_spearman": float(np.median(spearman)),
            "median_rmse_native_units": float(np.median(rmse))} if spearman else {"metabolites": 0}


def validate_native(panel, out):
    """Select a Ridge penalty in donor-grouped inner folds, then score the frozen outer view."""
    with np.load(panel, allow_pickle=False) as pack:
        val = dict(pack)
    x, y, donor, tissue, fit = (val[k] for k in ("rna_native", "targets", "donor_sha256", "tissue", "fit"))
    train_donors = sorted(set(donor[fit]))
    group = {d: i % 4 for i, d in enumerate(sorted(train_donors, key=lambda d: hashed(f"ridge/3019/{d}")))}
    penalties = (.01, .1, 1., 10., 100.)
    grid = {p: [] for p in penalties}
    for i in range(4):
        inner = np.array([group.get(d) == i for d in donor])
        training = fit & ~inner
        prediction, _ = ridge_predictions(x[training], x[inner], y[training], donor[training], penalties)
        for p in penalties:
            scores = assay_scores(y[inner], prediction[p], donor[inner], minimum=4)
            grid[p].append(scores["median_spearman"])
    alpha = max(penalties, key=lambda p: (np.mean(grid[p]), p))
    prediction, features = ridge_predictions(x[fit], x[~fit], y[fit], donor[fit], (alpha,))
    eligible = np.isfinite(prediction[alpha][0])
    intercept = np.full(y.shape[1], np.nan)
    intercept[eligible] = np.nanmean(y[fit][:, eligible], axis=0)
    baseline = np.broadcast_to(intercept, prediction[alpha].shape).copy()
    tissue_baseline = baseline.copy()
    for label in ("Tumor", "Normal"):
        group_y = y[fit & (tissue == label)]
        take = eligible & np.isfinite(group_y).any(0)
        tissue_baseline[np.ix_(tissue[~fit] == label, take)] = np.nanmean(group_y[:, take], axis=0)
    report = {
        "panel_sha256": digest(panel), "role": "historical native-platform development baseline",
        "fit_profiles": int(fit.sum()), "development_profiles": int((~fit).sum()),
        "fit_donors": len(train_donors), "development_donors": len(set(donor[~fit])),
        "fit_nonconstant_native_genes": features,
        "preprocessing": "Exclude fit-constant genes, then fit-only center and scale. Author RMA is release-level.",
        "inner_penalty_selection": {str(p): grid[p] for p in penalties},
        "ridge_alpha": alpha, "evaluation_minimum": "eight measured distinct donors per metabolite",
        "scores": {
            method: {label: assay_scores(y[~fit][mask], values[mask], donor[~fit][mask])
                     for label, mask in (("all", np.ones((~fit).sum(), bool)),
                                         ("Tumor", tissue[~fit] == "Tumor"),
                                         ("Normal", tissue[~fit] == "Normal"))}
            for method, values in (("panel_local_ridge", prediction[alpha]), ("fit_mean", baseline),
                                   ("fit_tissue_mean", tissue_baseline))
        },
    }
    write_json(out / "native_ridge.json", report)
    return report


def protection_appendix(rows, previous, out):
    retained = {}
    for row in rows.loc[rows.historical_query_cohort].itertuples(index=False):
        aliases = [("specimen_alias", f"tumor/{row.sample_id}")]
        if row.donor:
            aliases.append(("canonical_donor", row.donor))
        for kind, alias in aliases:
            token = hashed(alias)
            if token not in previous:
                retained.setdefault((kind, token), set()).add(f"{row.source}/{row.study}")
    report = [{"identity_type": kind, "sha256": token, "reason": ";".join(sorted(reasons))}
              for (kind, token), reasons in sorted(retained.items())]
    pd.DataFrame(report).to_csv(out / "protection_appendix.tsv", sep="\t", index=False)
    return {
        "path": "protection_appendix.tsv", "sha256": digest(out / "protection_appendix.tsv"),
        "canonical_donor_hashes": sum(r["identity_type"] == "canonical_donor" for r in report),
        "specimen_alias_hashes": sum(r["identity_type"] == "specimen_alias" for r in report),
        "scope": "Additional local protection identifiers, where source aliases map; unresolved donors remain excluded by study.",
    }


def run(workspace, original, registry_v1, registry_v11, geo, geo_liver, out):
    os.umask(0o077)
    out.mkdir(parents=True, exist_ok=True)
    paths, local, v1 = get_sources(workspace, original, registry_v1, registry_v11)
    v1_registry, v11_registry = registry_index(registry_v1), registry_index(registry_v11)
    rows = exposure_rows(paths, local, geo, geo_liver, v1_registry, v11_registry)
    paths["brca_original_geo_sample_annotations"] = geo
    paths["liver_original_geo_sample_annotations"] = geo_liver
    audit = read_json(paths["original_audit"])
    renal = v1 / "renal_camp"
    result = []
    for item in audit:
        cohort = rows[rows.study.eq(item["study"])]
        arrays = get_arrays(renal, item)
        observed = arrays["measured"]
        if not np.array_equal(cohort.RNAID, arrays["profiles"]) or not np.array_equal(cohort.MetabID, arrays["metabolite_specimens"]):
            raise ValueError("Exposure receipt and release matrix differ")
        any_measured = observed.any(1)
        hold = cohort.historical_query_cohort | cohort.v1_protected | cohort.v11_protected
        result.append({
            "source": item["source"], "study": item["study"], "paired_profiles": len(cohort),
            "coverage_category": coverage_category(item["study"], item["source"]),
            "resolved_donors": cohort.loc[cohort.donor.ne(""), "donor"].nunique(),
            "donor_linked_profiles": int(cohort.donor.ne("").sum()),
            "rna_platform": item["rna_platform"], "rna_unit": item["rna_unit"], "license": item["license"],
            "direct_measured_profiles": int(any_measured.sum()), "direct_measured_values": int(observed.sum()),
            "finite_source_values": item["finite_cells_in_release"],
            "window_v3_unitedmet_test_profiles": int(cohort.v3_unitedmet_actual.str.contains("/test").sum()),
            "window_v3_unitedmet_fit_profiles": int(cohort.v3_unitedmet_actual.str.contains("/fit").sum()),
            "window_v4_unitedmet_query_profiles": int(cohort.v4_unitedmet_query.sum()),
            "v5_development_profiles": int(cohort.v5_development.sum()), "v5_external_profiles": int(cohort.v5_external.sum()),
            "v6_loso_query_profiles": int(cohort.v6_loso_query.ne("").sum()),
            "v6_locked_external_profiles": int(cohort.v6_locked_external.sum()),
            "v7_prototype_input_profiles": int(cohort.v7_prototype_input.sum()),
            "v3_upstream_donor_profiles": int(cohort.v3_upstream.ne("").sum()),
            "v6_upstream_donor_profiles": int(cohort.v6_upstream.ne("").sum()),
            "v8_inherited_split_counts": cohort.v8_inherited_split[cohort.v8_inherited_split.ne("")].value_counts().to_dict(),
            "v1_frozen_split_counts": cohort.v1_split[cohort.v1_split.ne("")].value_counts().to_dict(),
            "v11_frozen_split_counts": cohort.v11_split[cohort.v11_split.ne("")].value_counts().to_dict(),
            "v11_protected_profiles": int(cohort.v11_protected.sum()),
            "reserved_or_duplicate_profiles": int(hold.sum()), "v11_manifest_state": cohort.v11_manifest_state.iat[0],
            "new_fit_profiles": 0, "preserved_role": item["status"],
            **({"provisional_group_audit": prad_provisional(cohort, observed)} if item["study"] == "PRAD" else {}),
        })
    rows.to_csv(out / "exposure.private.tsv", sep="\t", index=False)
    view = native_view(rows[rows.study.eq("BRCA1")], next(a for a in audit if a["study"] == "BRCA1"), renal, out)
    write_json(out / "native_view.json", view)
    ridge = validate_native(out / view["matrix"], out)
    protection = protection_appendix(rows, v11_registry[1], out)
    summarize = [k for k, v in result[0].items() if isinstance(v, (str, bool, int))]
    pd.DataFrame(result)[summarize].to_csv(out / "cohort_coverage.tsv", sep="\t", index=False)
    write_json(out / "audit.json", {
        "version": "1.2", "studies": result, "native_view": view, "native_ridge": ridge, "new_core_fit_profiles": 0,
        "protection_appendix": protection,
        "sources": {key: {"path": str(path.resolve()), "sha256": digest(path)} for key, path in paths.items()},
        "limitations": [
            "PRAD CAPT-prefix grouping is provisional without an independent patient key.",
            "ICC and HCC source methods describe minimum-value filling; direct detection masks unavailable.",
            "OV and GBM prerelease preprocessing cannot certify a direct observation mask.",
            "CAMP GBM and all UnitedMet cohorts remain held across the v1.2 native view.",
            "BulkFormer provider-specific pretraining membership remains unresolved.",
        ],
    })
    print(f"Audited {len(rows)} pairs across {len(result)} studies; native BRCA1 view has {view['specimens']} specimens, {view['donors']} donors")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("workspace", "original", "registry-v1", "registry-v11", "geo", "geo-liver", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    run(**vars(parser.parse_args()))
