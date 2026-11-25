"""Build isolated cell-line functional validation, preserving assay units and donor exposure."""
import argparse
from collections import defaultdict
from contextlib import closing
import gzip
import json
import os
from pathlib import Path
import re
import tarfile
from zipfile import ZipFile

import numpy as np
import pandas as pd
from openpyxl import load_workbook

from data_pipeline.download import file_digest
from metacompass.expanded_cell_lines import cellosaurus
from metacompass.expanded_functional import nci_alias
from metacompass.expanded_registry import key
from metacompass.v7_data import align, gene_catalog, read_aligned_csv, unique_map
from metacompass.v71_data import json_write

DEPMAP_RNA = "OmicsExpressionProteinCodingGenesTPMLogp1.csv"
CORE_REANALYSIS = "https://doi.org/10.1016/j.crmeth.2025.101275"
ORTMAYR = "https://doi.org/10.1038/s41467-019-09695-9"
ORTMAYR_METHODS = "https://static-content.springer-cdn.net/esm/art%3A10.1038%2Fs41467-019-09695-9/MediaObjects/41467_2019_9695_MOESM1_ESM.pdf"
DTP_WIKI = "https://wiki.nci.nih.gov/spaces/NCIDTPdata/pages/155845004/Molecular%2BTarget%2BData"
DTP_ZIP = "https://wiki.nci.nih.gov/download/attachments/155845004/"
DTP_VERSION = "?api=v2&modificationDate=1378213863000&version=1"
CHEN_ORIGINAL = ("https://raw.githubusercontent.com/cailing20/NSCLC_Metabolism/"
                 "afccbb22743a621284f2cbdf8abfbc5a46f6c344/data/All%20Metabolic%20data%20-%202.16.2015R1.xlsx")
ROSSITER_CDN = "https://ars.els-cdn.com/content/image/1-s2.0-S1550413121000619-mmc2.xlsx"
ROSSITER_GEO = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE164nnn/GSE164693/"
CHEN_H = re.compile(r"H(\d+)")


def evidence(path, url):
    return {"url": url, "sha256": file_digest(path), "bytes": path.stat().st_size}


def load_zip_csv(path):
    with ZipFile(path) as archive:
        members = [item for item in archive.namelist() if item.upper().endswith(".TXT")]
        if len(members) != 1:
            raise ValueError(f"Unexpected NCI text members in {path}")
        with archive.open(members[0]) as handle:
            return pd.read_csv(handle, encoding="latin-1", low_memory=False)


class RNA:
    def __init__(self, depmap, original, vocab, frozen, cellosaurus_path):
        self.axis = tuple(pd.read_csv(vocab).ensembl_gene)
        self.catalog = gene_catalog(original)
        self.model = pd.read_csv(depmap / "Model.csv", dtype=str).set_index("ModelID", verify_integrity=True)
        self.source = depmap / DEPMAP_RNA
        self.alias_accessions, self.risky, self.kin = cellosaurus(cellosaurus_path)
        self.aliases = defaultdict(set)
        for ach, row in self.model.iterrows():
            for field in ("CellLineName", "StrippedCellLineName", "CCLEName"):
                if pd.notna(row[field]):
                    self.aliases[nci_alias(row[field])].add(ach)
        self.rrid_to_model = defaultdict(set)
        for ach, value in self.model.RRID.dropna().items():
            self.rrid_to_model[self.alias_accessions.get(value, value)].add(ach)
        self.relations = defaultdict(set)
        for a, b in self.kin:
            a, b = (self.alias_accessions.get(item, item) for item in (a, b))
            self.relations[a].add(b)
            self.relations[b].add(a)
        self.historical_lung = set(self.model.loc[self.model.OncotreeLineage.eq("Lung"), "PatientID"].dropna())
        with np.load(frozen / "prepared" / "split.npz", allow_pickle=False) as split:
            self.fit = set(split["donor"][~split["held"]])
            self.held = set(split["donor"][split["held"]])
        guarded = frozen / "registry" / "protected_donors.csv"
        self.held |= set(pd.read_csv(guarded).donor_sha256)
        if self.fit & self.held:
            raise ValueError("The frozen RNA registry overlaps its protected donors")
        self.values = None

    def resolve(self, name, chen=False):
        normalized = nci_alias(name)
        aliases = {normalized}
        if normalized.endswith("ATCC"):
            aliases.add(normalized.removesuffix("ATCC"))
        if normalized == "7860":
            aliases.add("786O")
        if chen and (found := CHEN_H.fullmatch(normalized)):
            aliases |= {f"NCIH{found[1]}", f"HCC{found[1]}"}
        candidates = set().union(*(self.aliases[alias] for alias in aliases))
        tissue = {"Lung"} if chen else None
        if tissue:
            candidates = {item for item in candidates if self.model.at[item, "OncotreeLineage"] in tissue}
        if len(candidates) != 1:
            return {"model": "", "donor": "", "rna_role": "ambiguous_model" if candidates else "unresolved_model"}
        ach = next(iter(candidates))
        row = self.model.loc[ach]
        if pd.isna(row.RRID) or pd.isna(row.PatientID):
            return {"model": ach, "donor": "", "rna_role": "missing_cellosaurus_or_patient_id"}
        rrid = self.alias_accessions.get(row.RRID)
        if not rrid:
            return {"model": ach, "donor": "", "rna_role": "cellosaurus_accession_absent"}
        donors = set()
        queued, visited = [rrid], set()
        while queued:
            accession = queued.pop()
            if accession in visited:
                continue
            visited.add(accession)
            related = self.rrid_to_model[accession]
            donors.update(self.model.loc[list(related), "PatientID"].dropna())
            queued.extend(self.relations[accession] - visited)
        donor = "depmap/" + row.PatientID
        keys = {key("depmap/" + person) for person in donors}
        if rrid in self.risky:
            role = "cellosaurus_problematic"
        elif row.PatientID not in donors or len(donors) != 1:
            role = "conflicting_related_donor"
        elif keys & self.held or donors & self.historical_lung:
            role = "protected"
        elif keys & self.fit:
            role = "shared_with_prior_fitting_donor"
        else:
            role = "not_seen_in_frozen_rna_registry"
        return {"model": ach, "donor": donor, "rrid": rrid, "rna_role": role}

    def load(self, identities):
        ids = {row["model"] for row in identities if row["model"]}
        self.values = read_aligned_csv(self.source, self.catalog, self.axis, ids)

    def join(self, indices, chen=False):
        identities = [self.resolve(name, chen) for name in indices]
        rows = pd.DataFrame(identities, index=indices)
        seen = rows.model.isin(self.values.index)
        coverage = np.zeros(len(rows))
        if seen.any():
            coverage[seen] = np.isfinite(align(self.values.loc[list(rows.loc[seen, "model"])].set_axis(
                rows.index[seen], axis=0), self.axis)).mean(1)
        rows["rna_gene_coverage"] = coverage
        rows["rna_pair_eligible"] = rows.donor.ne("") & (coverage >= .85) & rows.rna_role.isin(
            {"protected", "shared_with_prior_fitting_donor", "not_seen_in_frozen_rna_registry"},
        )
        return rows


def orthogonal_packet(output, name, targets, lookup, rna, metadata):
    if not targets.index.is_unique or not targets.columns.is_unique:
        raise ValueError(f"Repeated source axis in {name}")
    rows = lookup.loc[targets.index]
    keep = rows.rna_pair_eligible & pd.Series(np.isfinite(targets.to_numpy(np.float32)).any(1), index=targets.index)
    identities = rows.loc[keep]
    selected = targets.loc[keep].to_numpy(np.float32)
    expression = align(rna.values.loc[list(identities.model)].set_axis(identities.index, axis=0), rna.axis)
    strict = identities.rna_role.eq("not_seen_in_frozen_rna_registry").to_numpy()
    path = output / f"{name}.npz"
    np.savez_compressed(
        path, rna=expression, rna_observed=np.isfinite(expression), genes=np.asarray(rna.axis),
        assay_sample=identities.index.to_numpy(dtype=str), models=identities.model.to_numpy(dtype=str),
        canonical_donors=identities.donor.to_numpy(dtype=str), donor_exposure=identities.rna_role.to_numpy(dtype=str),
        labels=selected, label_observed=np.isfinite(selected), features=targets.columns.to_numpy(dtype=str),
        strict_unseen_donor_mask=strict,
    )
    rows.to_csv(output / f"{name}_identity.private.csv", index_label="assay_sample")
    return metadata | {
        "stage": "A4", "role": "local orthogonal assay audit", "fit_eligible": False,
        "pairing_scope": "authenticated cell-line identity across experiments; assay culture availability varies",
        "rna_unit": "DepMap release 24Q2 log2(TPM+1); multiply by ln(2) only for BulkFormer native scale",
        "source_profiles": len(targets), "paired_profiles": len(identities), "donors": identities.donor.nunique(),
        "features": targets.shape[1], "observed_values": int(np.isfinite(selected).sum()),
        "prior_fit_profiles": int(identities.rna_role.eq("shared_with_prior_fitting_donor").sum()),
        "protected_profiles": int(identities.rna_role.eq("protected").sum()),
        "strict_unseen_donors": identities.loc[strict, "donor"].nunique(),
        "identity_exclusions": rows.loc[~keep, "rna_role"].value_counts().to_dict(),
        "artifact": path.name, "sha256": file_digest(path),
    }


def ortmayr(path):
    amounts = pd.read_excel(path, sheet_name="Met_alpha", skiprows=3)
    metadata = amounts.iloc[:, :4].copy()
    metadata["feature"] = [f"Ortmayr:ion_{i + 1}" for i in range(len(amounts))]
    abundance = amounts.iloc[:, 5:].T
    abundance.columns = metadata.feature.to_numpy()
    abundance.index = abundance.index.map(lambda text: text.split("_", 1)[1])
    raw_rates = pd.read_excel(path, sheet_name="GlcLac_rates", skiprows=3, index_col=0)
    rates = raw_rates.iloc[:, [0, 2]].set_axis(["lactate_secretion", "glucose_source_reported"], axis=1)
    errors = raw_rates.iloc[:, [1, 3]].set_axis(rates.columns, axis=1)
    lines = pd.read_excel(path, sheet_name="Cell_metadata", skiprows=2, index_col=0)
    volume = lines["Cell volume correction factor"].reindex(rates.index)
    if not all(x.index.is_unique for x in (rates, lines)) or not np.isfinite(volume).all() or (volume <= 0).any():
        raise ValueError("Ortmayr volume-correction factors must be unique, finite and positive")
    return abundance, rates, errors, volume, metadata


def ortmayr_exchange_candidate(out, rates, errors, volume, identities, rna, historical, sources):
    with np.load(historical, allow_pickle=False) as archive:
        historical_lines = set(archive["cell_lines"])
    historical_donors = {rna.resolve(line)["donor"] for line in historical_lines} - {""}
    legacy_match = identities.donor.isin(historical_donors) | identities.index.map(nci_alias).isin(historical_lines)
    prior_fit = identities.rna_pair_eligible & identities.rna_role.eq("shared_with_prior_fitting_donor")
    qc = (np.isfinite(rates) & np.isfinite(errors) & rates.gt(0) & errors.gt(0)).all(axis=1)
    rows = identities.loc[prior_fit & ~legacy_match & qc]
    if rows.empty or not rows.donor.is_unique or {key(value) for value in rows.donor} & rna.held:
        raise ValueError("Ortmayr exchange candidate violates donor isolation")
    correction = volume.loc[rows.index].to_numpy()[:, None]
    released = rates.loc[rows.index].to_numpy()
    # The supplement applies the published volume divisor after each within-line regression.
    targets = released * correction
    release_error = errors.loc[rows.index].to_numpy() * correction
    if not np.allclose(targets / correction, released, rtol=1e-14, atol=0):
        raise ValueError("The published Ortmayr exchange rates must round-trip")
    expression = align(rna.values.loc[list(rows.model)].set_axis(rows.index, axis=0), rna.axis)
    features = ["L-lactate net secretion", "D-glucose net uptake magnitude"]
    candidate_dir = out.parent / "fit-review"
    candidate_dir.mkdir(exist_ok=True)
    path = candidate_dir / "Ortmayr_exchange_rate_per_cell.npz"
    np.savez_compressed(path, profiles=rows.model.to_numpy(dtype=str), donors=rows.donor.to_numpy(dtype=str),
                        features=np.array(features), targets=targets.astype(np.float32),
                        rna=expression, genes=np.asarray(rna.axis),
                        released_error_rescaled=release_error.astype(np.float32))
    result = {
        "task": "exchange_rate", "tier": "A", "stage": "fit-review", "role": "separate endpoint candidate",
        "license_evidence": [ORTMAYR, "https://doi.org/10.25452/figshare.plus.25880521.v1",
                             "https://creativecommons.org/licenses/by/4.0/"],
        "identity_evidence": "Exact 24Q2 ModelID aliases, Cellosaurus related-donor validation and canonical patient ID",
        "measured": True, "imputation": "none", "rna_unit": "log2_TPM_plus_1",
        "assay_unit": "fmol/hour/cell, positive magnitude in the feature's named direction",
        "scope": "Extracellular exchange inferred from measured medium concentrations during cell growth. "
                 "Original methods use glucose enzymatic assay and lactate mass spectrometry calibration. "
                 "Per-line slopes are fitted over three biological replicates and multiplied by per-line growth rates. "
                 "Published shared volume correction is canceled by multiplying the per-line factor. The source "
                 "does not release replicate-level exchange measurements; workbook's error definition remains as reported.",
        "source_evidence": sources + [evidence(historical, "local v1.0 external Ortmayr freeze")],
        "donors": rows.donor.nunique(), "paired_profiles": len(rows), "features": len(features),
        "observed_values": int(np.isfinite(targets).sum()), "protected_profiles_removed": int(
            (identities.rna_pair_eligible & identities.rna_role.eq("protected")).sum()),
        "prior_external_profiles_removed_from_prior_fit": int((prior_fit & legacy_match).sum()),
        "protected_overlap": 0, "v1_external_ortmayr_overlap": 0, "new_rna_donors": 0,
        "packet_sha256": file_digest(path), "artifact": str(path.relative_to(out.parent)),
        "admission_status": "Separate exchange endpoint review; existing abundance model did not consume this packet.",
    }
    json_write(path.with_suffix(".json"), result)
    return result


def metabolon(mean_path, replicates_path, all_path):
    mean = load_zip_csv(mean_path)
    replicates = load_zip_csv(replicates_path)
    background = load_zip_csv(all_path)
    identifiers = background.loc[background.MOLTID.isin(mean.MOLTID) & background.METHOD.eq("LC/MS and GC/MS")]
    if set(identifiers.UNITS) != {"Relative units"} or len(identifiers) != len(mean):
        raise ValueError("NCI Metabolon export and source assay units do not agree")
    titles = mean[["MOLTID", "TITLE"]].drop_duplicates()
    if not titles.MOLTID.is_unique:
        raise ValueError("NCI metabolite identifiers map to more than one source title")
    supplements = replicates.groupby("SAMPLENAME").TITLE.agg(["size", "nunique"])
    if set(supplements["size"]) != {353} or set(supplements["nunique"]) != {352}:
        raise ValueError("Unexpected NCI Metabolon replicate channel coverage")
    # Duplicate glyceric-acid channels cannot be disambiguated from the individual export.
    mean_pivot = mean.pivot(index="cellname", columns="MOLTID", values="VALUE")
    return mean_pivot, titles, replicates, mean


def metabolon_replication_qc(mean, replicates, identities):
    # The DTP individual-replicate release identifies channels only by display title.
    titles = mean[["MOLTID", "TITLE"]].drop_duplicates().TITLE
    repeated_in_replicate = replicates.duplicated(["SAMPLENAME", "TITLE"], keep=False)
    ambiguous = set(titles[titles.duplicated(keep=False)]) | set(replicates.loc[repeated_in_replicate, "TITLE"])
    single = replicates.loc[~replicates.TITLE.isin(ambiguous)].copy()
    single["above_feature_floor"] = single.Value.gt(single.groupby("TITLE").Value.transform("min"))
    groups = single.groupby(["cellname", "TITLE"])
    aggregated = groups.agg(replicate_mean=("Value", "mean"), all_above=("above_feature_floor", "all"),
                            any_above=("above_feature_floor", "any"))
    verified = mean.set_index(["cellname", "TITLE"]).join(aggregated, how="inner", validate="many_to_one")
    prior_fit = identities.rna_pair_eligible & identities.rna_role.eq("shared_with_prior_fitting_donor")
    prior_fit_rows = verified.loc[verified.index.get_level_values("cellname").isin(identities.index[prior_fit])]
    difference = (verified.VALUE - verified.replicate_mean).abs()
    if difference.empty or difference.max() > .005 + 1e-10:
        raise ValueError("The public NCI aggregate and individual Metabolon release do not reconcile")
    return {
        "aggregate_reconciled_against_replicates": len(verified),
        "ambiguous_replicate_titles_excluded": sorted(ambiguous),
        "aggregate_max_absolute_mean_rounding_difference": float(difference.max()),
        "replicate_source_available_value_count": len(single),
        "replicate_values_equal_to_feature_floor": int((~single.above_feature_floor).sum()),
        "aggregate_values_with_all_replicates_strictly_above_feature_floor": int(verified.all_above.sum()),
        "aggregate_values_with_any_replicate_strictly_above_feature_floor": int(verified.any_above.sum()),
        "prior_fit_profiles": int(prior_fit.sum()),
        "prior_fit_aggregate_values_all_replicates_above_feature_floor": int(prior_fit_rows.all_above.sum()),
        "mask_scope": "Descriptive global-minimum diagnostic only. DTP columns contain no imputation flags. "
                      "Original paper excluded its source imputation flags via an unpublished reference. "
                      "The public export does not verify all putatively above-floor measurements or supply a fit-safe mask.",
        "method_sources": ["https://link.springer.com/article/10.1186/1471-2105-12-S1-S36#Sec8",
                           "https://pmc.ncbi.nlm.nih.gov/articles/PMC5838881/#Sec4"],
    }


def chen(path):
    vectors, metadata = {}, {}
    repetitions = defaultdict(set)
    with closing(load_workbook(path, read_only=True, data_only=True)) as book:
        for sheet in book:
            if not re.fullmatch(r"[A-Za-z]+[GQ](6|24)", sheet.title):
                continue
            iterator = iter(sheet.values)
            block, names = next(iterator), next(iterator)
            label = next(i for i, value in enumerate(names)
                         if isinstance(value, str) and value.strip().lower() == "cell line")
            library = names.index("Cell #")
            start = block.index("Average")
            end = block.index("Std Dev")
            selected = {}
            for row in iterator:
                if not isinstance(row[label], str) or not isinstance(row[library], (int, float)):
                    continue
                if not np.isfinite(row[library]) or not 1 <= row[library] <= 9999:
                    continue
                numeric = pd.to_numeric(pd.Series(row[start:end]), errors="coerce").to_numpy(np.float32)
                if not np.isfinite(numeric).any():
                    continue
                cell_name, cell_number = row[label].strip(), int(row[library])
                repetitions[cell_number].add(cell_name)
                if cell_number in selected and not np.array_equal(numeric, selected[cell_number], equal_nan=True):
                    raise ValueError(f"Multiple conflicting MID averages for {sheet.title}/{cell_number}")
                selected[cell_number] = numeric
            vector = pd.DataFrame.from_dict(selected, orient="index", columns=names[start:end], dtype=np.float32)
            total = vector.sum(axis=1, min_count=vector.shape[1])
            close = total.between(99.5, 100.5)
            # Natural-isotope corrections can produce negative estimates. Preserve the native values for audit.
            vectors[sheet.title] = vector
            metadata[sheet.title] = {"rows": len(vector), "complete_rows_near_100_percent": int(close.sum()),
                                     "negative_reported_entries": int((vector < 0).sum().sum())}
    names = {}
    for sample, aliases in repetitions.items():
        ranked = sorted(aliases, key=lambda item: (len(item), item), reverse=True)
        names[sample] = ranked[0]
    values = pd.concat(vectors.values(), axis=1)
    values.index = pd.Index([f"{number}:{names[number]}" for number in values.index])
    return values, repetitions, metadata


def rossiter(raw, out, rna):
    rna_file = raw / "rossiter-rna.tar"
    study_metadata = gzip.open(raw / "rossiter-metadata.soft.gz", "rt").read()
    samples = dict(re.findall(r"\^SAMPLE = (GSM\d+)\s+!Sample_title = K562_(\S+)_rep\d+", study_metadata))
    with tarfile.open(rna_file) as archive:
        columns = {}
        for member in archive.getmembers():
            ident = member.name.split("_", 1)[0]
            if ident not in samples:
                raise ValueError("GEO Rossiter sample missing matching culture metadata")
            handle = archive.extractfile(member)
            counts = pd.read_csv(gzip.GzipFile(fileobj=handle), sep="\t", index_col=0)
            if counts.shape[1] != 1 or not counts.index.is_unique or (counts.iloc[:, 0] < 0).any():
                raise ValueError("Unexpected Rossiter featureCounts table")
            columns[ident] = counts.iloc[:, 0]
    if set(columns) != set(samples) or len(samples) != 4:
        raise ValueError("Expected exactly four GEO Rossiter K562 RNA libraries")
    expression = pd.DataFrame(columns)
    score_file = raw / "rossiter-supp2.xlsx"
    scores = pd.read_excel(score_file, sheet_name="GW-Gene Score_2", skiprows=5, usecols=[0, 1, 2, 3], index_col=0)
    scores = scores.loc[scores.index.notna()]
    columns = ["Gene score_RPMI+dS", "Gene score_HPLM+dS", "Differential dependency (Z-score)"]
    if list(scores.columns) != columns or not scores.index.is_unique or expression.isna().any().any():
        raise ValueError("Unexpected Rossiter score and RNA join contract")
    symbol = rna.catalog.dropna(subset=["gene_name", "ensid"])
    by_symbol = unique_map(symbol.gene_name.str.upper(), symbol.ensid)
    mapped = scores.index.to_series().str.upper().map(by_symbol)
    include = mapped.notna() & ~mapped.duplicated(keep=False) & mapped.isin(expression.index)
    values = scores.loc[include].to_numpy(np.float32)
    donor = rna.resolve("K562")
    path = out / "rossiter_k562_media_validation.npz"
    np.savez_compressed(
        path, donor=np.array(donor["donor"]), donor_exposure=np.asarray(donor["rna_role"]),
        rna_sample_ids=expression.columns.to_numpy(dtype=str),
        rna_conditions=np.asarray([samples[ident] for ident in expression.columns]),
        rna_gene_counts=expression.to_numpy(np.int64).T, rna_genes=expression.index.to_numpy(dtype=str),
        labels=values, label_observed=np.isfinite(values),
        screened_genes=scores.index[include].to_numpy(dtype=str), screened_ensembl=mapped.loc[include].to_numpy(dtype=str),
        assay_columns=np.asarray(columns),
    )
    return {"stage": "A4", "fit_eligible": False, "role": "paired same-donor media validation, local only",
            "donors": 1, "rna_libraries": len(samples), "conditions": sorted(set(samples.values())),
            "rna_unit": "unscaled featureCounts gene read counts, Ensembl v75",
            "assay_unit": "author-scaled CRISPR gene scores and HPLM minus RPMI differential Z score",
            "pairing_scope": "same K562 cell-line and media, RNA experiments at 24 h and separate pooled CRISPR screens",
            "source_screen_genes": len(scores), "matched_screened_genes": int(include.sum()),
            "finite_screen_values": int(np.isfinite(values).sum()), "donor_exposure": donor["rna_role"],
            "license_status": "publisher supplementary terms not confirmed for fitting",
            "source_evidence": [evidence(rna_file, ROSSITER_GEO + "suppl/GSE164693_RAW.tar"), evidence(score_file, ROSSITER_CDN)],
            "artifact": path.name, "sha256": file_digest(path)}


def build(args):
    os.umask(0o077)
    args.out.mkdir(parents=True, exist_ok=True)
    db = RNA(args.depmap, args.original, args.vocab, args.frozen, args.cellosaurus)
    raw = args.raw
    ort_path = args.previous_raw / "ortmayr-source-data.xlsx"
    amount, rates, rate_errors, volume, ort_ann = ortmayr(ort_path)
    ort_ann.to_csv(args.out / "ortmayr_ion_annotations.csv", index=False)
    ort_sources = [evidence(ort_path, ORTMAYR), evidence(raw / "ortmayr-methods.pdf", ORTMAYR_METHODS)]
    mean, raw_reps, nci_all = (raw / name for name in ("nci-metabolon.zip", "nci-metabolon-all.zip", "nci-target-measurements.zip"))
    metab, nci_ann, reps, metabolon_mean = metabolon(mean, raw_reps, nci_all)
    nci_ann.to_csv(args.out / "metabolon_feature_metadata.csv", index=False)
    ch_path = raw / "chen-original.xlsx"
    trace, trace_ids, trace_qc = chen(ch_path)
    workbook_core = {
        "reported_channels_monitored": 219, "detected_channels_reported_in_study": 140,
        "variable_channels_reported_in_study": 111, "stage": "A2", "fit_eligible": False,
        "access": "official PMC returned browser verification; Science returned 403 and official PMC cloud inventory omitted any spreadsheet",
        "partial_endpoint": "11 cell lines and 20 exchange reactions distributed by original 2025 follow-up authors",
        "source": "https://doi.org/10.1126/science.1218595",
    }
    core_path = args.huijer / "data/exchange_fluxes/exchangeFluxes_NCI60_formatted.txt"
    core = pd.read_csv(core_path, sep="\t", index_col=0).iloc[:, 1:].T
    studies = {
        "jain_huijer_exchange": (core, {
            "assay_unit": "mmol/g dry weight/hour as distributed in the Huijer follow-up; external net exchange rate",
            "source_evidence": [evidence(core_path, CORE_REANALYSIS)],
            "license_status": "original Jain full data reuse and authoritative sheet unresolved; local evidence only",
            "scope": "Processed subset reusing Jain measurements. Existing v1 already had these assay observations.",
        }),
        "ortmayr_intracellular": (amount, {
            "assay_unit": "author-reported fitted relative intracellular ion abundance, worksheet Met_alpha",
            "source_evidence": ort_sources,
            "license_status": "CC BY 4.0 article and supplied original supplemental data; reserved for validation",
            "scope": "Ion annotation is putative; multiple identities possible. Published line-level slopes use a "
                     "joint 54-line intercept, pooled controls and globally selected informative ions, then a shared "
                     "volume correction. Plate intensities and fit-only normalization inputs were not released in "
                     "the inspected supplement. Near-background measurements remain absent.",
        }),
        "ortmayr_glucose_lactate": (rates, {
            "assay_unit": "fmol/h/Volume(AU), study-specific normalization",
            "source_evidence": ort_sources,
            "scope": "Glucose kept as source-reported in this workbook snapshot because its header says secretion. "
                     "Supplementary Methods identify glucose uptake and lactate secretion. Published values use the "
                     "same joint 54-line volume correction as the intracellular profile.",
            "license_status": "CC BY 4.0 article and supplied original supplemental data; reserved for validation",
        }),
        "nci_metabolon": (metab, {
            "assay_unit": "relative abundance by LC/MS and GC/MS, NCI aggregate cellular levels",
            "source_evidence": [
                evidence(mean, DTP_ZIP + "WEB_DATA_METABOLON.ZIP" + DTP_VERSION),
                evidence(raw_reps, DTP_ZIP + "WEB_DATA_METABOLON_ALL.ZIP" + DTP_VERSION),
                evidence(nci_all, DTP_ZIP + "WEB_DATA_ALL_MT.ZIP" + DTP_VERSION),
            ],
            "license_status": "Official NCI public-use source; no separate Metabolon training or redistribution terms verified",
            "scope": "Relative source values; possible source-level censoring or replacement cannot be identified, so availability outside fitting only.",
            "replicate_rows": len(reps), "replicate_profiles": reps.SAMPLENAME.nunique(),
            "replicate_source_features": 353, "averaged_features": len(nci_ann),
            "ambiguous_replicate_feature": "glyceric acid appears twice in the individual export with no stable channel identifier. "
                                           "The aggregate release includes one channel under that display title.",
        }),
    }
    identities = [db.resolve(label) for targets, _ in studies.values() for label in targets.index]
    # Require source library numbers plus agreement of the exact model across all resolving workbook aliases.
    trace_model = {}
    for sample, names in trace_ids.items():
        matches = [db.resolve(label, chen=True) for label in names]
        all_models = {row["model"] for row in matches if row["model"]}
        concordant = next(iter(all_models)) if len(all_models) == 1 else ""
        if concordant:
            trace_model[sample] = next(row for row in matches if row["model"] == concordant)
    identities += list(trace_model.values())
    db.load(identities)
    summary = {"jain_full_database_s1": workbook_core, "studies": {}}
    for name, (targets, claims) in studies.items():
        summary["studies"][name] = orthogonal_packet(args.out, name, targets, db.join(targets.index), db, claims)
    summary["studies"]["nci_metabolon"]["observed_values_scope"] = "Finite release cells with unknown source imputation status"
    summary["studies"]["nci_metabolon"]["replicate_qc"] = metabolon_replication_qc(metabolon_mean, reps, db.join(metab.index))
    summary["ortmayr_separate_exchange_candidate"] = ortmayr_exchange_candidate(
        args.out, rates, rate_errors, volume, db.join(rates.index), db,
        args.previous_raw.parent / "verified" / "ortmayr_intracellular_validation.npz", ort_sources,
    )
    resolved_traces = []
    for label in trace.index:
        ident = trace_model.get(int(label.split(":", 1)[0]))
        resolved_traces.append(ident or {"model": "", "donor": "", "rna_role": "source_alias_conflict_or_unresolved"})
    trace_lookup = pd.DataFrame(resolved_traces, index=trace.index)
    trace_lookup["rna_pair_eligible"] = trace_lookup.model.isin(db.values.index) & trace_lookup.rna_role.isin(
        {"protected", "shared_with_prior_fitting_donor", "not_seen_in_frozen_rna_registry"},
    )
    trace_lookup["rna_gene_coverage"] = trace_lookup.model.map(
        {model: float(np.isfinite(row).mean()) for model, row in zip(db.values.index, align(db.values, db.axis), strict=True)},
    ).fillna(0.0)
    trace_lookup["rna_pair_eligible"] &= trace_lookup.rna_gene_coverage.ge(.85)
    summary["studies"]["chen_nsclc_mid"] = orthogonal_packet(
        args.out, "chen_nsclc_mid", trace, trace_lookup, db,
        {"assay_unit": "percentage mass isotopologue distribution, original reported replicate means",
         "subassay_qc": trace_qc, "source_evidence": [evidence(ch_path, CHEN_ORIGINAL)],
         "license_status": "author raw study repository has no explicit dataset license; no training admission",
         "scope": "Glucose/glutamine, 6/24h, and individual isotopologues kept separate. No conversion to flux."},
    )
    summary["studies"]["rossiter"] = rossiter(raw, args.out, db)
    summary["rna_provenance"] = [evidence(db.source, "https://ndownloader.figshare.com/files/46490878"),
                                 evidence(args.depmap / "Model.csv", "https://ndownloader.figshare.com/files/46489732"),
                                 evidence(args.cellosaurus, "https://ftp.expasy.org/databases/cellosaurus/cellosaurus.txt"),
                                 evidence(args.frozen / "prepared" / "split.npz", "local frozen v1.1")]
    summary["withheld_fitting"] = True
    json_write(args.out / "functional_v12_audit.json", summary)
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("raw", "previous-raw", "depmap", "original", "vocab", "frozen", "cellosaurus", "huijer", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    build(parser.parse_args())


if __name__ == "__main__":
    main()
