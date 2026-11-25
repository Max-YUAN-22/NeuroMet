"""Build measured validation packs and audit source joins for functional candidates."""
import argparse
from collections import Counter
import gzip
import json
import os
from pathlib import Path
import re
import tarfile

import numpy as np
import pandas as pd
from openpyxl import load_workbook

from data_pipeline.download import file_digest
from metacompass.expanded_registry import key
from metacompass.v71_data import json_write
from metacompass.v8_perturb import held_gene


def series_samples(path):
    rows = []
    for line in path.read_text().splitlines():
        if line.startswith("^SAMPLE = "):
            rows.append({"gsm": line.partition(" = ")[2]})
        elif rows and line.startswith("!Sample_title = "):
            rows[-1]["title"] = line.partition(" = ")[2]
        elif rows and line.startswith("!Sample_characteristics_ch1 = "):
            name, sep, value = line.partition(" = ")[2].partition(": ")
            if sep:
                rows[-1][name] = value
    if not rows or len({x["gsm"] for x in rows}) != len(rows):
        raise ValueError(f"Invalid GEO sample bundle: {path}")
    return pd.DataFrame(rows)


def nci_alias(name):
    value = re.sub(r"[^A-Z0-9]", "", str(name).upper())
    return {"SR786": "SR", "MDAMB231ATCC": "MDAMB231"}.get(value, value)


def nci_exchange(repo, out):
    x_path = repo / "data/rna_seq/nci_60_cell_lines_tpm.csv"
    y_path = repo / "data/exchange_fluxes/exchangeFluxes_NCI60_formatted.txt"
    x = pd.read_csv(x_path, index_col="gene").T
    y = pd.read_csv(y_path, sep="\t", index_col=0).iloc[:, 1:].T
    x.index, y.index = x.index.map(nci_alias), y.index.map(nci_alias)
    x.columns = x.columns.str.replace(r"\.\d+$", "", regex=True)
    x = x.loc[:, ~x.columns.duplicated(keep=False)]
    if not x.index.is_unique or not y.index.is_unique or not y.columns.is_unique:
        raise ValueError("Ambiguous NCI-60 identity or exchange axis")
    shared = sorted(set(x.index) & set(y.index))
    x, y = x.loc[shared], y.loc[shared]
    values, rates = x.to_numpy(np.float32), y.to_numpy(np.float32)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Unexpected units in the released NCI-60 TPM matrix")
    np.savez_compressed(out / "nci60_exchange_validation.npz",
                        cell_lines=np.asarray(shared), orthogonal_rna_tpm=values,
                        genes=x.columns.to_numpy(dtype=str), measured_exchange=rates,
                        observed=np.isfinite(rates), exchange_ids=y.columns.to_numpy(dtype=str))
    return {"paired_profiles": len(shared), "measured_exchange_channels": y.shape[1],
            "finite_values": int(np.isfinite(rates).sum()),
            "source_sha256": {"RNA": file_digest(x_path), "exchange": file_digest(y_path)},
            "match_type": "exact normalized reported cell-line aliases across different collections",
            "units": "TPM; Robinson-formatted CORE rates, mmol/g dry weight/hour", "role": "external_functional"}


def gdsc(workbook, model_path, registry, out):
    meta = pd.read_csv(model_path, dtype=str).dropna(subset=["COSMICID", "PatientID"])
    meta["COSMICID"] = meta.COSMICID.str.replace(r"\.0$", "", regex=True)
    id_map = meta.loc[~meta.COSMICID.duplicated(keep=False)].set_index("COSMICID")
    source = pd.read_excel(workbook, usecols=["COSMIC_ID", "DRUG_ID", "LN_IC50", "AUC"])
    rows = pd.read_csv(registry / "profiles.csv", dtype={"row": int}).set_index("profile_sha256")
    protected = set(pd.read_csv(registry / "protected_donors.csv").donor_sha256)
    source["COSMIC"] = source.COSMIC_ID.astype("Int64").astype(str)
    source["model"] = source.COSMIC.map(id_map.ModelID)
    source["donor"] = source.COSMIC.map(id_map.PatientID).map(lambda x: f"depmap/{x}" if pd.notna(x) else "")
    source["profile_sha256"] = [key(f"{d}/{m}") if d and pd.notna(m) else ""
                                for d, m in zip(source.donor, source.model, strict=True)]
    source["has_rna"] = source.profile_sha256.isin(rows.index)
    joined = source.loc[source.has_rna & source.DRUG_ID.notna()].copy()
    is_dup = joined.duplicated(["profile_sha256", "DRUG_ID"], keep=False)
    joined = joined.loc[~is_dup]
    p = joined.pivot(index="profile_sha256", columns="DRUG_ID", values="LN_IC50")
    a = joined.pivot(index="profile_sha256", columns="DRUG_ID", values="AUC").reindex_like(p)
    rna = rows.loc[p.index]
    targets = np.stack([p.to_numpy(np.float32), a.to_numpy(np.float32)], axis=2)
    eligible = ~rna.donor_sha256.isin(protected)
    np.savez_compressed(out / f"{workbook.stem}_paired_audit.npz",
                        rna_rows=rna.row.to_numpy(np.int64), drug_ids=p.columns.to_numpy(dtype=str),
                        endpoint=np.array(["LN_IC50", "AUC"]), values=targets, observed=np.isfinite(targets),
                        protected=~eligible.to_numpy(), split=rna.split.to_numpy(dtype=str))
    return {"source_rows": len(source), "source_cell_models": source.COSMIC.nunique(),
            "rna_joined_readouts": len(joined), "paired_profiles": len(p),
            "paired_donors": int(rna.donor_sha256.nunique()), "unique_candidate_targets": p.shape[1],
            "ambiguous_measurements_excluded": int(is_dup.sum()),
            "protected_profiles": int((~eligible).sum()), "available_non_protected_values": int(np.isfinite(targets[eligible]).sum()),
            "source_sha256": file_digest(workbook), "role": "quarantine",
            "reason": "Exact COSMIC joins audited. Custom-use GDSC release and distinct endpoint policy pending approval."}




def gdsc_academic_packets(joined, registry, raw, out):
    """Keep internal-research-only GDSC measures in an explicit optional overlay."""
    out.mkdir(parents=True, exist_ok=True)
    registry = pd.read_csv(registry / "raw_aliases.private.csv", dtype=str).query('source == "DepMap"')
    registry["row"] = registry["row"].astype(int)
    if registry.row.duplicated().any():
        raise ValueError("Ambiguous RNA row in the frozen DepMap identity crosswalk")
    registry = registry.set_index("row")
    for name in ("GDSC1", "GDSC2"):
        with np.load(joined / f"{name}_paired_audit.npz", allow_pickle=False) as f:
            eligible = ~f["protected"]
            rows = registry.loc[f["rna_rows"][eligible]]
            for j, endpoint in enumerate(f["endpoint"]):
                path = out / f"{name}_{endpoint}.npz"
                labels = f["values"][eligible, :, j]
                np.savez_compressed(path, profiles=rows.profile_id.to_numpy(dtype=str),
                                    donors=rows.canonical_donor.to_numpy(dtype=str), targets=labels,
                                    features=f["drug_ids"])
                json_write(path.with_suffix(".json"), {
                    "stage": "A5", "tier": "B", "role": "fit", "task": "drug", "measured": True,
                    "imputation": "none", "assay_unit": str(endpoint), "uses_registered_rna": True,
                    "identity_evidence": "Unique release COSMIC ID joined to frozen DepMap model and PatientID.",
                    "license_evidence": "https://depmap.sanger.ac.uk/documentation/data-usage-policy/",
                    "license_scope": "Internal research only; retain files and derivatives in a private overlay.",
                    "exact_download": f"https://cog.sanger.ac.uk/cancerrxgene/GDSC_release8.5/{name}_fitted_dose_response_27Oct23.xlsx",
                    "source_sha256": file_digest(raw / f"{name}.xlsx"),
                    "packet_sha256": file_digest(path),
                })

def tissue_group(value):
    value = re.sub(r"[^a-z]", "", str(value).lower())
    if value in {"adjkid", "adjacentkidney", "adjacentnormal"}:
        return "adjacent_kidney"
    if "metasta" in value:
        return "metastasis"
    if "primary" in value:
        return "primary"
    return ""


def table_rows(path, sheet=0):
    with path.open("rb") as stream:
        book = load_workbook(stream, read_only=True, data_only=True)
        try:
            return list(book.worksheets[sheet].values)
        finally:
            book.close()


def number(value):
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else np.nan


def bezwada(raw, out):
    path = raw / "GSE251905_Extended_Data_Table_2.xlsx"
    sheet = table_rows(path)
    pairs = [(str(p), tissue_group(t)) for p, t in zip(sheet[1][1:], sheet[2][1:], strict=True)]
    counts = Counter(pairs)
    index = {pair: i for i, pair in enumerate(pairs) if pair[1] and counts[pair] == 1}
    data = [row for row in sheet[4:] if row[0]]
    genes = np.array([row[0] for row in data], dtype=str)
    if len(set(genes)) != len(genes):
        raise ValueError("Repeated gene symbols in the Bezwada public RNA axis")
    x = np.array([[number(v) for v in row[1:]] for row in data], np.float32).T
    reports = {}
    for suffix, tracer in ((6, "glucose"), (7, "acetate"), (8, "glutamine")):
        source = raw / f"bezwada-supp-{suffix}.xlsx"
        values = table_rows(source)
        label_rows = [row for row in values if re.search(r"m\s*\+\s*\d+", str(row[0]), re.I)]
        targets = np.array([str(row[0]).strip() for row in label_rows])
        if len(targets) != len(set(targets)) or not len(targets):
            raise ValueError("Ambiguous Bezwada isotopologue axis")
        columns = [(i, (str(p), tissue_group(t))) for i, (p, t) in enumerate(
            zip(values[1], values[3], strict=True)) if i and (str(p), tissue_group(t)) in index]
        y = np.array([[number(row[i]) for row in label_rows] for i, _ in columns], np.float32)
        if not len(y):
            reports[tracer] = {"paired_donor_tissue_groups": 0, "source_sha256": file_digest(source)}
            continue
        keep = np.isfinite(y).any(1)
        columns = [value for value, use in zip(columns, keep, strict=True) if use]
        y = y[keep]
        source_rows = np.array([index[pair] for _, pair in columns])
        rna_rows, remap = np.unique(source_rows, return_inverse=True)
        donors = np.array([pairs[i][0] for i in rna_rows])
        tissue = np.array([pairs[i][1] for i in rna_rows])
        np.savez_compressed(out / f"bezwada_{tracer}_validation.npz",
                            rna_log2_cpm=x[rna_rows], genes=genes, donor=donors, tissue=tissue,
                            readout_rna_row=remap, isotope_fraction=y, observed=np.isfinite(y),
                            source_column=np.array([i+1 for i, _ in columns]), targets=targets)
        reports[tracer] = {"paired_donor_tissue_groups": len(rna_rows), "donors": len(set(donors)),
                           "isotope_columns": len(columns), "observed_iso_values": int(np.isfinite(y).sum()),
                           "role": "external donor/tissue-matched isotope validation",
                           "physical_specimen": "aliquot and sub-region crosswalk unresolved",
                           "source_sha256": file_digest(source)}
    return {"RNA_profiles": len(pairs), "RNA_genes": len(genes), "RNA_unit": "author log2(CPM)",
            "RNA_source_sha256": file_digest(path), "tracers": reports}


def scott(raw, out):
    tarpath = raw / "GSE299102_RAW.tar"
    x = {}
    with tarfile.open(tarpath) as tar:
        for item in tar.getmembers():
            match = re.fullmatch(r"(GSM\d+)_read_count_P(\d+)\.txt\.gz", item.name)
            if not (item.isfile() and match):
                raise ValueError("Unexpected member of the Scott GEO count archive")
            with gzip.GzipFile(fileobj=tar.extractfile(item)) as stream:
                frame = pd.read_csv(stream, sep="\t", names=["gene", "count"], index_col=0)
            if not frame.index.is_unique:
                raise ValueError("Repeated gene in Scott GEO count file")
            x[f"Patient {match[2]}"] = frame["count"]
    x = pd.DataFrame(x)
    source = raw / "scott-supp-3.xlsx"
    rows = table_rows(source)
    labels = {}
    for i, row in enumerate(rows[:-1]):
        if not any(str(cell).startswith("Patient ") for cell in rows[i+1][1:]):
            continue
        tissue, groups = "", {}
        for j, grp in enumerate(rows[i+1]):
            tissue = str(row[j] or tissue) if j > 0 else ""
            if grp in x and tissue in {"Tumor (Enhancing)", "Tumor (Non-enhancing)"}:
                groups[(grp, tissue)] = j
        for row_index, obs in enumerate(rows[i+2:], start=i+3):
            if not re.fullmatch(r"m\+\d+", str(obs[0])) and obs[0] != "Abundance":
                if obs[0] is None:
                    break
                continue
            if obs[0] == "Abundance":
                continue
            id_ = f"{row[0]}:{obs[0]}:row{row_index}"
            labels[id_] = {t: number(obs[j]) for t, j in groups.items()}
    summary = pd.DataFrame(labels, dtype=np.float32)
    summary = summary.loc[summary.notna().any(axis=1)]
    if not len(summary):
        raise ValueError("No patient-linked tumor isotope values")
    isotope = summary.to_numpy(np.float32)
    np.savez_compressed(out / "scott_tumor_isotope_validation.npz",
                        rna_counts=x.to_numpy(np.float32).T, genes=x.index.to_numpy(dtype=str),
                        donors=x.columns.to_numpy(dtype=str),
                        labels=isotope, observed=np.isfinite(isotope),
                        label_donor=np.array([x.columns.get_loc(id_) for id_, _ in summary.index]),
                        label_regions=np.array([t for _, t in summary.index]),
                        targets=summary.columns.to_numpy(dtype=str))
    return {"RNA_profiles": len(x.columns), "RNA_genes": len(x), "paired_donors": len(set(p for p, _ in summary.index)),
            "tumor_regions_with_labels": len(summary), "observed_isotope_values": int(np.isfinite(isotope).sum()),
            "role": "external patient-linked validation; tumor RNA subregion unknown",
            "rna_unit": "author GEO gene counts", "label_unit": "study-reported M+n percentages",
            "sha256": {"RNA": file_digest(tarpath), "isotope": file_digest(source)}}


def ortmayr(raw, repo, out):
    path = raw / "ortmayr-source-data.xlsx"
    values = table_rows(path, sheet=2)
    line = [nci_alias(str(label).split("_", 1)[-1]) for label in values[3][5:]]
    if len(set(line)) != len(line):
        raise ValueError("Ambiguous lines on the Ortmayr metabolomics axis")
    rna_path = repo / "data/rna_seq/nci_60_cell_lines_tpm.csv"
    rna = pd.read_csv(rna_path, index_col="gene").T
    rna.index = rna.index.map(nci_alias)
    shared = [x for x in line if x in rna.index]
    if not rna.index.is_unique:
        raise ValueError("Ambiguous NCI-60 RNA aliases")
    y = np.array([[number(v) for v in row[5:]] for row in values[4:]], np.float32).T
    y = y[[line.index(x) for x in shared]]
    target = np.array([f"Ortmayr:{i}:{row[0]}:{row[1]}:{row[2]}" for i, row in enumerate(values[4:])])
    rates = table_rows(path, sheet=6)
    rows = {nci_alias(row[0]): [number(row[1]), number(row[3])] for row in rates[3:] if row[0]}
    exchange = np.asarray([rows.get(n, [np.nan, np.nan]) for n in shared], np.float32)
    np.savez_compressed(out / "ortmayr_intracellular_validation.npz",
                        cell_lines=np.array(shared), rna_tpm=rna.loc[shared].to_numpy(np.float32),
                        rna_features=rna.columns.to_numpy(dtype=str), metabolite_relative_abundance=y,
                        metabolite_features=target, metabolite_observed=np.isfinite(y),
                        exchange_rates=exchange, exchange_observed=np.isfinite(exchange),
                        exchange_features=np.array(["lactate_secretion", "glucose_exchange"]))
    return {"source_cell_lines": len(line), "paired_profiles": len(shared), "targets": y.shape[1],
            "abundance_observed": int(np.isfinite(y).sum()), "exchange_observed": int(np.isfinite(exchange).sum()),
            "role": "external validation conditional on identity, source collection differs",
            "label_type": "author abundance estimates derived from multiple measured ion intensities",
            "source_sha256": {"metabolic": file_digest(path), "RNA": file_digest(rna_path)}}


def rppa(rppa_path, rna_path, registry, out):
    """Build a validation view at the unique case and TCGA tissue-code resolution."""
    regex = re.compile(r"^(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})-([0-9]{2})")
    def specimen(x):
        m = regex.match(x)
        return "-".join(m.groups()) if m else ""
    frame = pd.read_csv(rppa_path, sep="\t")
    frame["specimen"] = frame.SampleID.map(specimen)
    frame = frame.loc[frame.specimen.ne("") & ~frame.specimen.duplicated(keep=False)].set_index("specimen")
    protected = set(pd.read_csv(registry / "protected_donors.csv").donor_sha256)
    genes = pd.read_csv(registry / "bulkformer_genes.csv").ensembl_gene.to_numpy(dtype=str)
    pos = {g: i for i, g in enumerate(genes)}
    with gzip.open(rna_path, "rt") as stream:
        original_rna = stream.readline().rstrip("\r\n").split("\t")[1:]
        sample_keys = [specimen(x) for x in original_rna]
        counts = Counter(sample_keys)
        j = [i for i, x in enumerate(sample_keys) if x in frame.index and counts[x] == 1]
        keys, cols = [sample_keys[i] for i in j], np.asarray(j)
        x = np.full((len(keys), len(pos)), np.nan, np.float32)
        unique = set()
        for line in stream:
            feature, sep, values = line.partition("\t")
            item = pos.get(feature.split(".", 1)[0])
            if item is None:
                continue
            if item in unique:
                raise ValueError("Repeated TCGA expression feature on versionless axis")
            unique.add(item)
            iso = np.fromstring(values, sep="\t", dtype=np.float32)
            if len(iso) != len(original_rna):
                raise ValueError("RNA matrix row differs from declared sample axis")
            x[:, item] = iso[cols]
    measured = frame.loc[keys].drop(columns=["SampleID", "TumorType"])
    y = measured.to_numpy(np.float32)
    donor = np.asarray([k.rsplit("-", 1)[0] for k in keys])
    excluded = np.array([key("tumor/"+v) in protected for v in donor])
    np.savez_compressed(out / "tcga_rppa_validation.npz", rna_native=x, genes=genes,
                        y=y, observed=np.isfinite(y), identifiers=np.asarray(keys), donor=donor,
                        holdout_related=excluded, protein_features=measured.columns.to_numpy(dtype=str))
    return {"source_RPPA_rows": len(frame), "matched_case_sample_type_rows": len(keys),
            "paired_donors": len(set(donor)), "protected_rows": int(excluded.sum()), "targets": y.shape[1],
            "observed_values": int(np.isfinite(y).sum()), "rna_unit": "Xena Toil native log2(TPM + 0.001)",
            "role": "source-harmonized RPPA validation track; full aliquot equivalence unresolved",
            "source_sha256": {"RPPA": file_digest(rppa_path), "RNA": file_digest(rna_path)}}

def perturbation_partition(rpe, k562, tahoe, registry, models, lines, out):
    result = {}
    partitions = []
    for name, path in (("Replogle_RPE1", rpe), ("Replogle_K562", k562)):
        with np.load(path, allow_pickle=False) as f:
            target = f["vocabulary"][f["target"]]
            declared = f["held"]
        expected = np.array([held_gene(x, 3019) for x in target])
        if not np.array_equal(declared, expected) or set(target[declared]) & set(target[~declared]):
            raise ValueError(f"Incompatible Replogle shared-target split: {name}")
        partitions.append((set(target[~declared]), set(target[declared])))
        result[name] = {"conditions": len(target), "fit": int((~declared).sum()), "held": int(declared.sum())}
    if (partitions[0][0] | partitions[1][0]) & (partitions[0][1] | partitions[1][1]):
        raise ValueError("A perturbation target crosses the global Replogle split")

    from metacompass.v8_tahoe_matched import transfer_holdout

    with np.load(tahoe, allow_pickle=False) as pack:
        data = dict(pack)
    fit_lines = set(data["line"][~data["held"]])
    held_lines = set(data["line"][data["held"]])
    if fit_lines & held_lines:
        raise ValueError("Tahoe cell-line split overlaps")
    named_protocol = registry
    # Reuse the published RRID/model mapping against the newly assembled downstream split.
    # Original deltas and targets in this inherited artifact are kept separately.
    identities, overlap, unresolved = transfer_holdout(
        fit_lines | held_lines, named_protocol, lines, models, include_inner=True
    )
    safe_fit = ~data["held"] & ~np.isin(data["line"], list(overlap | unresolved))
    if set(identities[x] for x in data["line"][safe_fit]) & set(identities[x] for x in data["line"][~safe_fit]):
        raise ValueError("An alias crosses the Tahoe donor holdout")
    rows = np.arange(len(safe_fit))
    # Additional plate-disjoint indexing. Matching vehicle context is also plate-specific.
    train_plates = np.array([p for p in sorted(set(data["plate"])) if int(p) not in {13, 14}])
    plate_fit = safe_fit & np.isin(data["plate"], train_plates)
    plate_eval = safe_fit & ~np.isin(data["plate"], train_plates)
    if set(data["condition"][plate_fit]) & set(data["condition"][plate_eval]):
        raise ValueError("A vehicle well-group crosses the plate-disjoint split")
    csv = out / "tahoe_expanded_split.npz"
    np.savez_compressed(csv, legacy_row=rows, compatible_cellline_fit=safe_fit,
                        plate_disjoint_fit=plate_fit, plate_disjoint_eval=plate_eval)
    result["replogle_global_target_union"] = {
        "fitting_targets": len(partitions[0][0] | partitions[1][0]),
        "held_targets": len(partitions[0][1] | partitions[1][1]),
        "target_overlap_between_fitting_and_held": 0,
    }
    result["Tahoe_14"] = {"conditions": len(rows), "input_fit": int((~data["held"]).sum()),
                           "input_hold": int(data["held"].sum()),
                           "matched_vehicle_contexts": len(set(data["condition"])),
                           "additional_removed_for_expanded_overlap": int((~data["held"]).sum()-safe_fit.sum()),
                           "downstream_compatible_fit": int(safe_fit.sum()),
                           "plate_disjoint_fit": int(plate_fit.sum()), "plate_disjoint_eval": int(plate_eval.sum()),
                           "resolution": "one reported line/plate/compound-dose delta; individual wells not available"}
    json_write(out / "perturbation_audit.json", result)
    return result


def run(raw, registry, meta, repo, out, academic=None, xena_rna=None):
    os.umask(0o077)
    out.mkdir(parents=True, exist_ok=True)
    result = {"GEO": {}, "cell_line_function": {}}
    for accession in ("GSE251905", "GSE273646", "GSE299102", "GSE312748"):
        samples = series_samples(raw / f"{accession}.samples.txt")
        result["GEO"][accession] = {"RNA_sample_records": len(samples),
                                   "metadata_sha256": file_digest(raw / f"{accession}.samples.txt")}
        if accession == "GSE273646":
            count = pd.read_csv(raw / f"{accession}_countdata.csv.gz", index_col=0)
            expected = [str(i).replace("Clofibric acid", "Clofibric.acid") for i in samples.treatment]
            expected = ["BMP" if i == "ER+BMP" else i for i in expected]
            seen = Counter()
            fields = []
            for group in expected:
                fields.append(group+"_"+("a" if seen[group] == 0 else "b"))
                seen[group] += 1
            if set(fields) != set(count.columns) or not count.index.is_unique:
                raise ValueError("Willemsen author count and GEO sample identifiers disagree")
            val = count[fields].to_numpy(np.float32).T
            if not np.isfinite(val).all() or (val < 0).any() or not np.equal(val, np.floor(val)).all():
                raise ValueError("Expected the author RNA-seq count matrix")
            np.savez_compressed(out/"willemsen_rna_validation.npz", counts=val,
                                source_genes=count.index.to_numpy(dtype=str), treatments=np.array(expected),
                                samples=samples.gsm.to_numpy(dtype=str))
            result["GEO"][accession].update(
                donor_contexts=int(samples["cell line"].nunique()), conditions=dict(seen), genes=len(count),
                paired_metabolic_assay_profiles=0, explicit_same_vehicle_controls=0,
                role="external RNA response; ER+BMP biological reference, solvent equivalence unresolved")
    result["GEO"]["GSE251905"]["donor_tissue_join"] = bezwada(raw, out)
    result["GEO"]["GSE299102"]["patient_join"] = scott(raw, out)
    result["cell_line_function"]["NCI60_CORE"] = nci_exchange(repo, out)
    result["cell_line_function"]["Ortmayr"] = ortmayr(raw, repo, out)
    if xena_rna is not None:
        result["RPPA"] = rppa(raw / "TCGA-RPPA-pancan-clean.txt", xena_rna, registry, out)
    for name in ("GDSC1", "GDSC2"):
        result["cell_line_function"][name] = gdsc(raw / f"{name}.xlsx", meta, registry, out)
    if academic is not None:
        gdsc_academic_packets(out, registry, raw, academic)
    json_write(out / "functional_audit.json", result)
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("raw", "registry", "meta", "repo", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--academic", type=Path)
    cli.add_argument("--xena-rna", type=Path)
    print(json.dumps(run(**vars(cli.parse_args())), indent=2))


if __name__ == "__main__":
    main()
