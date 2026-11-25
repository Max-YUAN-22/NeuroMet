"""Prepare specimen-level gastric and renal clinical cohorts alongside v1.0."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import subprocess
from urllib.parse import urlsplit, urlunsplit

import numpy as np
import pandas as pd

from data_pipeline.download import file_digest
from metacompass.expanded_cptac import PDC_TERMS, GDC_TERMS, api_query, biological, workbook_rows
from metacompass.expanded_gdc import fetch, md5
from metacompass.expanded_registry import key
from metacompass.v71_data import json_write

STUDIES = {
    "PDC000621": ("PDC000614", "PDC000615"),
    "PDC000544": ("PDC000464", "PDC000465"),
}
NONCC_PAPER = "https://doi.org/10.1016/j.xcrm.2024.101547"
LABEL_FILES = {
    "PDC000614": "CPTAC4_Gastric_Cancer_JHU_Proteome.tmt18.tsv",
    "PDC000615": "CPTAC4_Gastric_Cancer_JHU_Phosphoproteome.phosphosite.tmt18.tsv",
    "PDC000464": "CPTAC3_non-ccRCC_JHU_Proteome.tmt11.tsv",
    "PDC000465": "CPTAC3_non-ccRCC_JHU_Phosphoproteome.phosphosite.tmt11.tsv",
}
GASTRIC_PAPER = "https://doi.org/10.1016/j.xcrm.2026.102756"
LINKED = "https://www.linkedomics.org/data_download/CPTAC-GC/"
CDAP = "https://pdc.cancer.gov/pdc-docs/data-analysis-guides"


def rows_at(path):
    return pd.read_csv(path, sep="\t", dtype=str).fillna("")


def acquire_pdc(cptac, out):
    """Retrieve the PDC-native CDAP quantitative matrices with pinned source checksums."""
    dest = out / "pdc"
    dest.mkdir(parents=True, exist_ok=True)

    def download(item):
        accession, filename = item
        data = json.loads((cptac / "api" / f"{accession}.json").read_text())
        asset, = [x for x in data["filesPerStudy"] if x["file_name"] == filename]
        path = dest / filename

        def verified(local):
            return (local.exists() and local.stat().st_size == int(asset["file_size"])
                    and md5(local) == asset["md5sum"])

        query = (f'filesPerStudy(study_id: {json.dumps(asset["study_id"])}, '
                 f'file_name: {json.dumps(filename)}, offset: 0, limit: 20)'
                 ' {file_id signedUrl {url}}')
        match, = [r for r in api_query(query)["filesPerStudy"] if r["file_id"] == asset["file_id"]]
        response = match["signedUrl"]
        url = response["url"] if isinstance(response, dict) else response[0]["url"]
        location = urlsplit(url)
        if not verified(path):
            temp = path.with_suffix(".part")
            try:
                subprocess.run(
                    ["curl", "--silent", "--fail", "--location", "--max-time", "240", "--retry", "1",
                     "--max-filesize", asset["file_size"], "--output", str(temp), url],
                    capture_output=True, check=True, timeout=500)
                if not verified(temp):
                    raise ValueError(f"{filename}: PDC integrity mismatch")
                temp.replace(path)
            finally:
                temp.unlink(missing_ok=True)
        return accession, {
            **asset, "stable_url": urlunsplit((location.scheme, location.netloc, location.path, "", "")),
            "graphql_file_lookup": query, "path": str(path), "sha256": file_digest(path),
            "study_versions": data["studyCatalog"], "license": "CC-BY-4.0", "license_evidence": PDC_TERMS,
        }

    with ThreadPoolExecutor(max_workers=4) as pool:
        assets = dict(pool.map(download, LABEL_FILES.items()))
    json_write(out / "pdc_assets.json", assets)
    return assets


def select_exact(cptac):
    labels = rows_at(cptac / "author_matrix_specimens.tsv")
    rna = rows_at(cptac / "gdc_rna_files.tsv").set_index("gdc_file_id", drop=False)
    if not rna.index.is_unique:
        raise ValueError("Duplicate GDC files in v1.0 receipt")
    rows = labels[labels.pdc_study_id.isin(STUDIES) & labels.gdc_rna_file_ids.isin(rna.index)
                  & labels.finite_values.ne("0") & labels.source_excluded.eq("False")].copy()
    join_columns = ["case_submitter_id", "sample_submitter_id"]
    matched = rows.join(rna[join_columns], on="gdc_rna_file_ids", rsuffix="_rna", validate="many_to_one")
    if any(not matched[c].equals(matched[f"{c}_rna"]) for c in join_columns):
        raise ValueError("GDC file and PDC sample crosswalk disagree")
    return rows, rna


def acquire_rna(cptac, out, selected, rna, workers):
    download_dir = out / "gdc"
    download_dir.mkdir(exist_ok=True)
    file_ids = sorted(set(selected.gdc_rna_file_ids))

    def download(ident):
        row = rna.loc[ident]
        existing = cptac / "downloads" / "gdc" / f"{ident}.tsv"
        try:
            if (existing.exists() and existing.stat().st_size == int(row.file_size)
                    and md5(existing) == row.md5sum):
                path = existing
            else:
                path = fetch(row, download_dir)
            return ident, {"path": str(path), "url": row.gdc_rna_url, "md5": row.md5sum,
                           "bytes": path.stat().st_size, "sha256": file_digest(path)}
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            message = str(exc.stderr or exc) if isinstance(exc, subprocess.CalledProcessError) else str(exc)
            return ident, {"error": message, "url": row.gdc_rna_url, "md5": row.md5sum}

    assets = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for ident, record in pool.map(download, file_ids):
            assets[ident] = record
            if len(assets) % 10 == 0:
                json_write(out / "gdc_assets.json", assets)
    json_write(out / "gdc_assets.json", assets)
    return assets


def expression(assets, genes):
    values = {}
    for ident, asset in assets.items():
        if "error" in asset:
            continue
        path = Path(asset["path"])
        if path.stat().st_size != asset["bytes"] or md5(path) != asset["md5"]:
            raise ValueError(f"Integrity mismatch: {ident}")
        frame = pd.read_csv(path, skiprows=1, sep="\t", usecols=["gene_id", "tpm_unstranded"])
        identifiers = frame.gene_id.str.replace(r"\.\d+(?=_|$)", "", regex=True)
        frame = frame.set_index(identifiers)
        if not frame.index.is_unique:
            raise ValueError("Duplicate Ensembl IDs after version normalization")
        vector = frame.tpm_unstranded.reindex(genes).to_numpy(np.float32)
        if np.isinf(vector).any() or (vector < 0).any() or not np.isfinite(vector).any():
            raise ValueError(f"Invalid TPM vector: {ident}")
        values[ident] = vector
    return values


def source_matrices(cptac, accession, receipt, specimens):
    path = Path(receipt["path"])
    if file_digest(path) != receipt["sha256"]:
        raise ValueError(f"Changed PDC matrix: {accession}")
    data = json.loads((cptac / "api" / f"{accession}.json").read_text())
    rows = pd.DataFrame([row for row in data["biospecimenPerStudy"] if biological(row)])
    id_columns = ["case_submitter_id", "sample_submitter_id"]
    columns = pd.read_csv(path, sep="\t", nrows=0).columns
    phospho = data["study"][0]["analytical_fraction"] == "Phosphoproteome"
    suffix = " Log Ratio" if phospho else " Unshared Log Ratio"
    rows["source_column"] = rows.aliquot_submitter_id + suffix
    rows = rows.loc[rows.source_column.isin(columns)]
    rows = rows.loc[~rows[id_columns].duplicated(keep=False) & ~rows.source_column.duplicated(keep=False)]
    paired = specimens.drop(columns="source_column").merge(rows[id_columns + ["source_column"]], on=id_columns, validate="one_to_one")
    features_column = columns[0]
    annotation = ["Organism", "Gene"] if phospho else ["Organism"]
    matrix = pd.read_csv(path, sep="\t", usecols=[features_column, *annotation, *paired.source_column],
                         dtype={features_column: str})
    known = (matrix.Organism.eq("Homo sapiens") & matrix[features_column].notna()
             & ~matrix[features_column].duplicated(keep=False))
    known &= ~matrix[features_column].isin(["Mean", "Median", "StdDev", "Std Dev", "Missing", "Count", "Gene", "Total"])
    labels = matrix.loc[known, paired.source_column].apply(pd.to_numeric)
    features = matrix.loc[known, features_column].to_numpy(str)
    return paired, features, matrix.loc[known, "Gene"].to_numpy(str) if phospho else features, labels.to_numpy(np.float32).T, phospho


def source_author_values(cptac, accession, matched):
    folder = cptac / "panels" / accession
    map_rows = rows_at(folder / "samples.tsv")
    features = rows_at(folder / "features.tsv")
    cols = pd.Index(map_rows.source_column)
    if not cols.is_unique or not matched.source_column.isin(cols).all():
        raise ValueError(f"{accession}: source column ID mismatch")
    with np.load(folder / "values.npz", allow_pickle=False) as file:
        data = file["abundance"][cols.get_indexer(matched.source_column)]
    return features, data


def renal_signal_packet(cptac, accession, rows, out, genes, lookup):
    feats, signals = source_author_values(cptac, accession, rows)
    def supported(encoded):
        evidence = json.loads(encoded)
        score = evidence.get("mzCloud Best Match", "")
        database_match = bool(score) and float(score) > 60
        mass_list = any(label.startswith("Mass List Match:") and value == "Single match found"
                        for label, value in evidence.items())
        return database_match or mass_list
    allowed = feats.annotation.map(supported)
    signals = signals[:, allowed]
    # Use the published intensity threshold and retain explicit missingness.
    signals[signals <= 10_000] = np.nan
    replicates = rows.groupby("gdc_rna_file_ids", sort=False).indices
    sample_values = []
    for indices in replicates.values():
        group = rows.iloc[indices]
        if group.aliquot_submitter_id.nunique() != 1:
            raise ValueError("Repeat intensity columns do not resolve to the same PDC aliquot")
        values = signals[indices]
        count = np.isfinite(values).sum(0)
        sample_values.append(np.divide(np.nansum(values, 0), count,
                                       out=np.full(values.shape[1], np.nan, np.float32), where=count > 0))
    first = rows.iloc[[positions[0] for positions in replicates.values()]]
    acquisition = json.loads((cptac / "pdc_downloads.json").read_text())
    source, = [entry for entry in acquisition
               if entry["pdc_study_id"] == accession and entry["file_name"] == "Metabolomics Data Analysis 2nd batch.xlsx"]
    if file_digest(Path(source["path"])) != source["sha256"]:
        raise ValueError("Changed author's intensity workbook")
    source = {**source, "paper": NONCC_PAPER, "technical_replicate_rule": "Mean of available intensity entries per aliquot.",
              "value_rule": "Original integrated peak areas > 10000. Retain annotation with mzCloud > 60 "
                            "or an unambiguous author mass-list assignment. Leave other cells missing.",
              "feature_semantics": "Compound Discoverer features with source annotations; no universal compound ID inferred."}
    fit = ~(first.protected | first.legacy_evaluation)
    result = {}
    for role, keep in (("fit", fit), ("legacy_evaluation", ~fit)):
        if not keep.any():
            continue
        result[role] = emit_panel(
            out, f"{accession}_measured_peak_area", first.loc[keep],
            feats.loc[allowed, "target_id"].to_numpy(str), genes, np.stack(sample_values)[keep], lookup,
            accession=accession, task="abundance", endpoint="metabolite_abundance",
            units="unlogged author Compound Discoverer integrated peak area",
            source=source, role=role,
        )
    return result


def gastric_qc(cptac, rows, gdc):
    path = cptac / "downloads" / "PDC000621" / "Figure1_Table_S1.xlsx"
    table = workbook_rows(path, "Derived_Features")
    names = ["Sample_ID", "passed_QC", "Has_RNA", "Has_Global_Protein", "Has_Phospho",
             "Has_Metabol", "Included_in_study", "tissue_type", "TMT18_set"]
    header = next(table)
    indices = [header.index(name) for name in names]
    qc = pd.DataFrame([[row[i] for i in indices] for row in table], columns=names)
    qc = qc[qc.Sample_ID.isin(rows.source_column)]
    flags = names[1:7]
    qc = qc.loc[qc[flags].eq(True).all(axis=1) & qc.TMT18_set.ne(13)]
    joined = rows.merge(qc, left_on="source_column", right_on="Sample_ID", validate="one_to_one")
    joined = joined.join(gdc[["gdc_tissue_type"]], on="gdc_rna_file_ids", validate="many_to_one")
    if not joined.tissue_type.replace({"NAT": "Normal"}).equals(joined.gdc_tissue_type):
        raise ValueError("Author tissue type differs from the exact GDC record")
    return joined.drop(columns=flags + ["Sample_ID", "tissue_type", "TMT18_set"])


def protect_rows(rows, registry):
    protected = set(pd.read_csv(registry / "protected_donors.csv").donor_sha256)
    legacy = pd.read_csv(registry / "profiles.csv", dtype=str)
    evaluation = set(legacy.loc[legacy["split"].ne("fitting"), "donor_sha256"])
    known = set(legacy.donor_sha256)
    rows = rows.copy()
    rows["canonical_donor"] = "tumor/" + rows.case_submitter_id
    digest = rows.canonical_donor.map(key)
    rows["protected"] = digest.isin(protected)
    rows["legacy_evaluation"] = digest.isin(evaluation)
    rows["legacy_donor"] = digest.isin(known)
    return rows


def emit_panel(out, name, rows, ids, genes, values, x, *, accession, task, endpoint, units,
               source, role, symbols=None, axis=None):
    result = {"accession": accession, "endpoint": endpoint, "units": units, "role": role}
    if np.isinf(values).any():
        raise ValueError(f"{name}: non-finite infinity in assay values")
    observed = np.isfinite(values)
    samples, retained = observed.any(1), observed.any(0)
    if not samples.any() or not retained.any():
        return dict(result, paired_profiles=0, donors=0, observed_labels=0, features=0)
    rows = rows.loc[samples]
    values, ids = values[samples][:, retained], ids[retained]
    if not rows.gdc_rna_file_ids.is_unique or not pd.Index(ids).is_unique:
        raise ValueError(f"{name}: non-unique RNA or assay identifiers")
    rna = np.stack([x[file] for file in rows.gdc_rna_file_ids])
    packet_directory = out / ("packets" if role == "fit" else "review")
    packet_directory.mkdir(exist_ok=True)
    path = packet_directory / f"{name}.npz"
    extra = {}
    if symbols is not None:
        extra["gene_anchor"] = np.array([axis.get(gene, -1) for gene in symbols[retained]], dtype=np.int64)[:, None]
    np.savez_compressed(
        path, profiles=("GDC:" + rows.gdc_rna_file_ids).to_numpy(str),
        donors=rows.canonical_donor.to_numpy(str), features=ids, rna=rna, genes=genes,
        targets=values, label_mask=np.isfinite(values), rna_mask=np.isfinite(rna), **extra,
    )
    result.update(
        paired_profiles=len(rows), donors=rows.canonical_donor.nunique(), observed_labels=int(np.isfinite(values).sum()),
        features=len(ids), rna_genes=len(genes), rna_min_observed=int(np.isfinite(rna).sum(1).min()),
        legacy_donors=rows.loc[rows.legacy_donor, "canonical_donor"].nunique(),
        packet=str(path), packet_sha256=file_digest(path),
    )
    if role == "fit":
        json_write(path.with_suffix(".json"), {
            **result, "stage": "A5", "tier": "A", "role": "fit", "task": task, "measured": True,
            "imputation": "none", "rna_unit": "TPM", "assay_unit": units,
            "identity_evidence": "PDC study aliquot and non-composite parent sample ID against file-associated GDC specimen.",
            "license_evidence": {"pdc": PDC_TERMS, "gdc": GDC_TERMS,
                                 "study": f"https://pdc.cancer.gov/pdc/study/{accession}"},
            "source_asset": source,
        })
    return result


def aml_audit(cptac):
    files = rows_at(cptac / "gdc_rna_files.tsv")
    specimens = rows_at(cptac / "author_matrix_specimens.tsv")
    output = {}
    for accession in ("PDC000561", "PDC000562"):
        assay = specimens[specimens.pdc_study_id.eq(accession)]
        pdc = json.loads((cptac / "api" / f"{accession}.json").read_text())
        candidates = files[files.case_submitter_id.isin(assay.case_submitter_id)]
        exact = candidates.merge(
            pd.DataFrame(pdc["biospecimenPerStudy"])[["case_submitter_id", "sample_submitter_id"]].drop_duplicates(),
            on=["case_submitter_id", "sample_submitter_id"],
        )
        output[accession] = {
            "processed_case_columns": assay.case_submitter_id.nunique(),
            "cases_with_public_GDC_STAR_counts": candidates.case_submitter_id.nunique(),
            "specimen_exact_GDC_links": len(exact), "train_eligible": False,
            "blocking_reason": (
                "Processed abundance columns are case-coded. Neither PDC assay specimen IDs nor GDC RNA "
                "specimen IDs give exact matches for these case columns. The paper uses marrow and blood; "
                "participant agreement alone does not establish specimen equivalence."
            ),
            "paper": "https://doi.org/10.1038/s43018-026-01175-6",
            "paper_source_policy": "The study's dataset includes open processed files and controlled dbGaP assets.",
            "official_repository": "https://github.com/Nesvilab/CPTAC_AML",
        }
    return output


def prepare(cptac, registry, out, bulk_axis, jobs, download):
    os.umask(0o077)
    out.mkdir(parents=True, exist_ok=True)
    matched, rna = select_exact(cptac)
    matched = protect_rows(matched, registry)
    gdc_assets = (acquire_rna(cptac, out, matched, rna, jobs) if download == "gdc"
                  else json.loads((out / "gdc_assets.json").read_text()))
    pdc_assets = (acquire_pdc(cptac, out) if download == "pdc"
                  else json.loads((out / "pdc_assets.json").read_text()))
    vocabulary = pd.read_csv(registry / "bulkformer_genes.csv", dtype=str)
    genes = vocabulary.ensembl_gene.to_numpy(str)
    if len(genes) != 19_973 or len(set(genes)) != len(genes):
        raise ValueError("Expected the frozen BulkFormer Latest vocabulary")
    ensembl = {gene: i for i, gene in enumerate(json.loads(bulk_axis.read_text())["bulk_axis"])}
    unique_symbols = vocabulary.loc[vocabulary.symbol.notna() & ~vocabulary.symbol.duplicated(keep=False)]
    axis = {row.symbol: ensembl[row.ensembl_gene] for row in unique_symbols.itertuples()
            if row.ensembl_gene in ensembl}
    lookup = expression(gdc_assets, genes)
    receipts = {"AML": aml_audit(cptac)}
    for accession, partners in STUDIES.items():
        rows = matched[matched.pdc_study_id.eq(accession)]
        if accession == "PDC000621":
            rows = gastric_qc(cptac, rows, rna)
        verified = rows[rows.gdc_rna_file_ids.isin(lookup)].copy()
        unique = verified.drop_duplicates("gdc_rna_file_ids")
        stats = receipts[accession] = {
            "source_columns": len(rows), "unique_requested_rna": rows.gdc_rna_file_ids.nunique(),
            "unique_verified_rna": len(unique), "unique_donors": unique.canonical_donor.nunique(),
            "legacy_overlap_donors": unique.loc[unique.legacy_donor, "canonical_donor"].nunique(),
            "legacy_evaluation_donors": unique.loc[unique.legacy_evaluation, "canonical_donor"].nunique(),
            "protected_donors": unique.loc[unique.protected, "canonical_donor"].nunique(),
        }
        if accession == "PDC000621":
            feats, y = source_author_values(cptac, accession, unique)
            stats["metabolite_review_packet"] = emit_panel(
                out, f"{accession}_metabolite", unique, feats.source_feature.to_numpy(str), genes, y, lookup,
                accession=accession, task="abundance", endpoint="metabolite_abundance",
                units="author tissue weight normalized log2 peak area", source=LINKED, role="license_review",
            )
            stats["metabolite_license"] = {
                "matrix": LINKED, "paper": GASTRIC_PAPER, "paper_license": "CC-BY-NC-ND-4.0",
                "matrix_terms": "No matrix-specific reuse licence identified on the LinkedOmics deposit.",
                "decision": "Quarantine labels pending clarified terms on LinkedOmics matrix; GDC profiles verified.",
            }
        else:
            stats["metabolite_packets"] = renal_signal_packet(cptac, accession, verified, out, genes, lookup)
        train = unique.loc[~unique.protected & ~unique.legacy_evaluation]
        for partner in partners:
            source = pdc_assets[partner]
            selected = train
            if partner == "PDC000464":
                # The legacy panel already contains this PDC study's tumor protein for these donors.
                selected = selected.loc[~selected.legacy_donor | selected.gdc_rna_file_ids.isin(
                    rna.index[rna.gdc_tissue_type.eq("Normal")])]
            aligned, features, symbols, values, phospho = source_matrices(cptac, partner, source, selected)
            endpoint = "phosphosite_abundance" if phospho else "protein_abundance"
            units = "PDC CDAP site log2 ratio to pooled TMT reference" if phospho else (
                "PDC CDAP protein log2 ratio from unshared peptides to pooled TMT reference")
            stats[partner] = emit_panel(
                out, f"{partner}_CDAP", aligned, features, genes, values, lookup,
                accession=partner, task="protein", endpoint=endpoint, units=units,
                source={**source, "methods": CDAP}, role="fit", symbols=symbols, axis=axis,
            )
    json_write(out / "clinical_receipt.json", receipts)
    print(json.dumps(receipts, indent=2))
    return receipts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cptac", "registry", "out", "bulk-axis"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--jobs", default=10, type=int)
    parser.add_argument("--download", choices=("gdc", "pdc"))
    prepare(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
