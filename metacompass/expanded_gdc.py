"""Fetch and stage exact open GDC RNA joins for audited PDC author matrices."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import re
import subprocess

import numpy as np
import pandas as pd

from data_pipeline.download import file_digest
from metacompass.expanded_registry import key
from metacompass.v71_data import json_write


def md5(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "md5").hexdigest()


def fetch(row, destination):
    if not re.fullmatch(r"[0-9a-f-]{36}", row.gdc_file_id):
        raise ValueError("Unrecognized GDC file ID")
    file = destination / f"{row.gdc_file_id}.tsv"
    url = f"https://api.gdc.cancer.gov/data/{row.gdc_file_id}"
    if row.gdc_rna_url != url or int(row.file_size) > 16 * 1024 * 1024:
        raise ValueError("Out-of-contract GDC object")
    if file.exists() and file.stat().st_size == int(row.file_size) and md5(file) == row.md5sum:
        return file
    temporary = file.with_suffix(".curl-partial")
    try:
        subprocess.run(["curl", "--silent", "--show-error", "--fail", "--location",
                        "--max-time", "42", "--retry", "1", "--max-filesize", row.file_size,
                        "--output", str(temporary), url], check=True, capture_output=True, timeout=100)
        if temporary.stat().st_size != int(row.file_size) or md5(temporary) != row.md5sum:
            raise ValueError(f"Source integrity mismatch for {row.gdc_file_id}")
        temporary.replace(file)
        return file
    finally:
        temporary.unlink(missing_ok=True)


def prepare(cptac, registry, out, ids, workers, admit_skcm=False):
    os.umask(0o077)
    out.mkdir(parents=True, exist_ok=True)
    downloads = cptac / "downloads" / "gdc"
    out_excluded = out / "validation"
    out_excluded.mkdir(exist_ok=True)
    packets = out / "packets"
    if admit_skcm:
        if not set(ids) <= {"PDC000739", "PDC000740", "PDC000741"}:
            raise ValueError("The melanoma author provenance review applies only to the SKCM metabolome/lipidome")
        packets.mkdir(exist_ok=True)
    panels = pd.read_csv(cptac / "author_matrix_specimens.tsv", sep="\t", dtype=str).fillna("")
    rna = pd.read_csv(cptac / "gdc_rna_files.tsv", sep="\t", dtype=str).set_index("gdc_file_id", drop=False)
    protected = set(pd.read_csv(registry / "protected_donors.csv").donor_sha256)
    genes = pd.read_csv(registry / "bulkformer_genes.csv").ensembl_gene.to_numpy(dtype=str)
    selected = panels[panels.pdc_study_id.isin(ids) & panels.gdc_rna_file_ids.isin(rna.index)
                      & panels.source_excluded.eq("False") & panels.historical_holdout.eq("")
                      & panels.finite_values.ne("0")].copy()
    if selected.empty:
        raise ValueError("No sample-resolved GDC joins for selected panels")
    file_ids = sorted(set(selected.gdc_rna_file_ids))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {ident: pool.submit(fetch, rna.loc[ident], downloads) for ident in file_ids}
        errors = {}
        paths = {}
        for ident, future in futures.items():
            try:
                paths[ident] = future.result()
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                errors[ident] = str(exc)
    lookup = {}
    for ident, file in paths.items():
        frame = pd.read_csv(file, skiprows=1, sep="\t", usecols=["gene_id", "tpm_unstranded"])
        frame["gene_id"] = frame.gene_id.str.replace(r"\.\d+(?=_|$)", "", regex=True)
        frame = frame.loc[frame.gene_id.isin(genes)].set_index("gene_id")
        if not frame.index.is_unique:
            raise ValueError("Duplicate normalized Ensembl IDs in the exact GDC asset")
        lookup[ident] = frame.tpm_unstranded.reindex(genes).to_numpy(np.float32)
    receipt = {}
    author_release = cptac / "downloads" / "PDC000739" / "archive_members"
    qc_reports = {}
    if admit_skcm:
        for report in ("mela_metabs_orig_data_report.zip", "mela_lipids_orig_data_report.html", "README.docx"):
            files = list(author_release.rglob(report))
            if len(files) != 1:
                raise ValueError(f"Missing unique audited author QA documentation: {report}")
            qc_reports[report] = file_digest(files[0])
    for name, group in selected.groupby("panel"):
        folder = cptac / "panels" / name
        features = pd.read_csv(folder / "features.tsv", sep="\t").target_id.to_numpy(dtype=str)
        mapping = pd.read_csv(folder / "samples.tsv", sep="\t", dtype=str)
        with np.load(folder / "values.npz", allow_pickle=False) as file:
            values = file["abundance"]
        order = pd.Index(mapping.source_column)
        if not order.is_unique:
            raise ValueError(f"{name}: repeated source sample column")
        rows = group.loc[group.gdc_rna_file_ids.isin(lookup)].copy()
        rows = rows.loc[~rows.gdc_rna_file_ids.duplicated(keep=False)]
        if rows.empty:
            continue
        cases = np.array([f"tumor/{v}" for v in rows.case_submitter_id])
        rows = rows.loc[[key(v) not in protected for v in cases]]
        if rows.empty:
            continue
        cases = np.array([f"tumor/{v}" for v in rows.case_submitter_id])
        y = values[order.get_indexer(rows.source_column)]
        x = np.stack([lookup[v] for v in rows.gdc_rna_file_ids])
        profile = np.array([f"GDC:{ident}" for ident in rows.gdc_rna_file_ids])
        path = (packets if admit_skcm else out_excluded) / f"{name}.npz"
        np.savez_compressed(path, profiles=profile, donors=cases, features=features, targets=y, rna=x, genes=genes,
                            label_mask=np.isfinite(y), rna_mask=np.isfinite(x))
        if admit_skcm:
            pdc_id = rows.pdc_study_id.iloc[0]
            annotation = folder / "features.tsv"
            json_write(path.with_suffix(".json"), {
                "stage": "A5", "tier": "A", "role": "fit", "task": "abundance", "measured": True,
                "imputation": "none", "rna_unit": "TPM",
                "assay_unit": "pre-run-order-correction log2 intensity; distinct assay polarity and chromatography",
                "endpoint": rows.task.iloc[0], "accession": pdc_id,
                "identity_evidence": "Published PDC author column/aliquot, unique biobank sample, unique GDC RNA file. "
                                     "No shared frozen holdout case keys; canonical donor split groups by case.",
                "license_evidence": {"study": f"https://pdc.cancer.gov/pdc/study/{pdc_id}",
                                     "pdc": "https://pdc.cancer.gov/pdc-docs/usage",
                                     "gdc": "https://gdc.cancer.gov/about-gdc/gdc-policies"},
                "assay_provenance": {"paper": "https://doi.org/10.1158/2159-8290.CD-26-0302",
                                     "source_QA_sha256": qc_reports,
                                     "source_values_sha256": file_digest(folder / "values.npz"),
                                     "source_feature_annotation_sha256": file_digest(annotation),
                                     "missing_policy": "Only finite author baseline signals; keep all explicit source NAs. "
                                                       "Author QA describes feature filtering and observed duplicate peaks, "
                                                       "with run-order-corrected workbook separately released."},
                "packet_sha256": file_digest(path)})
        receipt[name] = {"paired_profiles": len(rows), "donors": len(set(cases)),
                         "labels": int(np.isfinite(y).sum()), "rna_genes": len(genes),
                         "rna_min_observed": int(np.isfinite(x).sum(axis=1).min()),
                         "sha256": file_digest(path), "endpoint": rows.task.iloc[0],
                         "rna_unit": "TPM", "role": "A5_fit" if admit_skcm else "validation_quarantine"}
    output = {"n_requested": len(file_ids), "n_verified": len(lookup), "errors": errors,
              "panels": receipt,
              "assets": {ident: {"url": rna.at[ident, "gdc_rna_url"], "expected_md5": rna.at[ident, "md5sum"],
                                  "bytes": p.stat().st_size, "sha256": file_digest(p)}
                         for ident, p in paths.items()}}
    json_write(out / "gdc_verified_joins.json", output)
    print({k: output[k] for k in ("n_requested", "n_verified", "panels")})



def join_skcm_proteomics(cptac, gdc, proteomics, prepared):
    """Join measured baseline proteomics to the same audited melanoma sample identity."""
    import json
    from metacompass.expanded_cptac import biological

    names = {
        "PDC000742_DIA_protein": ("PDC000742", "prot-v1-DIA_HGNC_log2_diann-output.gg_matrix_unique_gene_name.csv",
                                  "Index", "DIA log2 protein signal", "protein_abundance"),
        "PDC000733_TMT_phosphosite": ("PDC000733", "phospho-v1-TMT_HGNC_ratio_single-site_MD_unique_gene_name.csv",
                                     "Unique_index", "TMT site ratio", "phosphosite_abundance"),
    }
    source = json.loads((proteomics / "selected_source_assets.json").read_text())
    gdc_meta = pd.read_csv(cptac / "gdc_rna_files.tsv", sep="\t", dtype=str).set_index("gdc_file_id")
    axis = {g: i for i, g in enumerate(json.loads(prepared.read_text())["bulk_axis"])}
    packet_folder = gdc / "packets"
    with np.load(packet_folder / "PDC000739_RP_Negative.npz", allow_pickle=False) as conn:
        rna = {k: conn[k] for k in ("profiles", "donors", "rna", "genes")}
    context = gdc_meta.loc[[x.removeprefix("GDC:") for x in rna["profiles"]]].copy()
    context["i"] = np.arange(len(context))
    result = {}
    for panel, (accession, filename, axis_column, unit, endpoint) in names.items():
        evidence = json.loads((cptac / "api" / f"{accession}.json").read_text())
        members = pd.DataFrame([row for row in evidence["biospecimenPerStudy"] if biological(row)])
        uniquely_mapped = members[["case_submitter_id", "sample_submitter_id"]].drop_duplicates()
        uniquely_mapped = uniquely_mapped.loc[~uniquely_mapped.case_submitter_id.duplicated(keep=False)]
        matches = context.merge(uniquely_mapped, on=["case_submitter_id", "sample_submitter_id"],
                                validate="one_to_one")
        path = proteomics / filename
        if file_digest(path) != source["assets"][filename]["sha256"]:
            raise ValueError(f"Changed source matrix: {filename}")
        headers = pd.read_csv(path, nrows=0).columns
        if not headers.is_unique:
            raise ValueError(f"Invalid protein source identifiers: {filename}")
        matches = matches.loc[matches.case_submitter_id.isin(headers)]
        samples = matches.case_submitter_id.to_list()
        if not samples:
            raise ValueError(f"No uniquely identified proteomics specimens: {accession}")
        data = pd.read_csv(path, usecols=[axis_column, *samples], dtype={axis_column: str})
        select = data[axis_column].notna() & ~data[axis_column].duplicated(keep=False)
        values = data.loc[select, samples].to_numpy(np.float32).T
        genes = data.loc[select, axis_column].to_numpy(dtype=str)
        if np.isinf(values).any():
            raise ValueError(f"Unexpected infinity: {accession}")
        feature = np.isfinite(values).any(0)
        valid = np.isfinite(values[:, feature]).any(1)
        pos = matches.i.to_numpy(np.int64)[valid]
        y, genes = values[valid][:, feature], genes[feature]
        output = packet_folder / f"{panel}.npz"
        np.savez_compressed(output, profiles=rna["profiles"][pos], donors=rna["donors"][pos],
                            rna=rna["rna"][pos], genes=rna["genes"], targets=y, features=genes,
                            gene_anchor=np.asarray([axis.get(g, -1) for g in genes], np.int64)[:, None])
        text = {
            "stage": "A5", "tier": "A", "role": "fit", "task": "protein",
            "endpoint": endpoint, "accession": accession, "measured": True, "imputation": "none",
            "assay_unit": unit, "rna_unit": "TPM",
            "identity_evidence": "Unique PDC case/sample relation across proteomics and metabolomics; "
                                 "same unique GDC specimen asset; compare modality masks independently.",
            "license_evidence": {"study": f"https://pdc.cancer.gov/pdc/study/{accession}",
                                 "pdc": "https://pdc.cancer.gov/pdc-docs/usage",
                                 "gdc": "https://gdc.cancer.gov/about-gdc/gdc-policies"},
            "source_asset": source["assets"][filename],
            "packet_sha256": file_digest(output), "paired_profiles": len(pos),
            "features": len(genes), "observed_labels": int(np.isfinite(y).sum())}
        json_write(output.with_suffix(".json"), text)
        result[panel] = text
    json_write(proteomics / "quantitative_join.json", result)
    print({k: (v["paired_profiles"], v["features"], v["observed_labels"]) for k, v in result.items()})

def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("cptac", "registry", "out"):
        p.add_argument(f"--{arg}", type=Path, required=True)
    p.add_argument("--ids", required=True, nargs="+")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--admit-skcm", action="store_true")
    prepare(**vars(p.parse_args()))


if __name__ == "__main__":
    main()
