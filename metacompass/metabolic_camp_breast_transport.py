"""Fit on CAMP BRCA1 tumors and lock RNA-only forecasts for GSE173991."""

import argparse
from collections import Counter
import csv
import gzip
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from data_pipeline.download import file_digest
from metacompass.metabolic_camp_kernel_pilot import annotated_inputs
from metacompass.metabolic_kernel_complementarity import SEED, fit_outer


TUMOR_SOURCES = {"ER Tumor": 9, "Triple negative breast cancer": 15}
MINIMUM_DONORS = 8
RNA_SHA256 = "15fc66b493eaaa1da74b2f65ddb13b67cf77a76796054358eaccaad2aa27a228"


def one_field(lines, prefix):
    value, = [line.removeprefix(prefix) for line in lines if line.startswith(prefix)]
    return value


def query_rna(matrix, metadata):
    if file_digest(matrix) != RNA_SHA256:
        raise ValueError("The GSE173991 RNA file differs from the verified complete release")
    samples = {}
    for block in metadata.read_text().split("^SAMPLE = ")[1:]:
        accession, *lines = block.splitlines()
        title = one_field(lines, "!Sample_title = ")
        kind = one_field(lines, "!Sample_source_name_ch1 = ")
        biosample = one_field(lines, "!Sample_relation = BioSample: ").rsplit("/", 1)[-1]
        if (title in samples or not re.fullmatch(r"GSM\d+", accession)
                or not re.fullmatch(r"SAMN\d+", biosample)
                or one_field(lines, "!Sample_geo_accession = ") != accession
                or "!Sample_series_id = GSE173991" not in lines):
            raise ValueError("Invalid or repeated GSE173991 sample metadata")
        samples[title] = (accession, biosample, kind)
    for index in (0, 1):
        if len({values[index] for values in samples.values()}) != len(samples):
            raise ValueError("Repeated GEO or BioSample identifier")
    tumors = sorted(title for title, values in samples.items() if values[2] in TUMOR_SOURCES)
    if len(samples) != 40 or Counter(samples[title][2] for title in tumors) != TUMOR_SOURCES:
        raise ValueError("GEO metadata do not identify the expected human tumor specimens")
    with gzip.open(matrix, "rt", newline="") as stream:
        reader = csv.reader(stream, delimiter="\t")
        key, *ordered = next(reader)
        group, *_ = next(reader)
    if key != "CLID" or group != "Group" or len(ordered) != len(samples) or set(ordered) != samples.keys():
        raise ValueError("GEO RNA headers differ from the sample records")
    frame = pd.read_csv(matrix, sep="\t", skiprows=[1], usecols=["CLID", *tumors], index_col="CLID")
    if (len(frame) != 17759 or not frame.index.is_unique or frame.index.hasnans
            or not np.isfinite(frame.to_numpy(dtype=np.float32)).all()):
        raise ValueError("Unexpected GSE173991 gene matrix")
    return frame.loc[:, tumors].T, {title: samples[title][0] for title in tumors}


def calibration(fit, query):
    """Match external RNA gene-wise moments to the fitting RMA reference."""
    mean = query.mean(0, dtype=np.float64)
    deviation = query.std(0, dtype=np.float64)
    centered = np.divide(query - mean, deviation, out=np.zeros_like(query, dtype=np.float64),
                         where=deviation > 1e-4)
    conditioned = centered.clip(-6, 6) * fit.std(0, dtype=np.float64) + fit.mean(0, dtype=np.float64)
    return conditioned.astype(np.float32)


def compound_id(value, prefix):
    if not isinstance(value, str):
        return None
    if prefix == "C" and re.fullmatch(r"C\d{5}", value):
        return value
    if prefix == "HMDB" and re.fullmatch(r"HMDB\d{5,7}", value):
        return f"HMDB{int(value[4:]):07d}"
    return None


def annotation_candidates(path, names, y_fit, source_hash):
    if file_digest(path) != source_hash:
        raise ValueError("CAMP annotation workbook differs from the assayed release member")
    table = pd.read_excel(path, sheet_name="metanno")
    table = table.drop_duplicates(subset=["name"], keep=False).set_index("name")
    records = []
    for index, name in enumerate(names):
        if name not in table.index or np.isfinite(y_fit[:, index]).sum() < MINIMUM_DONORS:
            continue
        row = table.loc[name]
        identifiers = (compound_id(row["H_KEGG"], "C"), compound_id(row["H_HMDB"], "HMDB"))
        records.append((index, name, identifiers))
    counts = Counter(identifier for _, _, ids in records for identifier in set(ids) if identifier)
    selected, targets = [], []
    for index, name, identifiers in records:
        kegg, hmdb = (value if counts[value] == 1 else None for value in identifiers)
        if kegg or hmdb:
            selected.append(index)
            targets.append({"camp_target": name, "kegg": kegg, "hmdb": hmdb})
    if not selected:
        raise ValueError("No uniquely annotated CAMP fitting outcomes")
    return selected, targets


def forecast(archive, camp_geo, camp_book, matrix, metadata, out):
    if out.exists():
        raise FileExistsError(out)
    (x, y, donors, tissue, fitting, hashes), (genes, names) = annotated_inputs(archive, camp_geo)
    query, specimen_accessions = query_rna(matrix, metadata)
    common = sorted(set(genes) & set(query.columns))
    if not common:
        raise ValueError("CAMP and GSE173991 lack common gene symbols")
    train = fitting & (tissue == "Tumor")
    train_donors = donors[train]
    if len(set(train_donors)) != len(train_donors) or len(train_donors) < 12:
        raise ValueError("Expected one historical fitting tumor per CAMP donor")
    selected, targets = annotation_candidates(camp_book, names, y[train], hashes["metabolites"])
    fit = pd.DataFrame(x[train], columns=genes).loc[:, common].to_numpy(dtype=np.float32)
    external = query.loc[:, common].to_numpy(dtype=np.float32)
    projection = np.random.default_rng(SEED).normal(size=(len(common), min(len(common), 768))).astype(np.float32)
    with threadpool_limits(4):
        forecasts, settings = fit_outer(fit, calibration(fit, external), None, None, projection,
                                       y[np.ix_(train, selected)], train_donors, False)
    shape = (len(external), len(selected))
    if any(arr.shape != shape or not np.isfinite(arr).all() for arr in forecasts.values()):
        raise ValueError("External prediction support differs across the locked models")
    receipt = {
        "scope": "CAMP BRCA1 fitting tumors to Liao GSE173991 patient tumors, RNA-only kernels",
        "fit_tumor_donors": len(train_donors),
        "fit_study": "GSE37751",
        "query_patient_tumor_specimens": len(external),
        "query_donor_grouping_verified": False,
        "query_series": "GSE173991",
        "query_title_to_geo_accession": specimen_accessions,
        "fit_expression_unit": "RMA",
        "query_expression_source": "author-filtered log-normalized, median-centered and standardized RNA",
        "query_calibration": "gene-wise location and scale from the unlabeled query cohort, mapped to fitting RMA moments",
        "common_gene_symbols": len(common),
        "group_row_removed": True,
        "target_annotation_policy": "unique exact KEGG or HMDB accession among selected CAMP targets; assay match pending",
        "fit_targets": targets,
        "selection": settings,
        "minimum_observed_donors_per_target_for_scoring": MINIMUM_DONORS,
        "external_assay_target_mapping_verified": False,
        "external_metabolite_values_accessed": False,
        "prediction_shape_by_method": {name: list(arr.shape) for name, arr in forecasts.items()},
        "max_abs_difference_vs_ridge": {name: float(np.max(np.abs(arr - forecasts["raw"])))
                                       for name, arr in forecasts.items() if name != "raw"},
        "analysis_source_sha256": file_digest(Path(__file__)),
        "kernel_source_sha256": file_digest(Path(__file__).with_name("metabolic_kernel_complementarity.py")),
        "camp_loader_sha256": file_digest(Path(__file__).with_name("metabolic_camp_kernel_pilot.py")),
        "source_sha256": {**hashes, "geo_external_metadata": file_digest(metadata), "geo_external_rna": RNA_SHA256},
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temporary:
        stage = Path(temporary) / "lock"
        stage.mkdir(mode=0o700)
        values = stage / "predictions.npz"
        np.savez_compressed(values, sample=np.asarray(list(specimen_accessions.values())),
                            target=np.asarray([row["camp_target"] for row in targets]), **forecasts)
        receipt["predictions_sha256"] = file_digest(values)
        (stage / "receipt.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
        stage.rename(out)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("archive", "camp-geo", "camp-book", "matrix", "metadata", "out"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    forecast(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
