"""Encode GSE334029 RNA and replay the registered ST005210 donor comparison."""

import argparse
from collections import Counter, defaultdict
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
from metacompass.metabolic_formal_residual import MIN_FIT, grouped_splits
from metacompass.metabolic_kernel_complementarity import CONTRASTS, MINIMUM, common_predictions, fitting_oof, summarize
from scripts.metabolic_external_cohort_audit import heart_assay, heart_rna


COUNT_FILE = "GSE334029-counts.csv.gz"
GTF_FILE = "Ensembl104.gtf.gz"
RNA_META = "GSE334029-family-meta.txt"
ASSAY_META = "ST005210-factors.json"
ANNOTATION = "ST005210-target-annotations.json"


def read_json(path):
    return json.loads(path.read_text())


def protocol(path, metadata):
    spec = read_json(path)
    if spec["study"] != "ST005210" or spec["rna_series"] != "GSE334029":
        raise ValueError("Unexpected registered cohort")
    for name, expected in spec["metadata_sha256"].items():
        if file_digest(metadata / name) != expected:
            raise ValueError(f"Official metadata differs from the registered file: {name}")
    return spec


def registered_sensitivity(path, main):
    if path is None:
        return None
    record = read_json(path)
    if (record["primary_protocol_sha256"] != file_digest(main)
            or record["gene_length_matching"] != "unique_stable_id_fallback"):
        raise ValueError("Invalid registered gene matching sensitivity")
    return file_digest(path)


def roster(metadata):
    rna = heart_rna(metadata / RNA_META, 80)
    assay = heart_assay(metadata / ASSAY_META, 94)
    matched = sorted(key for key in rna.keys() & assay.keys() if assay[key]["Targeted_metabolomics_QC"] == "pass")
    return rna, assay, matched


def exon_union(intervals):
    length, end = 0, 0
    for left, right in sorted(intervals):
        length += max(0, right - max(left - 1, end))
        end = max(end, right)
    return length


def stable_gene(name):
    return re.sub(r"\.\d+(?=(?:_PAR_Y)?$)", "", name)


def gene_lengths(path, requested, stable_fallback=False):
    gene_id = re.compile(r'\bgene_id "([^"]+)"')
    version = re.compile(r'\bgene_version "(\d+)"')
    exons = defaultdict(lambda: defaultdict(list))
    requested_stable = {stable_gene(name) for name in requested} if stable_fallback else set()
    with gzip.open(path, "rt") as stream:
        for line in stream:
            if line.startswith("#"):
                continue
            contig, _, feature, left, right, _, strand, _, attributes = line.rstrip("\n").split("\t")
            if feature != "exon":
                continue
            gene = gene_id.search(attributes)[1]
            suffix = "_PAR_Y" if gene.endswith("_PAR_Y") else ""
            exact = f'{gene.removesuffix("_PAR_Y")}.{version.search(attributes)[1]}{suffix}'
            if exact in requested or gene in requested_stable:
                exons[exact][(contig, strand)].append((int(left), int(right)))
    exact_lengths = {gene: sum(exon_union(intervals) for intervals in contigs.values()) for gene, contigs in exons.items()}
    if not stable_fallback:
        return exact_lengths
    versions = defaultdict(list)
    for name, length in exact_lengths.items():
        versions[stable_gene(name)].append(length)
    result = {name: exact_lengths[name] for name in requested if name in exact_lengths}
    for name in requested - result.keys():
        lengths = versions[stable_gene(name)]
        if len(lengths) == 1:
            result[name] = lengths[0]
    return result


def expression(counts, annotation, weight_dir, rna, matched, stable_fallback=False):
    with gzip.open(counts, "rt", newline="") as handle:
        gene, *header = next(csv.reader(handle))
    if gene != "ensembl_gene_id" or len(header) != len(rna) or set(header) != {a + b for a, b in rna}:
        raise ValueError("GEO count headers do not reproduce the public donor and tissue roster")
    columns = [a + b for a, b in matched]
    table = pd.read_csv(counts, usecols=[gene, *columns], dtype={name: np.int64 for name in columns}, index_col=gene)
    if (len(table) != 60668 or not table.index.is_unique
            or not table.index.str.fullmatch(r"ENSG\d+\.\d+(?:_PAR_Y)?").all()):
        raise ValueError("Invalid versioned Ensembl count axis")
    numbers = table[columns].to_numpy()
    if (numbers < 0).any() or (numbers.sum(0) == 0).any():
        raise ValueError("GEO counts must be nonnegative with positive library totals")
    lengths = gene_lengths(annotation, set(table.index), stable_fallback)
    measured = table.index.intersection(lengths)
    length = np.array([lengths[name] for name in measured])
    if not len(length) or (length <= 0).any():
        raise ValueError("Invalid Ensembl exon lengths")
    counts_with_length = table.loc[measured, columns].to_numpy()
    rates = counts_with_length / length[:, None]
    tpm = 1e6 * rates / rates.sum(0)
    names = measured.map(stable_gene)
    if not names.is_unique:
        raise ValueError("Version stripping made the RNA gene axis ambiguous")
    model_axis = pd.read_csv(weight_dir / "gene_vocab.csv").ensembl_gene
    usable = model_axis[model_axis.isin(names)].to_numpy(dtype=str)
    if not len(usable) or len(usable) != len(set(usable)):
        raise ValueError("Invalid shared Raw and BulkFormer gene axis")
    rows = pd.Index(names).get_indexer(usable)
    retained = counts_with_length.sum(0) / numbers.sum(0)
    return np.log2(1 + tpm[rows].T).astype(np.float32), usable, {
        "source_genes": len(table),
        "genes_with_ensembl104_length": len(measured),
        "gene_length_matching": "unique_stable_id_fallback" if stable_fallback else "exact_version",
        "shared_model_genes": len(usable),
        "count_fraction_with_gene_length_range": [float(retained.min()), float(retained.max())],
    }


def write_receipt(directory, record):
    (directory / "completed.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


def encode(study, metadata, weights, spec_path, out, device, sensitivity_spec=None):
    import torch
    from metacompass.metabolic_bulkformer_cache import pooled_features

    if out.exists():
        raise FileExistsError(out)
    spec = protocol(spec_path, metadata)
    sensitivity_hash = registered_sensitivity(sensitivity_spec, spec_path)
    rna, _, matched = roster(metadata)
    x, genes, axis = expression(study / COUNT_FILE, study / GTF_FILE, weights, rna, matched, sensitivity_hash is not None)
    torch.set_num_threads(6)
    h, encoder = pooled_features(x, genes, weights, device, 1)
    if encoder["weight_sha256"] != spec["weight_sha256"] or encoder["upstream"]["checkpoint"] != spec["checkpoint"]:
        raise ValueError("Unexpected frozen checkpoint")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as folder:
        stage = Path(folder) / "encoded"
        stage.mkdir(mode=0o700)
        product = stage / "rna.npz"
        np.savez_compressed(product, raw=x, frozen=h, gene=genes, sample=np.array([a + b for a, b in matched]),
                            donor=np.array([a for a, _ in matched]), tissue=np.array([b for _, b in matched]))
        write_receipt(stage, {"protocol_sha256": file_digest(spec_path), "encoded_rna_sha256": file_digest(product),
                              "sensitivity_protocol_sha256": sensitivity_hash,
                              "counts_sha256": file_digest(study / COUNT_FILE), "gtf_sha256": file_digest(study / GTF_FILE),
                              "metadata_sha256": spec["metadata_sha256"], "rna_axis": axis,
                              "samples_by_tissue": dict(Counter(b for _, b in matched)), "encoder": encoder,
                              "assay_values_accessed": False})
        stage.rename(out)


def deposited_outcomes(path, study, analysis, unit, aliquots, features):
    lines = path.read_text().splitlines()
    if (not lines or not lines[0].startswith("#METABOLOMICS WORKBENCH ")
            or f"STUDY_ID:{study}" not in lines[0].split()
            or f"ANALYSIS_ID:{analysis}" not in lines[0].split()
            or not lines[-2:] or "#END" not in lines[-2:]):
        raise ValueError(f"Incomplete or unexpected Workbench deposit for {analysis}")
    start, end = (lines.index(f"MS_METABOLITE_DATA_{tag}") for tag in ("START", "END"))
    units, = [line.split("\t", 1)[-1] for line in lines[:start] if line.startswith("MS_METABOLITE_DATA:UNITS\t")]
    negative_deposit_units_verified = (
        analysis == "AN008899"
        and unit == "Peak area ratio to class internal standard, scaled to pooled QC mean = 1"
        and units == "Peak area ratio to internal standard, scaled to pooled QC mean = 1"
        and any(line.startswith("MS:MS_COMMENTS") and "internal standard (4-nitrobenzoic acid)" in line
                for line in lines[:start])
        and any(line.startswith("MS:MS_COMMENTS") and "pooled-QC mean = 1" in line for line in lines[:start])
    )
    if units != unit and not negative_deposit_units_verified:
        raise ValueError(f"Workbench units differ from the registered assay for {analysis}")
    header, factors = (line.split("\t") for line in lines[start + 1 : start + 3])
    label, *samples = header
    if (label != "Samples" or factors[0] != "Factors" or len(factors) != len(header)
            or len(samples) != len(set(samples)) or set(samples) != aliquots):
        raise ValueError(f"Workbench outcomes do not reproduce the targeted assay QC roster for {analysis}")
    rows = [line.split("\t") for line in lines[start + 3 : end]]
    if any(len(row) != len(header) or not row[0] for row in rows) or {row[0] for row in rows} != features:
        raise ValueError(f"Workbook feature IDs do not reproduce the official assay annotation for {analysis}")
    names = Counter(row[0] for row in rows)
    named_rows = [row for row in rows if names[row[0]] == 1]
    missing = {"", "na", "nan", "n/a", "null", "nd", "not detected"}
    values = np.array([[np.nan if text.strip().lower() in missing else float(text)
                        for text in row[1:]] for row in named_rows], dtype=np.float64).T
    if np.isinf(values).any() or (values[np.isfinite(values)] < 0).any():
        raise ValueError(f"Nonfinite or negative relative peak ratios in {analysis}")
    return pd.DataFrame(values, index=samples, columns=[row[0] for row in named_rows]), {
        "sha256": file_digest(path), "samples_in_table": len(samples), "rows_in_table": len(rows),
        "uniquely_named_features": len(named_rows), "unit": units, "registry_unit": unit,
        "registry_and_deposit_differ_in_internal_standard_description": negative_deposit_units_verified,
    }


def load_encoded(encoded, spec_path, spec, matched, sensitivity_hash):
    data_file = encoded / "rna.npz"
    receipt = read_json(encoded / "completed.json")
    if (receipt["encoded_rna_sha256"] != file_digest(data_file)
            or receipt["protocol_sha256"] != file_digest(spec_path)
            or receipt.get("sensitivity_protocol_sha256") != sensitivity_hash
            or receipt["encoder"]["weight_sha256"] != spec["weight_sha256"]
            or receipt["assay_values_accessed"]):
        raise ValueError("RNA encoding differs from the verified outcome-blind receipt")
    with np.load(data_file, allow_pickle=False) as source:
        x, h, genes, samples, donor, tissue = (source[key] for key in ("raw", "frozen", "gene", "sample", "donor", "tissue"))
    if (samples.tolist() != [a + b for a, b in matched] or list(zip(donor, tissue, strict=True)) != matched
            or len(genes) != len(set(genes)) or x.shape != (len(matched), len(genes))
            or h.shape != (len(matched), 768) or not np.isfinite(x).all() or not np.isfinite(h).all()):
        raise ValueError("RNA packet does not match the registered specimen and model axes")
    return x, h, samples, donor, tissue, receipt


def score_panel(name, x, h, y, donor, folds, draws):
    predictions, fold_choices = fitting_oof(x, h, y, donor, folds)
    support = common_predictions(y, donor, predictions)
    return predictions, {
        "donors": len(set(donor)), "deposited_numeric_cells": int(np.isfinite(y).sum()),
        "scored_targets_on_common_support": int(support["raw"].supported.sum()),
        "folds": fold_choices,
        "score": summarize({name: support}, {name: "ST005210"}, {name: "abundance"}, {}, draws),
    }


def primary_thresholds(primary, spec):
    results = primary["score"]["paired_contrasts"]
    report = {}
    for contrast in spec["primary_contrasts"]:
        panel, = results[contrast]["panels"].values()
        interval = panel.get("ci95")
        report[contrast] = {
            "meaningful_gain_demonstrated": bool(interval and interval[0] > spec["meaningful_gain"]),
            "precision_met": bool(interval and (interval[1] - interval[0]) / 2 <= spec["maximum_ci_half_width"]),
        }
    return report


def replay(study, metadata, encoded, spec_path, out, sensitivity_spec=None):
    if out.exists():
        raise FileExistsError(out)
    spec = protocol(spec_path, metadata)
    sensitivity_hash = registered_sensitivity(sensitivity_spec, spec_path)
    if (spec["minimum_fitting_and_scoring_donors"] != MINIMUM or MINIMUM != MIN_FIT
            or spec["outer_folds"] != 3 or set(spec["primary_contrasts"]) - CONTRASTS.keys()):
        raise ValueError("The registered design differs from the nested comparison code")
    _, assays, matched = roster(metadata)
    x, h, samples, donor, tissue, encoder = load_encoded(encoded, spec_path, spec, matched, sensitivity_hash)
    folds = np.stack([held for _, held in grouped_splits(donor, spec["outer_group_label"], spec["outer_folds"])]).argmax(0)
    all_qc = {a + b for (a, b), row in assays.items() if row["Targeted_metabolomics_QC"] == "pass"}
    annotations = list(read_json(metadata / ANNOTATION).values())
    primary = (spec["primary_analysis"], spec["primary_tissue"])
    panels = [primary, *(tuple(pair) for pair in spec["secondary_analyses"])]
    assays_by_id, inputs = {}, {}
    for analysis, unit in spec["assay_unit_by_analysis"].items():
        path = study / f"{analysis}.mwtab.txt"
        if not path.is_file() and analysis != primary[0]:
            continue
        targets = {row["metabolite_name"] for row in annotations if row["analysis_id"] == analysis}
        assays_by_id[analysis], inputs[analysis] = deposited_outcomes(path, spec["study"], analysis, unit, all_qc, targets)
    scored, unavailable = {}, []
    out.parent.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(4), TemporaryDirectory(dir=out.parent) as folder:
        stage = Path(folder) / "replay"
        stage.mkdir(mode=0o700)
        for analysis, kind in panels:
            name = f"{analysis}_{kind}"
            if analysis not in assays_by_id:
                unavailable.append(name)
                continue
            keep = tissue == kind
            assay = assays_by_id[analysis]
            y = np.log2(1 + assay.loc[samples[keep]].to_numpy()).astype(np.float32)
            forecast, report = score_panel(name, x[keep], h[keep], y, donor[keep], folds[keep], spec["bootstrap_donor_draws"])
            package = stage / f"{name}.npz"
            np.savez_compressed(package, **forecast, truth=y, donor=donor[keep], sample=samples[keep], fold=folds[keep],
                                target=assay.columns.to_numpy(dtype=str))
            scored[name] = {**report, "predictions_and_observations_sha256": file_digest(package)}
        primary_id = "_".join(primary)
        receipt = {
            "scope": "ST005210 measured within-cohort donor CV conditional on the frozen BulkFormer checkpoint",
            "protocol_sha256": file_digest(spec_path), "source_sha256": file_digest(Path(__file__)),
            "sensitivity_protocol_sha256": sensitivity_hash,
            "encoded_rna": encoder, "outcome_inputs": inputs,
            "panels": scored, "unavailable_secondary_panels": unavailable,
            "primary_panel": primary_id, "primary_thresholds": primary_thresholds(scored[primary_id], spec),
            "checkpoint_training_membership_verified": False,
            "original_v12_replay_performed": False,
        }
        write_receipt(stage, receipt)
        stage.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    inputs = sub.add_parser("encode")
    for name in ("study", "metadata", "weights", "spec-path", "out"):
        inputs.add_argument(f"--{name}", type=Path, required=True)
    inputs.add_argument("--device", choices=("cpu", "mps"), default="mps")
    evaluate = sub.add_parser("replay")
    for name in ("study", "metadata", "encoded", "spec-path", "out"):
        evaluate.add_argument(f"--{name}", type=Path, required=True)
    for command in (inputs, evaluate):
        command.add_argument("--sensitivity-spec", type=Path)
    args = vars(parser.parse_args())
    action = encode if args.pop("mode") == "encode" else replay
    action(**args)


if __name__ == "__main__":
    main()
