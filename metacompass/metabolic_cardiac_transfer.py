"""Lock cardiac forecasts in Washington and score them on distinct Sydney donors."""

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
from metacompass.metabolic_heart_kernel import (
    COUNT_FILE, GTF_FILE, deposited_outcomes, gene_lengths, primary_thresholds, read_json, stable_gene, write_receipt,
)
from metacompass.metabolic_kernel_complementarity import (
    MINIMUM, SEED, common_predictions, fit_outer, summarize,
)


def verify(path, expected):
    if file_digest(path) != expected:
        raise ValueError(f"Source fingerprint differs for {path.name}")


def registered(path, query):
    spec = read_json(path)
    if "base_protocol_sha256" in spec:
        base = path.with_name("metabolic-cardiac-transfer.json")
        verify(base, spec["base_protocol_sha256"])
        spec = {**read_json(base), **spec}
    if ((spec["fit_study"], spec["fit_rna_series"], spec["query_study"], spec["query_rna_series"])
            != ("ST005210", "GSE334029", "ST003104", "GSE263566") or spec["minimum_observed_donors"] != MINIMUM):
        raise ValueError("Unexpected cardiac transfer design")
    for name, sha in spec["query_inputs_sha256"].items():
        verify(query / name, sha)
    return spec


def one(lines, prefix):
    value, = [line.removeprefix(prefix) for line in lines if line.startswith(prefix)]
    return value


def query_roster(query):
    assays = list(read_json(query / "ST003104-factors.json").values())
    factors = {r["local_sample_id"]: r for r in assays}
    if len(factors) != 25 or len(factors) != len(assays) or len({r["mb_sample_id"] for r in assays}) != len(assays):
        raise ValueError("Unexpected Sydney assay roster")
    samples = {}
    for block in (query / "GSE263566-samples.txt").read_text().split("^SAMPLE = ")[1:]:
        accession, *lines = block.splitlines()
        title = one(lines, "!Sample_title = ")
        tissue = one(lines, "!Sample_source_name_ch1 = ")
        bio = one(lines, "!Sample_relation = BioSample: ").rsplit("/", 1)[-1]
        if (title in samples or title not in factors or tissue != "Left ventricular myocardium"
                or not re.fullmatch(r"(old|young)_\d+", title)
                or not re.fullmatch(r"GSM\d+", accession) or not re.fullmatch(r"SAMN\d+", bio)
                or one(lines, "!Sample_geo_accession = ") != accession
                or "!Sample_series_id = GSE263566" not in lines
                or factors[title]["study_id"] != "ST003104"):
            raise ValueError("Sydney RNA and assay records fail an exact donor and tissue join")
        group = title.split("_", 1)[0]
        if f"Group:{group.title()}" not in factors[title]["factors"].split(" | "):
            raise ValueError("Sydney age group differs between official sample records")
        samples[title] = {"geo": accession, "biosample": bio, "age_group": group}
    if (Counter(r["age_group"] for r in samples.values()) != {"old": 8, "young": 8}
            or any(len({r[field] for r in samples.values()}) != len(samples) for field in ("geo", "biosample"))):
        raise ValueError("Sydney RNA does not contain the expected sixteen distinct donor records")
    return dict(sorted(samples.items())), factors


def normalized_name(value):
    return re.sub(r"[\s’'\-]+", "", value.casefold())


def unique_refmet(rows, analysis):
    source = [r for r in rows if r["analysis_id"] == analysis]
    counts = Counter(r["refmet_id"] for r in source)
    names = Counter(r["metabolite_name"] for r in source)
    return {r["refmet_id"]: r["metabolite_name"] for r in source if re.fullmatch(r"RM\d+", r["refmet_id"])
            and counts[r["refmet_id"]] == names[r["metabolite_name"]] == 1}


def eligible_targets(fit_meta, query_meta, fit_id, query_id, names, values):
    train, test = unique_refmet(fit_meta, fit_id), unique_refmet(query_meta, query_id)
    fitting = {name: i for i, name in enumerate(names)}
    selected, targets = [], []
    for ref in sorted(train.keys() & test.keys()):
        if normalized_name(train[ref]) != normalized_name(test[ref]) or train[ref] not in fitting:
            continue
        index = fitting[train[ref]]
        if np.isfinite(values[:, index]).sum() < MINIMUM:
            continue
        selected.append(index)
        targets.append({"refmet": ref, "fit_feature": train[ref], "query_feature": test[ref]})
    if not selected:
        raise ValueError(f"No confirmed target with fitting observations for {fit_id} and {query_id}")
    return np.asarray(selected), targets


def entrez_crossrefs(path, requested):
    matches = {}
    with gzip.open(path, "rt", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            entrez = row["GeneID"]
            if row["#tax_id"] != "9606" or entrez not in requested:
                continue
            ensembl = set(re.findall(r"(?:^|\|)Ensembl:(ENSG\d+)(?=\||$)", row["dbXrefs"]))
            if len(ensembl) == 1:
                matches[entrez] = ensembl.pop()
    duplicates = Counter(matches.values())
    return {entrez: ensembl for entrez, ensembl in matches.items() if duplicates[ensembl] == 1}


def nonnegative_integer_matrix(frame, columns):
    if len(frame.columns) != len(columns) or set(frame.columns) != set(columns) or not frame.index.is_unique:
        raise ValueError("Count metadata and matrix axes disagree")
    values = frame.loc[:, columns].to_numpy()
    if values.dtype.kind not in "iu" or (values < 0).any() or (values.sum(0) <= 0).any():
        raise ValueError("Expected nonnegative integer-like RNA counts and positive library totals")
    return values


def expression(fit_study, query, train_samples, query_samples, weights):
    fit_counts = pd.read_csv(fit_study / COUNT_FILE, usecols=["ensembl_gene_id", *train_samples], index_col=0)
    fit_counts.index = fit_counts.index.map(stable_gene)
    fit_total = nonnegative_integer_matrix(fit_counts, train_samples).sum(0)
    query_counts = pd.read_csv(query / "GSE263566-ageingRNAcounts.csv.gz", index_col=0)
    query_counts.index = query_counts.index.map(str)
    columns = [sample.replace("_", "") for sample in query_samples]
    query_total = nonnegative_integer_matrix(query_counts, columns).sum(0)
    translated = entrez_crossrefs(query / "Homo_sapiens.gene_info.gz", set(query_counts.index))
    query_counts = query_counts.loc[list(translated)].rename(index=translated)
    common = set(fit_counts.index) & set(query_counts.index)
    lengths = gene_lengths(fit_study / GTF_FILE, common, True)
    genes = sorted(lengths)
    vocabulary = pd.read_csv(weights / "gene_vocab.csv").ensembl_gene
    axis = vocabulary[vocabulary.isin(genes)].to_numpy(dtype=str)
    length = np.array([lengths[gene] for gene in genes])
    if not len(axis) or len(set(axis)) != len(axis) or (length <= 0).any():
        raise ValueError("Shared expression and model axis is invalid")
    selected = pd.Index(genes).get_indexer(axis)
    data, mass = [], {}
    for label, frame, samples, total in (("fit", fit_counts, train_samples, fit_total),
                                         ("query", query_counts, columns, query_total)):
        count = frame.loc[genes, samples].to_numpy()
        rates = count / length[:, None]
        tpm = 1e6 * rates / rates.sum(0)
        data.append(np.log2(1 + tpm[selected].T).astype(np.float32))
        retained = count.sum(0) / total
        mass[label] = [float(retained.min()), float(retained.max())]
    return (*data, axis), {"matched_entrez_genes": len(translated), "shared_gene_denominator": len(genes),
                          "shared_checkpoint_genes": len(axis), "input_read_count_mass_retained": mass}


def fit_packet(replay, receipt, analysis):
    key = f"{analysis}_M"
    packet = replay / f"{key}.npz"
    verify(packet, receipt["panels"][key]["predictions_and_observations_sha256"])
    with np.load(packet, allow_pickle=False) as source:
        samples, donor, names, truth = (source[k] for k in ("sample", "donor", "target", "truth"))
    if len(samples) != 28 or len(set(donor)) != 28 or len(set(samples)) != 28 or len(set(names)) != len(names):
        raise ValueError("Expected exactly one measured Washington LV specimen per fitting donor")
    return samples, donor, names, truth


def forecast(fit_study, fit_replay, fit_annotations, query, weights, spec_path, out, device, paper_release=None):
    import torch
    from metacompass.metabolic_bulkformer_cache import pooled_features

    if out.exists():
        raise FileExistsError(out)
    spec = registered(spec_path, query)
    if (paper_release is not None) != ("paper_release" in spec):
        raise ValueError("The registered paper checkpoint requires --paper-release")
    verify(fit_annotations, spec["fit_annotation_sha256"])
    verify(fit_replay / "completed.json", spec["fit_replay_sha256"])
    receipt = read_json(fit_replay / "completed.json")
    verify(fit_study / COUNT_FILE, receipt["encoded_rna"]["counts_sha256"])
    verify(fit_study / GTF_FILE, receipt["encoded_rna"]["gtf_sha256"])
    pairs = [spec["primary"], spec["secondary"]]
    source = {fit: fit_packet(fit_replay, receipt, fit) for fit, _ in pairs}
    samples, donors, _, _ = source[pairs[0][0]]
    if any(not np.array_equal(train[0], samples) or not np.array_equal(train[1], donors) for train in source.values()):
        raise ValueError("Fitting assay rosters differ")
    roster, _ = query_roster(query)
    age_axis = list(roster)
    fit_meta = list(read_json(fit_annotations).values())
    query_meta = list(read_json(query / "ST003104-metabolites.json").values())
    axis_spec = {fit: eligible_targets(fit_meta, query_meta, fit, test, source[fit][2], source[fit][3])
                 for fit, test in pairs}
    (x, q, genes), info = expression(fit_study, query, samples, age_axis, weights)
    torch.set_num_threads(6)
    profiles = np.concatenate((x, q))
    if paper_release is None:
        frozen, encoder = pooled_features(profiles, genes, weights, device, 1)
    else:
        from metacompass.metabolic_bulkformer_paper import features as paper_features

        frozen, encoder = paper_features(profiles, genes, paper_release, device, spec)
    if encoder["weight_sha256"] != spec["weight_sha256"] or encoder["upstream"]["checkpoint"] != spec["checkpoint"]:
        raise ValueError("Unexpected frozen checkpoint")
    h, hq = frozen[:len(x)], frozen[len(x):]
    projection = np.random.default_rng(SEED).normal(size=(len(genes), h.shape[1])).astype(np.float32)
    out.parent.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(4), TemporaryDirectory(dir=out.parent) as folder:
        stage = Path(folder) / "forecast"
        stage.mkdir(mode=0o700)
        reports = {}
        for fit, test in pairs:
            indices, targets = axis_spec[fit]
            values, settings = fit_outer(x, q, h, hq, projection, source[fit][3][:, indices], donors, False)
            if any(a.shape != (len(roster), len(targets)) or not np.isfinite(a).all() for a in values.values()):
                raise ValueError(f"Nonfinite or incomplete transfer predictions for {test}")
            path = stage / f"{test}.npz"
            np.savez_compressed(path, sample=np.asarray(age_axis), target=np.array([row["refmet"] for row in targets]),
                                **values)
            reports[test] = {"fit_analysis": fit, "query_analysis": test, "targets": targets, "settings": settings,
                             "methods": list(values), "predictions_sha256": file_digest(path)}
        write_receipt(stage, {"scope": "Washington LV fitting to Sydney LV RNA-only forecasts",
                              "protocol_sha256": file_digest(spec_path), "fit_replay_sha256": spec["fit_replay_sha256"],
                              "fit_donors": len(donors), "query_roster": roster, "rna": info, "encoder": encoder,
                              "assays": reports, "query_outcome_values_accessed": False,
                              **({"analysis_timing": spec["analysis_timing"]} if "analysis_timing" in spec else {}),
                              "kernel_sha256": file_digest(Path(__file__).with_name("metabolic_kernel_complementarity.py")),
                              "source_sha256": file_digest(Path(__file__))})
        stage.rename(out)


def deposited_positive_json(path, study, analysis, unit, aliquots, features):
    record, = read_json(path)
    identity = record["METABOLOMICS WORKBENCH"]
    assay = record["MS_METABOLITE_DATA"]
    if (identity["STUDY_ID"], identity["ANALYSIS_ID"], record["MS"]["ION_MODE"], assay["Units"]) != (
            study, analysis, "POSITIVE", unit):
        raise ValueError("Unexpected Sydney positive-mode deposit identity or abundance units")
    samples = [r["Sample ID"] for r in record["SUBJECT_SAMPLE_FACTORS"]]
    if len(samples) != len(set(samples)) or set(samples) != aliquots:
        raise ValueError("Sydney positive-mode deposit does not reproduce the registered assay roster")
    rows = assay["Data"]
    names = [row["Metabolite"].replace("''", "'") for row in rows]
    annotated = [row["Metabolite"].replace("''", "'") for row in assay["Metabolites"]]
    fields = {"Metabolite", *samples}
    if (len(names) != len(features) or set(names) != features or Counter(annotated) != Counter(names)
            or any(set(row) != fields for row in rows)):
        raise ValueError("Sydney positive-mode deposit does not reproduce the registered assay feature axis")
    values = np.array([[float(row[s]) if row[s].strip() else np.nan for s in samples] for row in rows]).T
    if np.isinf(values).any() or (values[np.isfinite(values)] < 0).any():
        raise ValueError("Invalid numeric abundance in the Sydney positive-mode deposit")
    return pd.DataFrame(values, index=samples, columns=names), {
        "sha256": file_digest(path), "samples_in_table": len(samples), "rows_in_table": len(rows),
        "uniquely_named_features": len(names), "unit": assay["Units"], "registry_unit": unit,
        "format": "Workbench mwTab JSON",
        "json_apostrophe_escapes_on_feature_axis": sum(name != row["Metabolite"] for name, row in zip(names, rows)),
    }


def locked_inputs(query, lock, spec_path):
    spec = registered(spec_path, query)
    locked = read_json(lock / "completed.json")
    roster, factors = query_roster(query)
    if (locked["query_outcome_values_accessed"] or locked["protocol_sha256"] != file_digest(spec_path)
            or locked["query_roster"] != roster or locked["fit_replay_sha256"] != spec["fit_replay_sha256"]
            or locked["encoder"]["weight_sha256"] != spec["weight_sha256"]
            or locked["encoder"]["upstream"]["checkpoint"] != spec["checkpoint"]
            or locked.get("analysis_timing") != spec.get("analysis_timing")):
        raise ValueError("Predictions do not reproduce the registered outcome-blind lock")
    prepared = {}
    for fit, test in (spec["primary"], spec["secondary"]):
        design = locked["assays"][test]
        packet = lock / f"{test}.npz"
        verify(packet, design["predictions_sha256"])
        with np.load(packet, allow_pickle=False) as saved:
            samples, targets = (saved[k].tolist() for k in ("sample", "target"))
            values = {method: saved[method] for method in design["methods"]}
        if (samples != list(roster) or targets != [v["refmet"] for v in design["targets"]]
                or design["fit_analysis"] != fit):
            raise ValueError(f"Prediction coordinates disagree with locked assay identities for {test}")
        prepared[test] = (samples, design["targets"], values)
    return spec, roster, factors, prepared


def measured_assay(query, spec, factors, annotations, analysis, samples, targets):
    detected = {r["metabolite_name"] for r in annotations if r["analysis_id"] == analysis}
    args = (spec["query_study"], analysis, spec["query_outcome_unit"], set(factors), detected)
    if analysis == spec["primary"][1]:
        data, source = deposited_positive_json(query / f"{analysis}.mwtab.json", *args)
    else:
        data, source = deposited_outcomes(query / f"{analysis}.mwtab.txt", *args)
        source["format"] = "Workbench mwTab text"
    return data.loc[samples, [r["query_feature"] for r in targets]].to_numpy(), source


def score(query, lock, spec_path, out):
    if out.exists():
        raise FileExistsError(out)
    spec, roster, factors, prepared = locked_inputs(query, lock, spec_path)

    panels, sources = {}, {}
    annotations = list(read_json(query / "ST003104-metabolites.json").values())
    for analysis, (samples, targets, values) in prepared.items():
        truth, sources[analysis] = measured_assay(query, spec, factors, annotations, analysis, samples, targets)
        slices = {"all": np.ones(len(samples), dtype=bool),
                  **{group: np.array([roster[s]["age_group"] == group for s in samples]) for group in ("old", "young")}}
        evaluations = {}
        for name, keep in slices.items():
            donors = np.asarray(samples)[keep]
            support = common_predictions(truth[keep], donors, {m: value[keep] for m, value in values.items()})
            evaluations[name] = {"donors": int(keep.sum()), "observed_cells": int(np.isfinite(truth[keep]).sum()),
                                 "targets": int(support["raw"].supported.sum()),
                                 "score": summarize({analysis: support}, {analysis: "Sydney Age-OME"},
                                                    {analysis: "abundance"}, {}, spec["bootstrap_donor_draws"])}
        panels[analysis] = evaluations
    primary = spec["primary"][1]
    report = {"scope": "cross-study held-donor assay validation conditional on the frozen checkpoint",
              "protocol_sha256": file_digest(spec_path), "prediction_lock_sha256": file_digest(lock / "completed.json"),
              "external_assay_sources": sources, "panels": panels, "primary_analysis": primary,
              "primary_thresholds": primary_thresholds(panels[primary]["all"], spec),
              "checkpoint_training_membership_verified": False, "original_v12_models_used": False}
    if "analysis_timing" in spec:
        report["analysis_timing"] = spec["analysis_timing"]
    with out.open("x") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="mode", required=True)
    fit = actions.add_parser("forecast")
    grade = actions.add_parser("score")
    for command in (fit, grade):
        for name in ("query", "spec-path", "out"):
            command.add_argument(f"--{name}", type=Path, required=True)
    for name in ("fit-study", "fit-replay", "fit-annotations", "weights"):
        fit.add_argument(f"--{name}", type=Path, required=True)
    fit.add_argument("--paper-release", type=Path)
    fit.add_argument("--device", choices=("cpu", "mps"), default="mps")
    grade.add_argument("--lock", required=True, type=Path)
    args = vars(parser.parse_args())
    method = forecast if args.pop("mode") == "forecast" else score
    method(**args)


if __name__ == "__main__":
    main()
