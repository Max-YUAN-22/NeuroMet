"""Seal Phase 2.5 Washington-to-Sydney predictions before scoring the external assays."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from course_benchmark.metrics import Panel, evaluate
from data_pipeline.download import file_digest
from metacompass import metabolic_cardiac_transfer as cardiac
from metacompass.metabolic_heart_kernel import COUNT_FILE, GTF_FILE, read_json, write_receipt
from metacompass.metabolic_kernel_complementarity import fit_outer
from metacompass.nextgen_data import Profiles, source_sha
from metacompass.nextgen_deepkernel import fit_deepkernel_v2
from metacompass.nextgen_fluxrank import SEEDS_V2, fit_predict
from scripts.metabolic_cardiac_phenotype_audit import decompose

METHODS = ("raw", "ranknet_5seed", "deepkernel_metaridge_v2")


def forecast(fit_study, fit_replay, fit_annotations, query, vocabulary, registry, spec_path, out, device):
    if out.exists():
        raise FileExistsError(out)
    spec = cardiac.registered(spec_path, query)
    cardiac.verify(fit_annotations, spec["fit_annotation_sha256"])
    cardiac.verify(fit_replay / "completed.json", spec["fit_replay_sha256"])
    replay = read_json(fit_replay / "completed.json")
    cardiac.verify(fit_study / COUNT_FILE, replay["encoded_rna"]["counts_sha256"])
    cardiac.verify(fit_study / GTF_FILE, replay["encoded_rna"]["gtf_sha256"])
    pairs = (spec["primary"], spec["secondary"])
    training = {fit: cardiac.fit_packet(fit_replay, replay, fit) for fit, _ in pairs}
    samples, donors, _, _ = training[pairs[0][0]]
    if any(not np.array_equal(row[0], samples) or not np.array_equal(row[1], donors) for row in training.values()):
        raise ValueError("The registered Washington LV assay rosters differ")
    roster, _ = cardiac.query_roster(query)
    held = np.array(list(roster))
    fit_meta = list(read_json(fit_annotations).values())
    query_meta = list(read_json(query / "ST003104-metabolites.json").values())
    registry_data = read_json(registry)
    manifest = read_json(vocabulary / "manifest.json")
    if (manifest["checkpoint"]["checkpoint_id"] != spec["checkpoint"]
            or manifest["files"]["model.pt"]["sha256"] != spec["weight_sha256"]):
        raise ValueError("The supplied vocabulary does not belong to the registered BulkFormer release")
    vocab_sha = manifest["files"]["gene_vocab.csv"]["sha256"]
    cardiac.verify(vocabulary / "gene_vocab.csv", vocab_sha)
    (x, q, genes), rna = cardiac.expression(fit_study, query, samples, held, vocabulary)
    if (rna["shared_gene_denominator"], rna["shared_checkpoint_genes"]) != (24735, 19046):
        raise ValueError("The common Washington–Sydney RNA axis differs from the locked protocol")
    # This projection only serves the legacy RNA controls. The raw Ridge uses the
    # original raw kernel and donor-fold alpha selection, independent of projection.
    projection = np.random.default_rng(SEEDS_V2[0]).standard_normal((len(genes), 1))
    out.parent.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(1), TemporaryDirectory(dir=out.parent) as folder:
        stage = Path(folder) / "forecasts"
        stage.mkdir(mode=0o700)
        records = {}
        for fit_id, query_id in pairs:
            _, _, names, truth = training[fit_id]
            indices, targets = cardiac.eligible_targets(fit_meta, query_meta, fit_id, query_id, names, truth)
            if len(targets) != (13 if query_id == spec["primary"][1] else 14):
                raise ValueError(f"Locked target count differs for {query_id}")
            target = np.array([row["refmet"] for row in targets])
            fit = Profiles(x, samples, donors, np.repeat(spec["fit_study"], len(samples)), genes, target)
            test = Profiles(q, held, held, np.repeat(spec["query_study"], len(held)), genes, target)
            labels = truth[:, indices]
            raw, ridge = fit_outer(x, q, None, None, projection, labels, donors, False)
            rank, rank_info = fit_predict(
                fit, labels, test, registry=registry_data, parents=[None] * len(target),
                arms=("ranknet",), strategy="donor", seeds=SEEDS_V2, device=device,
            )
            deep, deep_info = fit_deepkernel_v2(
                fit, labels, test, registry=registry_data, strategy="donor", seeds=SEEDS_V2, device=device,
            )
            values = {"raw": raw["raw"], "ranknet_5seed": rank["ranknet"], **deep}
            if tuple(values) != METHODS or any(p.shape != (len(held), len(target)) or not np.isfinite(p).all()
                                               for p in values.values()):
                raise ValueError(f"Missing or nonfinite Sydney forecasts for {query_id}")
            path = stage / f"{query_id}.npz"
            np.savez_compressed(path, sample=held, target=target, **values)
            records[query_id] = {"fit_analysis": fit_id, "targets": targets, "predictions_sha256": file_digest(path),
                                 "raw_ridge_penalty": ridge["penalty"], "ranknet": rank_info, "deepkernel": deep_info}
        write_receipt(stage, {
            "protocol_sha256": file_digest(spec_path), "fit_replay_sha256": spec["fit_replay_sha256"],
            "fit_donors": len(donors), "query_roster": roster, "query_outcomes_read": 0, "rna": rna,
            "registry_sha256": file_digest(registry), "vocabulary_sha256": vocab_sha,
            "source_sha256": file_digest(Path(__file__)), "git_sha": source_sha(),
            "seeds": list(SEEDS_V2), "assays": records,
        })
        stage.rename(out)


def locked_predictions(lock, spec_path, spec, roster):
    receipt = read_json(lock / "completed.json")
    if (receipt["query_outcomes_read"] != 0 or receipt["protocol_sha256"] != file_digest(spec_path)
            or receipt["query_roster"] != roster or receipt["fit_replay_sha256"] != spec["fit_replay_sha256"]
            or receipt["fit_donors"] != 28 or receipt["seeds"] != list(SEEDS_V2)):
        raise ValueError("The Phase 2.5 proof of the blind fit does not match the registered design")
    predictions = {}
    for fit_id, query_id in (spec["primary"], spec["secondary"]):
        entry = receipt["assays"][query_id]
        packet = lock / f"{query_id}.npz"
        cardiac.verify(packet, entry["predictions_sha256"])
        targets = entry["targets"]
        with np.load(packet, allow_pickle=False) as source:
            samples = source["sample"].tolist()
            if (samples != list(roster) or source["target"].tolist() != [r["refmet"] for r in targets]
                    or set(source.files) != {*METHODS, "sample", "target"} or entry["fit_analysis"] != fit_id):
                raise ValueError(f"Locked coordinates or methods differ for {query_id}")
            values = {method: source[method] for method in METHODS}
        if any(v.shape != (len(samples), len(targets)) or not np.isfinite(v).all() for v in values.values()):
            raise ValueError(f"Invalid locked values for {query_id}")
        predictions[query_id] = (samples, targets, values)
    return predictions


def score(query, lock, spec_path, audit_spec, out):
    if out.exists():
        raise FileExistsError(out)
    spec = cardiac.registered(spec_path, query)
    roster, factors = cardiac.query_roster(query)
    predictions = locked_predictions(lock, spec_path, spec, roster)
    design = read_json(audit_spec)
    cardiac.verify(spec_path, design["baseline_protocols_sha256"]["latest"])
    panels = score_panels(query, spec, roster, factors, predictions, design)
    record = {"protocol_sha256": file_digest(spec_path), "phenotype_protocol_sha256": file_digest(audit_spec),
              "forecast_lock_sha256": file_digest(lock / "completed.json"), "primary_panel": spec["primary"][1],
              "panels": panels, "assay_source_sha256": design["assay_source_sha256"],
              "bootstrap_donor_draws": spec["bootstrap_donor_draws"]}
    with out.open("x") as handle:
        json.dump(record, handle, indent=2, allow_nan=False)
        handle.write("\n")


def score_panels(query, spec, roster, factors, predictions, design):
    primary = spec["primary"][1]
    if primary != design["primary_panel"]:
        raise ValueError("The phenotype audit and transfer protocol name different primary assays")
    for name, digest in design["assay_source_sha256"].items():
        cardiac.verify(query / name, digest)
    annotations = list(read_json(query / "ST003104-metabolites.json").values())
    panels = {}
    for assay, (samples, targets, values) in predictions.items():
        truth, provenance = cardiac.measured_assay(query, spec, factors, annotations, assay, samples, targets)
        ages = [roster[s]["age_group"] for s in samples]
        sex = [dict(part.split(":", 1) for part in factors[s]["factors"].split(" | "))["Sex"].casefold()
               for s in samples]
        ages_by_sex = [f"{a}_{s}" for a, s in zip(ages, sex, strict=True)]
        if set(sex) != {"female", "male"} or len(set(ages_by_sex)) != 4:
            raise ValueError("Unexpected age × sex roster")
        stats = {"age": decompose(truth, values, ages), "age_sex": decompose(truth, values, ages_by_sex)}
        if assay == primary:
            for method in values:
                result = decompose(truth, values, ages_by_sex, exact_method=method,
                                   maximum=design["maximum_exact_permutations"])
                exact = result["methods"][method]["conditional_permutation"]
                if exact["permutations"] != 829_440:
                    raise ValueError("The primary assay does not reproduce the exact exchangeability count")
                stats["age_sex"]["methods"][method]["conditional_permutation"] = exact
        endpoint = Panel(assay, "Sydney Age-OME", "metabolite", np.array(samples),
                         np.array([r["refmet"] for r in targets]), np.ones(len(targets), bool), truth, values)
        draws = spec["bootstrap_donor_draws"]
        scores = evaluate([endpoint], reference="raw", boot=draws)
        panels[assay] = {"assay_source": provenance, "phenotype": stats, "paired": scores}
    return panels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train, grade = commands.add_parser("forecast"), commands.add_parser("score")
    for command in (train, grade):
        for key in ("query", "spec-path", "out"):
            command.add_argument(f"--{key}", type=Path, required=True)
    for key in ("fit-study", "fit-replay", "fit-annotations", "vocabulary", "registry"):
        train.add_argument(f"--{key}", type=Path, required=True)
    train.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    for key in ("lock", "audit-spec"):
        grade.add_argument(f"--{key}", type=Path, required=True)
    args = vars(parser.parse_args())
    command = args.pop("command")
    if command == "forecast":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.set_num_threads(1)
    (forecast if command == "forecast" else score)(**args)


if __name__ == "__main__":
    main()
