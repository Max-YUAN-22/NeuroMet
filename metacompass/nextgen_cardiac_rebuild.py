"""Rebuild the public Washington fit and replay the archived Sydney Ridge gate."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from data_pipeline.download import file_digest
from metacompass import metabolic_cardiac_transfer as cardiac
from metacompass.metabolic_heart_kernel import (
    ANNOTATION, COUNT_FILE, GTF_FILE, RNA_META, deposited_outcomes, read_json, roster, write_receipt,
)
from metacompass.metabolic_kernel_complementarity import fit_outer
from metacompass.nextgen_cardiac_transfer import METHODS, score_panels
from metacompass.nextgen_data import Profiles, source_sha
from metacompass.nextgen_deepkernel import fit_deepkernel_v2
from metacompass.nextgen_fluxrank import SEEDS_V2, fit_predict

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
TRANSFER = CONFIGS / "metabolic-cardiac-transfer.json"
HEART = CONFIGS / "metabolic-heart-kernel.json"
AUDIT = CONFIGS / "metabolic-cardiac-phenotype-audit.json"
# Registered transfer table reports the scores to four decimal places.
EXPECTED = {"AN005082": (13, 208, 0.1514), "AN005083": (14, 221, 0.0652)}


@contextmanager
def publish(out, receipt):
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as folder:
        stage = Path(folder) / "packet"
        stage.mkdir(mode=0o700)
        yield stage
        write_receipt(stage, receipt)
        stage.rename(out)


def json_output(out, data):
    with out.open("x") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def query_inputs(query):
    spec = read_json(TRANSFER)
    hashes = spec["query_inputs_sha256"]
    info_name = "Homo_sapiens.gene_info.gz"
    for name, digest in hashes.items():
        if name != info_name:
            cardiac.verify(query / name, digest)
    roster, factors = cardiac.query_roster(query)
    return spec, roster, factors, file_digest(query / info_name)


def rebuild(washington, query, vocabulary, out):
    spec, held, _, mapping_hash = query_inputs(query)
    heart = read_json(HEART)
    for name, digest in heart["metadata_sha256"].items():
        if name != RNA_META:
            cardiac.verify(washington / name, digest)
    geo, assays, matched = roster(washington)
    samples = np.array([donor + tissue for donor, tissue in matched if tissue == "M"])
    donors = np.array([donor for donor, tissue in matched if tissue == "M"])
    if len(matched) != 62 or len(geo) != 80 or len(samples) != 28 or len(set(donors)) != 28:
        raise ValueError("Washington public roster differs from the registered targeted-QC LV roster")
    all_qc = {d + t for (d, t), row in assays.items() if row["Targeted_metabolomics_QC"] == "pass"}
    fit_meta = list(read_json(washington / ANNOTATION).values())
    query_meta = list(read_json(query / "ST003104-metabolites.json").values())
    manifest = read_json(vocabulary / "manifest.json")
    if (manifest["checkpoint"]["checkpoint_id"], manifest["files"]["model.pt"]["sha256"]) != (
            spec["checkpoint"], spec["weight_sha256"]):
        raise ValueError("Unexpected RNA-axis vocabulary release")
    vocab_hash = manifest["files"]["gene_vocab.csv"]["sha256"]
    cardiac.verify(vocabulary / "gene_vocab.csv", vocab_hash)
    xq, rna = cardiac.expression(washington, query, samples, list(held), vocabulary)
    x, q, genes = xq
    sources = {name: file_digest(washington / name) for name in (COUNT_FILE, GTF_FILE, *heart["metadata_sha256"])}
    record = {"kind": "public Washington fit", "protocol_sha256": file_digest(TRANSFER),
              "washington_protocol_sha256": file_digest(HEART), "washington_sources": sources,
              "query_gene_info_sha256": mapping_hash, "vocabulary_sha256": vocab_hash,
              "query_roster": held, "fit_donors": len(donors), "query_outcomes_read": 0, "rna": rna,
              "assays": {}, "git_sha": source_sha(), "source_sha256": file_digest(Path(__file__))}
    with publish(out, record) as stage:
        axis = stage / "rna.npz"
        np.savez_compressed(axis, x=x, q=q, genes=genes, fit_sample=samples, fit_donor=donors, query_sample=np.array(list(held)))
        record["rna_sha256"] = file_digest(axis)
        for fit_id, query_id in (spec["primary"], spec["secondary"]):
            features = {row["metabolite_name"] for row in fit_meta if row["analysis_id"] == fit_id}
            data, source = deposited_outcomes(washington / f"{fit_id}.mwtab.txt", spec["fit_study"], fit_id,
                                              heart["assay_unit_by_analysis"][fit_id], all_qc, features)
            labels = np.log2(1 + data.loc[samples].to_numpy()).astype(np.float32)
            columns, targets = cardiac.eligible_targets(fit_meta, query_meta, fit_id, query_id, data.columns, labels)
            if len(targets) != EXPECTED[query_id][0]:
                raise ValueError(f"Registered target count differs for {query_id}")
            packet = stage / f"{fit_id}.npz"
            np.savez_compressed(packet, sample=samples, donor=donors, truth=labels,
                                target=data.columns.to_numpy(dtype=str), selected=columns)
            record["assays"][query_id] = {"fit_analysis": fit_id, "targets": targets, "fit_source": source,
                                          "packet_sha256": file_digest(packet)}


def fit_packets(rebuilt):
    record = read_json(rebuilt / "completed.json")
    if (record["kind"] != "public Washington fit" or record["fit_donors"] != 28
            or record["query_outcomes_read"] != 0 or record["protocol_sha256"] != file_digest(TRANSFER)):
        raise ValueError("Invalid public Washington fit receipt")
    path = rebuilt / "rna.npz"
    cardiac.verify(path, record["rna_sha256"])
    with np.load(path, allow_pickle=False) as axes:
        x, q, genes, samples, donors, held = (axes[k] for k in ("x", "q", "genes", "fit_sample", "fit_donor", "query_sample"))
    if len(set(donors)) != 28 or len(set(held)) != 16 or held.tolist() != list(record["query_roster"]):
        raise ValueError("Unexpected fit or query donor axes")
    result = {}
    for assay, detail in record["assays"].items():
        packet = rebuilt / f"{detail['fit_analysis']}.npz"
        cardiac.verify(packet, detail["packet_sha256"])
        target = np.array([r["refmet"] for r in detail["targets"]])
        with np.load(packet, allow_pickle=False) as saved:
            if (not np.array_equal(samples, saved["sample"]) or not np.array_equal(donors, saved["donor"])
                    or saved["target"][saved["selected"]].tolist() != [r["fit_feature"] for r in detail["targets"]]):
                raise ValueError(f"Rebuilt assay or target coordinates differ for {assay}")
            truth = saved["truth"][:, saved["selected"]]
        fit = Profiles(x, samples, donors, np.repeat("ST005210", len(samples)), genes, target)
        test = Profiles(q, held, held, np.repeat("ST003104", len(held)), genes, target)
        result[assay] = fit, truth, test, detail["targets"]
    return record, result


def forecast(rebuilt, out, ridge_lock=None, gate=None, registry=None):
    if out.exists():
        raise FileExistsError(out)
    record, packets = fit_packets(rebuilt)
    rebuilt_hash = file_digest(rebuilt / "completed.json")
    ridge_only = ridge_lock is None
    if not ridge_only:
        gate_record = read_json(gate)
        ridge_hash = file_digest(ridge_lock / "completed.json")
        if (gate_record["forecast_lock_sha256"] != ridge_hash or gate_record["rebuilt_sha256"] != rebuilt_hash
                or gate_record["assay_source_sha256"] != read_json(AUDIT)["assay_source_sha256"]
                or not gate_passed(gate_record["panels"])):
            raise ValueError("The archived Ridge replay gate has not passed for this fitted packet")
        ridge_receipt, baseline = locked(ridge_lock, record["query_roster"], ("raw",))
        if ridge_receipt["rebuilt_sha256"] != rebuilt_hash:
            raise ValueError("Ridge lock belongs to a different public fit")
        network = read_json(registry)
    receipt = {"kind": "public Ridge lock" if ridge_only else "public next-gen lock",
               "rebuilt_sha256": rebuilt_hash, "protocol_sha256": file_digest(TRANSFER),
               "query_roster": record["query_roster"], "query_outcomes_read": 0, "assays": {},
               "source_sha256": file_digest(Path(__file__)), "git_sha": source_sha()}
    if not ridge_only:
        receipt.update(gate_sha256=file_digest(gate), ridge_lock_sha256=ridge_hash, seeds=list(SEEDS_V2),
                       registry_sha256=file_digest(registry))
    with publish(out, receipt) as stage:
        for assay, (fit, labels, test, targets) in packets.items():
            detail = {"targets": targets}
            if ridge_only:
                projection = np.random.default_rng(SEEDS_V2[0]).standard_normal((len(fit.genes), 1))
                raw, info = fit_outer(fit.x, test.x, None, None, projection, labels, fit.donor, False)
                values = {"raw": raw["raw"]}
                detail["penalty"] = info["penalty"]
            else:
                samples, expected_targets, ridge_values = baseline[assay]
                if samples != test.sample.tolist() or targets != expected_targets:
                    raise ValueError("Ridge and next-generation assay coordinates differ")
                rank, rank_info = fit_predict(fit, labels, test, registry=network, parents=[None] * len(fit.targets),
                                              arms=("ranknet",), strategy="donor", seeds=SEEDS_V2, device="cpu")
                deep, deep_info = fit_deepkernel_v2(fit, labels, test, registry=network, strategy="donor", device="cpu")
                values = {**ridge_values, "ranknet_5seed": rank["ranknet"], **deep}
                detail.update(ranknet=rank_info, deepkernel=deep_info)
            if any(p.shape != (len(test.sample), len(test.targets)) or not np.isfinite(p).all() for p in values.values()):
                raise ValueError(f"Incomplete blind forecast for {assay}")
            path = stage / f"{assay}.npz"
            np.savez_compressed(path, sample=test.sample, target=test.targets, **values)
            receipt["assays"][assay] = {**detail, "predictions_sha256": file_digest(path)}


def locked(lock, roster, methods):
    receipt = read_json(lock / "completed.json")
    if (receipt["query_outcomes_read"] != 0 or receipt["protocol_sha256"] != file_digest(TRANSFER)
            or receipt["query_roster"] != roster or set(receipt["assays"]) != set(EXPECTED)):
        raise ValueError("Invalid Sydney blind-lock provenance")
    panels = {}
    for assay, record in receipt["assays"].items():
        path = lock / f"{assay}.npz"
        cardiac.verify(path, record["predictions_sha256"])
        targets = record["targets"]
        with np.load(path, allow_pickle=False) as packet:
            samples = packet["sample"].tolist()
            if (samples != list(roster) or packet["target"].tolist() != [r["refmet"] for r in targets]
                    or len(targets) != EXPECTED[assay][0] or set(packet.files) != {"sample", "target", *methods}):
                raise ValueError(f"Sydney packet coordinates or method mismatch for {assay}")
            values = {method: packet[method] for method in methods}
        if any(v.shape != (len(samples), len(targets)) or not np.isfinite(v).all() for v in values.values()):
            raise ValueError(f"Nonfinite or misaligned Sydney prediction for {assay}")
        panels[assay] = samples, targets, values
    return receipt, panels


def gate_passed(panels):
    for assay, (targets, cells, rho) in EXPECTED.items():
        row, = (r for r in panels[assay]["paired"]["macro"] if r["endpoint"] == "all" and r["method"] == "raw")
        if (row["targets"], row["observations"], round(row["mean_rho"], 4)) != (targets, cells, rho):
            return False
    return True


def score(query, lock, out, ridge_only):
    if out.exists():
        raise FileExistsError(out)
    spec, roster, factors, _ = query_inputs(query)
    design = read_json(AUDIT)
    cardiac.verify(TRANSFER, design["baseline_protocols_sha256"]["latest"])
    receipt, predictions = locked(lock, roster, ("raw",) if ridge_only else METHODS)
    if receipt["kind"] != ("public Ridge lock" if ridge_only else "public next-gen lock"):
        raise ValueError("Prediction lock kind differs from the requested scoring phase")
    if not ridge_only and ("gate_sha256" not in receipt or receipt["seeds"] != list(SEEDS_V2)):
        raise ValueError("Missing Ridge gate or five-seed fit evidence")
    panels = score_panels(query, spec, roster, factors, predictions, design)
    result = {"rebuilt_sha256": receipt["rebuilt_sha256"], "forecast_lock_sha256": file_digest(lock / "completed.json"),
              "assay_source_sha256": design["assay_source_sha256"], "bootstrap_donor_draws": spec["bootstrap_donor_draws"],
              "panels": panels, "archived_ridge_gate_passed": gate_passed(panels)}
    json_output(out, result)
    if not result["archived_ridge_gate_passed"]:
        raise ValueError(f"Archived Ridge output did not reproduce, see {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    operations = {
        "rebuild": ("washington", "query", "vocabulary"),
        "ridge-lock": ("rebuilt",),
        "ridge-gate": ("query", "lock"),
        "forecast": ("rebuilt", "ridge-lock", "gate", "registry"),
        "score": ("query", "lock"),
    }
    for action, names in operations.items():
        command = subs.add_parser(action)
        for name in (*names, "out"):
            command.add_argument(f"--{name}", type=Path, required=True)
    args = vars(parser.parse_args())
    action = args.pop("action")
    torch.set_num_threads(1)
    with threadpool_limits(1):
        if action == "rebuild":
            rebuild(**args)
        elif action in ("ridge-lock", "forecast"):
            forecast(**args)
        else:
            score(**args, ridge_only=action == "ridge-gate")


if __name__ == "__main__":
    main()
