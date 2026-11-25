"""Stage RNA-only CMUH predictions from the frozen v1.2 fitting partition."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from threadpoolctl import threadpool_limits

from data_pipeline.download import file_digest
from metacompass import metabolic_kernel_complementarity
from metacompass.metabolic_bulkformer_cache import KIND
from metacompass.metabolic_formal_baselines import file_verified
from metacompass.metabolic_frozen_cv import bulkformer_replay_inputs
from metacompass.metabolic_kernel_complementarity import SEED, fit_outer
from metacompass.v8_upstream import CHECKPOINT, WEIGHTS


PANEL = "PDC000741_Positive"
METHODS = ("raw", "raw_frozen", "raw_best_rna")


def read_json(path):
    return json.loads(path.read_text())


def query_inputs(rna, frozen, audit, native_axis):
    audit = read_json(audit)
    encoder = audit["frozen_features"]
    if (encoder["weight_sha256"] != WEIGHTS or encoder["upstream"]["checkpoint"] != CHECKPOINT
            or encoder["pooling"] != "mean-observed-v1" or audit["assay_values_accessed"]):
        raise ValueError("Invalid RNA-only CMUH feature receipt")
    file_verified(rna, audit["rna_sha256"])
    file_verified(frozen, encoder["sha256"])
    with np.load(rna, allow_pickle=False) as data:
        tpm, genes = data["x"], data["gene"]
        ids, donors, tissue = (data[k] for k in ("lipidomics_mb_sample_id", "anonymized_patient_id", "tissue_type"))
    if (tpm.ndim != 2 or tuple(tpm.shape) != tuple(audit["rna_shape"]) or tpm.shape != (len(ids), len(genes))
            or donors.shape != ids.shape or tissue.shape != ids.shape or ids.ndim != 1 or genes.ndim != 1
            or len(set(ids)) != len(ids) or len(set(zip(donors, tissue, strict=True))) != len(ids)
            or any(not np.all(v != "") for v in (ids, donors, tissue)) or set(tissue) != {"TP", "NT"}
            or not np.isfinite(tpm).all() or np.any(tpm < 0)):
        raise ValueError("Malformed RNA profile, tissue or donor axes")
    lookup = {name: i for i, name in enumerate(genes)}
    if len(lookup) != len(genes) or len(set(native_axis)) != len(native_axis) or set(native_axis) - lookup.keys():
        raise ValueError("CMUH RNA is missing genes from the frozen v1.2 axis")
    x = np.log2(tpm[:, [lookup[name] for name in native_axis]] + 1).astype(np.float32)
    h = np.load(frozen, allow_pickle=False)
    if h.shape != (len(ids), 768) or h.dtype != np.float32 or not np.isfinite(h).all():
        raise ValueError("Unexpected CMUH BulkFormer feature shape or type")
    return x, h, {"sample": ids, "donor": donors, "tissue": tissue}


def select_endpoints(eligibility, archive_hash, scope_hash, rna_hash, panel, axis):
    if (eligibility["assay_values_accessed"] or eligibility["inputs_sha256"]["original_kernel_archive"] != archive_hash
            or eligibility["inputs_sha256"]["cmuh_rna"] != rna_hash
            or eligibility["archived_lipid_annotations"]["archived_scope_sha256"] != scope_hash):
        raise ValueError("Lipid eligibility was derived from different inputs")
    evidence = eligibility["frozen_lipid_coordinate_candidates"]
    confirmed = set(evidence["same_reported_adduct_refmet_ids"])
    endpoint_columns, endpoint_names = [], []
    columns = {int(target): i for i, target in enumerate(panel.targets)}
    for row in evidence["records"]:
        name = row["refmet_id"]
        if (row["panel"] != PANEL or name not in confirmed or not all(row[k] for k in (
                "formula_agrees", "ontology_polarity_agrees", "submitted_composition_agrees", "same_reported_adduct"))):
            continue
        coordinate = row["target_index"]
        if coordinate not in columns or coordinate < 0 or coordinate >= len(axis) or axis[coordinate] != row["original_id"]:
            raise ValueError(f"Inconsistent frozen coordinate for {name}")
        endpoint_columns.append(columns[coordinate])
        endpoint_names.append(name)
    if len(endpoint_names) != len(confirmed) or set(endpoint_names) != confirmed or not endpoint_names:
        raise ValueError("Expected one original fitting coordinate per CMUH lipid candidate")
    return np.asarray(endpoint_columns), np.asarray(endpoint_names)


def predict_fitting_panel(panel, fit_frozen, x_query, h_query, columns):
    if fit_frozen.shape != (len(panel.x_fit), h_query.shape[1]) or not np.isfinite(fit_frozen).all():
        raise ValueError("Malformed frozen fitting features")
    rng = np.random.default_rng(SEED)
    projection = rng.normal(size=(panel.x_fit.shape[1], fit_frozen.shape[1])).astype(np.float32)
    with threadpool_limits(4):
        forecasts, settings = fit_outer(panel.x_fit, x_query, fit_frozen, h_query, projection,
                                        panel.y_fit, panel.fit_donors, panel.inherited_transform)
    selected = {name: forecasts[name][:, columns] for name in METHODS}
    if any(not np.isfinite(model).all() for model in selected.values()):
        raise ValueError("A candidate lacks finite predictions from every method")
    return selected, settings


def lock(release, scope, fitting_frozen, archive, eligibility, rna, query_frozen, query_audit, out):
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    reference, screen = read_json(archive), read_json(eligibility)
    scope_hash = file_verified(scope / "contract.json", reference["scope_sha256"])
    if reference["frozen_sources"]["weight_sha256"] != WEIGHTS:
        raise ValueError("The archive uses different BulkFormer weights")
    _, receipt, panels = bulkformer_replay_inputs(release, scope, fitting_frozen, fitting_panel=PANEL)
    if (receipt["weight_sha256"] != WEIGHTS or (receipt.get("kind") != KIND
            and receipt["feature_sha256"] != reference["frozen_sources"]["feature_sha256"])):
        raise ValueError("The fitting cache is neither regenerated nor the archived artifact")
    (panel, fit_frozen, _), = panels
    if panel.name != PANEL or panel.task != "lipid" or len(panel.y_dev):
        raise ValueError("Expected the original fitting-only PDC lipid panel")

    axis_path = release / "sparse" / f"{PANEL}.axes.npz"
    with np.load(axis_path, allow_pickle=False) as source:
        target_axis = source["targets"]
    columns, names = select_endpoints(screen, file_digest(archive), scope_hash, file_digest(rna), panel, target_axis)
    native_axis = read_json(release / "prepared/manifest.json")["bulk_axis"]
    x_query, h_query, roster = query_inputs(rna, query_frozen, query_audit, native_axis)
    forecasts, settings = predict_fitting_panel(panel, fit_frozen, x_query, h_query, columns)
    with TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp) / "lock"
        stage.mkdir(mode=0o700)
        product = stage / "predictions.npz"
        np.savez_compressed(product, **roster, refmet=names, **forecasts)
        record = {"scope_sha256": scope_hash, "model_selection": settings, "methods": list(METHODS),
                  "fit_donors": len(set(panel.fit_donors)), "fit_targets_tuned": len(panel.targets),
                  "forecast_targets": names.tolist(), "profiles": len(roster["sample"]),
                  "prediction_sha256": file_digest(product), "fitting_assay_sha256": panel.assay_sha256,
                  "fitting_embedding_sha256": receipt["feature_sha256"],
                  "inputs_sha256": {name: file_digest(path) for name, path in {
                      "archive": archive, "eligibility": eligibility, "target_axis": axis_path,
                      "query_rna": rna, "query_frozen": query_frozen, "query_audit": query_audit}.items()},
                  "candidate_outcomes_accessed": False,
                  "pretraining_exclusion_verified": screen["latest_checkpoint_pretraining_exclusion_verified"],
                  "kernel_source_sha256": file_digest(Path(metabolic_kernel_complementarity.__file__)),
                  "source_sha256": file_digest(Path(__file__))}
        (stage / "completed.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
        stage.rename(out)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("release", "scope", "fitting-frozen", "archive", "eligibility", "rna", "query-frozen", "query-audit", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    print(json.dumps(lock(**vars(parser.parse_args())), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
