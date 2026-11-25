"""Run frozen feature extraction and a local official Gide integration check."""

import json
import os
import platform
import random
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from data_pipeline.download import file_digest
from data_pipeline.compass_cohorts import gide_metrics, rose_input
from models.compass_adapter import CompassAdapter, read_tpm


def run_compass(args, root: Path) -> None:
    from compass import loadcompass

    if args.batch_size < 1:
        raise ValueError("Batch size must be positive")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    gide = args.mode == "verify_compass_gide"
    rose = args.mode == "extract_compass_rose"
    source_tpm = args.cache / ("rose_tpm.tsv.gz" if rose else "compass_gide_tpm.tsv") if (gide or rose) else args.input
    if source_tpm is None or ((gide or rose) and args.input is not None):
        raise ValueError("Use --input for extract_compass_pt; the cohort commands use cached releases")
    config = args.config or root / "configs" / "compass.json"
    output = args.output or root / "artifacts" / "compass"
    adapter = CompassAdapter(args.cache, config, "pt", args.device)
    if rose:
        x, rose_report = rose_input(args.cache, adapter.genes, root / "configs" / "rose_compass.json")
    else:
        x = read_tpm(source_tpm)
    extract, project = adapter.features(x, batch_size=args.batch_size)
    result = {
        "mode": args.mode, "device": adapter.device, "batch_size": args.batch_size, "seed": args.seed,
        "python": platform.python_version(), "platform": f"{platform.system()} {platform.machine()}",
        "immuno_compass": version("immuno-compass"), "torch": torch.__version__,
        "config_sha256": file_digest(config), "input_sha256": file_digest(source_tpm),
        "pt_sha256": adapter.sha256, "pt_exposure": adapter.checkpoint["exposure"],
        "n_samples": len(x), "n_genes": len(adapter.genes),
        "extract_shape": list(extract.shape), "extract_includes_cancer_token": "CANCER" in extract.columns,
        "project_long_shape": list(project.shape),
        "project_tensor_shape": [len(x), adapter.config["project_concepts"], project.shape[1]],
        "trainable_stored_backbone_parameters": sum(p.numel() for p in adapter.model.model.parameters() if p.requires_grad),
    }
    result["native_input_contract"] = {"extract": "raw TPM passed to native log2(TPM+1) and saved scaler",
                                       "project": "raw TPM passed to native GeneData without saved scaler"}
    if rose:
        result["rose"] = rose_report
    if gide:
        loco = CompassAdapter(args.cache, config, "gide_loco", args.device)
        probability = loco.response(x, batch_size=args.batch_size)
        reference = loadcompass(os.path.relpath(loco.path), map_location="cpu")
        reference.device = loco.device
        _, native_prediction = reference.predict(x, batch_size=args.batch_size, num_workers=0)
        np.testing.assert_allclose(probability.to_numpy(), native_prediction[1].to_numpy(), rtol=1e-6, atol=1e-7)
        result.update(
            gide_clinical_sha256=file_digest(args.cache / "compass_gide_clinical.tsv"),
            official_loco_sha256=loco.sha256,
            local_gide_benchmark=gide_metrics(args.cache, probability),
            official_loco_exposure=loco.checkpoint["exposure"],
            local_native_loco_match=True,
            local_native_loco_max_abs_difference=float(np.max(np.abs(probability - native_prediction[1]))),
            web_server_prediction_parity="not checked",
        )
    output.mkdir(parents=True, exist_ok=True)
    extract.to_csv(output / "pt_extract.local.tsv", sep="\t")
    project.to_csv(output / "pt_project.local.tsv", sep="\t")
    if gide:
        probability.to_csv(output / "official_leave_gide_probabilities.local.tsv", sep="\t")
    (output / "compass_verification.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
