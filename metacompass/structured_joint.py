"""Warm-start CPTAC interaction training from the matched TCGA RNA objectives."""
import argparse
import json
from pathlib import Path

import torch
import numpy as np

from data_pipeline.download import file_digest
from metacompass.protein import seed_everything, write_json
from metacompass.structured_training import optimize, prepare, train_interactions
from metacompass.training_runtime import atomic_save
from models.compass_adapter import resolve_device
from models.proteomic_transfer import masked_huber
from models.structured_interaction import StructuredProteinTeacher, StructuredStudent, normalized_membership


def run(root, foundation, cptac, tcga, out, device):
    device = resolve_device(device)
    out.mkdir(parents=True, exist_ok=False)
    prior_run = torch.load(cptac / "architecture.pt", map_location="cpu", weights_only=True)
    tcga_meta = torch.load(tcga / "tcga.pt", map_location="cpu", weights_only=True)
    cfg = {**prior_run["config"], "interaction_controls": ["full", "no_immune"]}
    data, masks, prior, meta = prepare(root, root / "data/raw", out, cfg, foundation, device)
    if (prior_run["metadata"] != meta or tcga_meta["axis"] != meta["immune_axis"]
            or any(tcga_meta[k] != meta[k] for k in ("foundation_sha256", "program_sha256", "compass_sha256"))):
        raise ValueError("Joint pretraining requires identical CPTAC setup and compatible TCGA provenance")
    width = 128
    teacher = StructuredProteinTeacher(*masks, width, cfg["teacher_layers"]).to(device)
    student = StructuredStudent(next(iter(data["train"].values()))["rna"].shape[-1],
                                normalized_membership(masks[-1].T), prior_run["studies"], width, 7).to(device)
    paths = {"teacher": cptac / "teacher_structured_128.pt", "student": cptac / "student_structured_128.pt"}
    for label, net in (("teacher", teacher), ("student", student)):
        net.load_state_dict(torch.load(paths[label], map_location="cpu", weights_only=True))
        net.eval().requires_grad_(False)
    seed_everything(cfg["seed"], cfg["threads"])
    rna_student = StructuredStudent(next(iter(data["train"].values()))["rna"].shape[-1],
                                    normalized_membership(masks[-1].T), prior_run["studies"], width, 7).to(device)

    def rna_loss(study, ix, batch, rng, training):
        x = batch["rna"][ix].to(device)
        target = x[..., :width]
        hold = torch.as_tensor(rng.random(target.shape) < cfg["mask_fraction"], device=device)
        input_mask = torch.cat((hold, torch.zeros_like(x[..., width:], dtype=torch.bool)), dim=-1)
        obs = rna_student.protein_tokens(x.masked_fill(input_mask, 0))
        return masked_huber(obs, target.masked_fill(~hold, torch.nan)), {}

    control = optimize("student_rna_control", rna_student, data, rna_loss, cfg, device, out)
    weight_paths = {k: tcga / f"tcga_{k}.pt" for k in cfg["interaction_controls"]}
    tcga_meta["weights"] = {k: torch.load(p, map_location="cpu", weights_only=True) for k, p in weight_paths.items()}
    fitted = train_interactions(data, masks, prior, {"teacher_structured_128": teacher},
                                {"student_structured_128": student}, cfg, device, out, tcga_meta)
    checkpoint = out / "architecture.pt"
    atomic_save({"models": fitted, "metadata": meta, "config": cfg, "studies": prior_run["studies"]}, checkpoint)
    write_json(out / "run.json", {"architecture_sha256": file_digest(checkpoint),
                                 "rna_control": control, "cptac_artifacts": {k: file_digest(p) for k, p in paths.items()},
                                 "tcga_artifacts": {k: file_digest(p) for k, p in weight_paths.items()},
                                 "tcga_metadata_sha256": file_digest(tcga / "tcga.pt"),
                                 "cptac_metadata_sha256": file_digest(cptac / "architecture.pt")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("foundation", "cptac", "tcga", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    run(Path(__file__).resolve().parents[1], args.foundation, args.cptac, args.tcga, args.output, args.device)
