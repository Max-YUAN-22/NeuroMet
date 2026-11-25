"""Fit the same pathway-level protein readout on each frozen representation."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge

from metacompass.cancer_generalization import vector_spearman
from metacompass.protein import seed_everything
from metacompass.structured_training import module_values, panels, prepare
from data_pipeline.research import registry_at
from models.compass_adapter import resolve_device
from models.structured_interaction import InteractionEncoder, StructuredStudent, normalized_membership


def module_readout(fit_tokens, test_tokens, fit_protein, test_protein, pathways, penalty):
    predictions = []
    for p in range(fit_tokens.shape[1]):
        valid = np.isfinite(fit_protein[:, p])
        if valid.sum() < 10:
            predictions.append(np.zeros(len(test_tokens)))
            continue
        x = fit_tokens[valid, p]
        scale = x.std(0).clip(.05)
        fit = Ridge(alpha=penalty).fit(x / scale, fit_protein[valid, p])
        predictions.append(fit.predict(test_tokens[:, p] / scale))
    rho, n = vector_spearman(test_protein, [np.stack(predictions, axis=1)], 10)
    return [{"pathway": p["id"], "spearman": r, "observed_patients": count}
            for p, r, count in zip(pathways, rho[0], n, strict=True)]


def run(root, foundation, cptac, joint, output, device):
    output.mkdir(parents=True, exist_ok=False)
    device = resolve_device(device)
    package = torch.load(cptac / "architecture.pt", map_location="cpu", weights_only=True)
    joint_package = torch.load(joint / "architecture.pt", map_location="cpu", weights_only=True)
    cfg = package["config"]
    seed_everything(cfg["seed"], cfg["threads"])
    _, pathways, _, _ = panels(root, registry_at(root)[0])
    data, masks, prior, metadata = prepare(root, root / "data/raw", output, cfg, foundation, device)
    if package["metadata"] != metadata or joint_package["metadata"] != metadata:
        raise ValueError("Probe data does not match paired training inputs")
    rna_width = next(iter(data["train"].values()))["rna"].shape[-1]
    student = StructuredStudent(rna_width, normalized_membership(masks[-1].T), package["studies"], 128, 7).to(device)
    student.load_state_dict(torch.load(cptac / "student_structured_128.pt", map_location="cpu", weights_only=True))
    student.eval()
    fit = list(data["train"].values())
    test = list(data["test"].values())
    y_fit, y_test = [module_values(torch.cat([d["protein"] for d in group]), masks[-1]).numpy()
                     for group in (fit, test)]
    rows, attn = [], []
    for name, directory, variant, saved in (
        ("stage_a", None, None, None), ("protein_student", None, None, None),
        *((f"cptac_{n}", cptac, n, s) for n, s in package["models"].items()),
        *((f"joint_{n}", joint, n, s) for n, s in joint_package["models"].items()),
    ):
        net = None
        paths = len(pathways)
        if directory is not None:
            paths = saved["paths"]
            net = InteractionEncoder(rna_width, 128, cfg["width"], cfg["interaction_layers"], saved["prior"]).to(device)
            net.load_state_dict(torch.load(directory / f"interaction_{variant}.pt", map_location="cpu", weights_only=True))
            net.eval()
        groups = []
        with torch.no_grad():
            for evaluation, group in enumerate((fit, test)):
                features = []
                weight_sum = None
                patients = 0
                for study in group:
                    for start in range(0, len(study["rna"]), cfg["batch_size"]):
                        k = slice(start, start + cfg["batch_size"])
                        a = study["rna"][k, :paths].to(device)
                        if name == "stage_a":
                            features.append(a.cpu())
                            continue
                        b = student.protein_tokens(a)
                        if net is None:
                            features.append(b.cpu())
                            continue
                        c = study["immune"][k].to(device)
                        if variant == "no_immune":
                            c = torch.zeros_like(c)
                        if variant == "no_protein":
                            b = torch.zeros_like(b)
                        tokens, weights = net(c, a, b, torch.zeros(a.shape[:2], dtype=torch.bool, device=device),
                                              diagnostics=bool(evaluation))
                        features.append(tokens.cpu())
                        if weights is not None:
                            weight_sum = weights.sum((0, 1)).cpu() if weight_sum is None else weight_sum + weights.sum((0, 1)).cpu()
                            patients += len(a) * weights.shape[1]
                groups.append(torch.cat(features).numpy())
                if patients:
                    a = weight_sum.numpy() / patients
                    for j, path in enumerate(pathways[:paths]):
                        for k, concept in enumerate(metadata["immune_axis"]):
                            attn.append({"model": name, "pathway": path["id"], "concept": concept,
                                         "mean_attention": a[j, k]})
        rows.extend({"model": name, **result} for result in
                    module_readout(*groups, y_fit[:, :paths], y_test[:, :paths], pathways[:paths], 10.))
        print(f"Protein probe {name}", flush=True)
    pd.DataFrame(rows).to_csv(output / "pathway_probes.csv", index=False)
    pd.DataFrame(attn).to_csv(output / "outer_attention.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("foundation", "cptac", "joint", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    run(Path(__file__).resolve().parents[1], args.foundation, args.cptac, args.joint, args.output, args.device)
