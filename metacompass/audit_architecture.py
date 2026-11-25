"""Numerical audit of the historical stack on real saved research inputs."""
import argparse
import itertools
from pathlib import Path

import numpy as np
import torch

from data_pipeline.research import registry_at
from metacompass.clinical_research import MetabolicFeatures
from metacompass.foundation import inputs
from metacompass.protein import write_json
from models.clinical_research import ClinicalResidual
from models.structured_interaction import count_parameters


def audit(root, output):
    registry, digest = registry_at(root)
    raw = root / "artifacts/mac-training"
    feature = MetabolicFeatures(registry, digest, raw / "stage-a-wide/metabolic_foundation.pt",
                                raw / "stage-b-adapter/proteomic_student.pt", "cpu")
    saved = torch.load(raw / "stage-c/clinical_folds.local.pt", map_location="cpu", weights_only=True)
    fold = next(iter(saved["folds"].values()))
    x, observed = inputs(fold["raw_test"], feature.checkpoint["rna_location"], feature.checkpoint["rna_scale"])
    torch.set_num_threads(3)
    x, observed = x[:32], observed[:32]
    g = feature.tower
    student = feature.student
    with torch.no_grad():
        local = g.local_tokens(x, observed)
        ctx = g.encode(x, observed)
        adapted = student.adapt(ctx)
        abundance, residual, contrast, distill = student(ctx, feature.protein_study)
        cosine = torch.nn.functional.normalize(local.transpose(0, 1).flatten(1), dim=1)
        similarity = cosine @ cosine.T
        off_diagonal = similarity[torch.triu_indices(len(similarity), len(similarity), 1).unbind()]
        # A distillation head change is invisible to the Stage C default interface.
        student.distill.bias.add_(1.)
        changed = student(ctx, feature.protein_study)[-1]
        unchanged_adapter = torch.equal(adapted, student.adapt(ctx))
    pairs = []
    for a, b in itertools.combinations(registry["pathways"], 2):
        a_genes, b_genes = set(a["genes"]), set(b["genes"])
        shared = len(a_genes & b_genes)
        pairs.append({"path_a": a["name"], "path_b": b["name"], "jaccard": shared / len(a_genes | b_genes),
                      "smaller_containment": shared / min(len(a_genes), len(b_genes))})
    immune = fold["immune_test"][:len(ctx)]
    base = fold["base_test"][:len(ctx)]
    torch.manual_seed(823)
    head = ClinicalResidual(ctx.shape[-1], prior=saved["prior"])
    grad = []
    for step in range(2):
        net = head(base, immune, ctx)[0]
        loss = net.square().mean()
        head.zero_grad()
        loss.backward()
        params = dict(head.named_parameters())
        grad.append({k: float(params[k].grad.norm()) for k in
                     ("alpha_metabolic", "alpha_interaction", "metabolic.weight",
                      "immune_reads_metabolic.in_proj_weight", "interaction_effect.1.weight")})
        with torch.no_grad():
            for p in head.parameters():
                p -= .01 * p.grad
    # Remove the prior to isolate the structural permutation symmetry.
    head.prior = None
    with torch.no_grad():
        logits = head(base, immune, ctx)[0]
        permutation = torch.randperm(ctx.shape[1])
        ordered = head(base, immune, ctx[:, permutation])[0]
    prior = saved["prior"]
    write_json(output, {"enzyme_total": len(registry["enzymes"]),
                         "enzyme_single_gene": sum(len(z) == 1 for z in registry["enzymes"].values()),
                         "enzyme_partial_ec": sum("-" in k for k in registry["enzymes"]),
                         "learnable_enzyme_to_path_edges": 0,
                         "fixed_path_enzyme_edges": int(g.path_enzyme_weight.count_nonzero()),
                         "static_mixing_rank": int(torch.linalg.matrix_rank(g.enzyme_path_gene)),
                         "largest_pathways": sorted([(p["name"], len(p["genes"])) for p in registry["pathways"]],
                                                     key=lambda p: -p[1])[:5],
                         "nested_pairs_95": sum(p["smaller_containment"] >= .95 for p in pairs),
                         "highest_jaccard": sorted(pairs, key=lambda p: -p["jaccard"])[:5],
                         "local_token_cosine_before_context_median": float(off_diagonal.median()),
                         "prior": {"shape": list(prior.shape), "nonzero": int(prior.count_nonzero()), "max": float(prior.max())},
                         "actual_shapes": {k: list(v.shape) for k, v in
                                           zip(("rna_path", "adapted", "abundance", "residual", "contrast", "global_distill"),
                                               (ctx, adapted, abundance, residual, contrast, distill), strict=True)},
                         "parameters": {"foundation": count_parameters(g), "student": count_parameters(student),
                                        "legacy_clinical_head": count_parameters(head)},
                         "default_adapter_unchanged_after_distill_bias_ablation": unchanged_adapter,
                         "direct_head_max_delta": float((changed - distill).abs().max()),
                         "legacy_no_prior_path_permutation_max_logit_diff": float((logits - ordered).abs().max()),
                         "clinical_gradients": grad})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    audit(Path(__file__).resolve().parents[1], args.output)
