"""Five-cohort clinical transfer of the prespecified reference factorial."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from sklearn.preprocessing import StandardScaler
from torch import nn

from data_pipeline.clinical_research import load_clinical
from data_pipeline.compass_cohorts import binary_metrics
from data_pipeline.download import file_digest
from data_pipeline.research import registry_at
from metacompass.clinical_comparators import select_linear
from metacompass.clinical_optimization import inner_split
from metacompass.clinical_research import frozen_compass_features, overlap_prior, validate_cohorts
from metacompass.foundation import inputs, load_foundation
from metacompass.protein import write_json
from metacompass.reference_benchmark import build_panels, require_same_panel
from metacompass.structured_clinical import clinical_head, bootstrap_counts, bootstrap_scores, boot_delta
from metacompass.structured_training import rna_tokens
from metacompass.training_runtime import atomic_save
from models.compass_adapter import CompassAdapter, resolve_device
from models.reference_metabolic import ReferenceStudent
from models.structured_interaction import StructuredStudent, normalized_membership


class GatedCrossAttention(nn.Module):
    """Path-indexed residual with antigen and metabolic concept interaction."""
    def __init__(self, features, width, paths, prior):
        super().__init__()
        self.register_buffer("prior", prior.contiguous(), persistent=False)
        self.metabolic = nn.Linear(features, width)
        self.immune = nn.Linear(32, width)
        self.attention = nn.MultiheadAttention(width, 4, batch_first=True)
        self.gate = nn.Linear(2 * width, width)
        self.readout = nn.Parameter(torch.zeros(paths, width))
        self.norm = nn.LayerNorm(width)

    def forward(self, base, tokens, immune):
        x, i = self.metabolic(tokens), self.immune(immune)
        a, _ = self.attention(x, i, i, attn_mask=self.prior.T.contiguous(), need_weights=False)
        gain = self.gate(torch.cat((x, a), dim=-1)).sigmoid()
        per_path = (self.norm(x + a * gain) * self.readout).sum(-1) / x.shape[1] ** .5
        return base + per_path.sum(-1), per_path


def run(root, fold, foundation, output, device):
    output.mkdir(parents=True, exist_ok=False)
    device = resolve_device(device)
    cfg = json.loads((root / "configs/structured_clinical.json").read_text())
    registry, reg = registry_at(root)
    genes, pathways, masks, dynamic, prov = build_panels(root, registry)
    storage = torch.load(fold / "preprocessing.pt", map_location="cpu", weights_only=True)
    if storage["meta"]["cancer"] != storage["cfg"]["clinical_reference_fold"]:
        raise ValueError("Clinical models must use the fixed, prespecified CPTAC fold")
    require_same_panel(storage["meta"], prov)
    if storage["meta"]["foundation_sha256"] != file_digest(foundation):
        raise ValueError("Foundation mismatches reference pretraining")
    ck = torch.load(foundation, weights_only=True, map_location="cpu")
    tower = load_foundation(ck, registry, reg, device).eval().requires_grad_(False)
    compass = CompassAdapter(root / "data/raw", root / "configs/compass.json", "pt", device)
    names = cfg["primary_cohorts"]
    cohorts = {n: load_clinical(n, root / "data/raw", compass.genes, registry, root / "configs") for n in names}
    validate_cohorts(cohorts)
    history = root / "artifacts/structured-interaction/cptac"
    hist_meta = torch.load(history / "architecture.pt", weights_only=True, map_location="cpu")
    hist_path = root / "artifacts/mac-training/stage-a-wide/metabolic_foundation.pt"
    if hist_meta["metadata"]["foundation_sha256"] != file_digest(hist_path):
        raise ValueError("PR #10 baseline does not match its foundation")
    historical = torch.load(hist_path, weights_only=True, map_location="cpu")
    orig = load_foundation(historical, registry, reg, device).eval().requires_grad_(False)
    legacy = StructuredStudent(386, normalized_membership(masks[-1].T), hist_meta["studies"], 128, 7).to(device)
    legacy.load_state_dict(torch.load(history / "student_structured_128.pt", weights_only=True, map_location="cpu"))
    legacy.eval().requires_grad_(False)
    models, hashes = {}, {}
    train = storage["meta"]["counts"]["train"]
    hashes["pr10"] = file_digest(history / "student_structured_128.pt")
    for seed in storage["cfg"]["seeds"]:
        for kind in ("historical", "fixed", "sparse", "dynamic"):
            for mode in (("paired",) if kind == "historical" else ("rna", "paired")):
                name = f"{kind}_{mode}_{seed}"
                p = fold / f"{name}.pt"
                settings = storage["cfg"]
                model = (StructuredStudent(386, normalized_membership(masks[-1].T), len(train), 128, 7)
                         if kind == "historical" else ReferenceStudent(dynamic, 386, settings["width"], settings["layers"],
                                                                       len(train), kind)).to(device)
                model.load_state_dict(torch.load(p, map_location="cpu", weights_only=True))
                models[name] = model.eval().requires_grad_(False), kind, mode
                hashes[name] = file_digest(p)
    features = {"pr10": []} | {k: [] for k in models}
    labels, samples, immune, scores = [], [], [], []
    for n, cohort in cohorts.items():
        x = cohort.expression.reindex(columns=genes).to_numpy(dtype=np.float32)
        expr, seen = inputs(x, storage["center"], storage["scale"])
        h = rna_tokens(tower, ck, x, masks[-1], 16, device)
        hist = rna_tokens(orig, historical, x, masks[-1], 16, device)
        with torch.no_grad():
            features["pr10"].append(torch.cat([legacy.protein_tokens(v.to(device)).cpu() for v in hist.split(16)]))
            for name, (net, kind, mode) in models.items():
                rows = []
                for a,b,c in zip(expr.split(16), seen.split(16), h.split(16), strict=True):
                    z = c.to(device)
                    if kind == "historical":
                        z = net.protein_tokens(z)
                    else:
                        # Compare the common encoder output for paired and RNA-only in the factorial.
                        z = net.tokens(a.to(device), b.to(device), z)
                    rows.append(z.cpu())
                features[name].append(torch.cat(rows))
        s, v = frozen_compass_features(compass, cohort, 16, root / "artifacts/structured-interaction/clinical_compass")
        s = s.drop(columns="CANCER")
        prior = overlap_prior(s.columns, pathways)
        immune.append(torch.as_tensor(v.to_numpy(), dtype=torch.float32).reshape(len(s), len(s.columns), 32))
        scores.append(s.to_numpy())
        labels.extend(cohort.labels)
        samples.extend([n] * len(s))
    y, groups = np.asarray(labels), np.asarray(samples)
    immune, scores = torch.cat(immune), np.concatenate(scores)
    features = {k: torch.cat(v) for k,v in features.items()}
    metrics, contrasts, diagnostics, traces, checkpoint = [], [], [], [], {}
    # All three heads for the primary seed; a second training seed repeats the additive contrast.
    for n in names:
        test = groups == n
        fit, dev = inner_split(~test, y, groups, cfg)
        standardize = StandardScaler().fit(scores[fit])
        values = standardize.transform(scores)
        match, selection = select_linear(values, y, fit, dev, groups, cfg["matched_grid"], cfg["seed"])
        base = torch.as_tensor(match.decision_function(values), dtype=torch.float32)
        fitted = {"immune": {"coef": torch.tensor(match.coef_), "intercept": torch.tensor(match.intercept_),
                             "mean": torch.tensor(standardize.mean_), "scale": torch.tensor(standardize.scale_),
                             **selection}}
        checkpoint[n] = fitted
        predictions = {("immune","none"): expit(base[test].numpy())}
        for name, terms in features.items():
            primary = str(storage["cfg"]["seeds"][0])
            for kind in (("additive","bilinear","gated") if name == "pr10" or name.endswith(primary) else ("additive",)):
                model = (lambda: GatedCrossAttention(terms.shape[-1], cfg["structured_head_width"], terms.shape[1], prior)) if kind == "gated" else None
                logit, stats, curve, state, _ = clinical_head(base, terms, immune, y, fit, dev, test, groups,
                                                              cfg, device, kind, True, head_factory=model)
                fitted[f"{name}/{kind}"] = state
                predictions[name,kind] = expit(logit)
                head = {"cohort":n,"model":name,"head":kind}
                diagnostics.append({**head,**stats})
                traces.extend({**head,**x} for x in curve)
        weights = bootstrap_counts(y[test], cfg["seed"], cfg["bootstrap_replicates"])
        bootstrap = {key: bootstrap_scores(y[test], score, weights) for key, score in predictions.items()}
        baseline = bootstrap["pr10","additive"]
        point = {key: binary_metrics(y[test], value) for key, value in predictions.items()}
        for (name, kind), prediction in predictions.items():
            metrics.append({"cohort":n,"model":name,"head":kind,**binary_metrics(y[test],prediction),
                            **boot_delta(bootstrap[name,kind], baseline)})
            comparisons = []
            if "_paired_" in name and not name.startswith("historical"):
                comparisons.append(("protein_supervision", (name.replace("_paired_", "_rna_"), kind)))
            if name.startswith(("sparse_", "dynamic_")):
                comparisons.append(("learnable_structure", ("fixed_" + name.split("_", 1)[1], kind)))
            if kind in {"gated", "bilinear"}:
                comparisons.append(("fusion", (name, "additive")))
            for endpoint, reference in comparisons:
                metrics_a, metrics_b = point[name,kind], point[reference]
                contrasts.append({"cohort":n,"model":name,"head":kind,"comparison":endpoint,
                                  "reference":reference[0],"reference_head":reference[1],
                                  "auroc_delta":metrics_a["auroc"]-metrics_b["auroc"],
                                  "ap_delta":metrics_a["auprc_average_precision"]-metrics_b["auprc_average_precision"],
                                  **boot_delta(bootstrap[name,kind], bootstrap[reference])})
        print(f"Clinical LOCO {n}", flush=True)
    for k,v in (("metrics",metrics),("contrasts",contrasts),("diagnostics",diagnostics),("curves",traces)):
        pd.DataFrame(v).to_csv(output/f"{k}.csv",index=False)
    path = output / "clinical.pt"
    atomic_save(checkpoint,path)
    write_json(output/"run.json", {"device":device,"compass_sha256":compass.sha256,"model_hashes":hashes,
                                  "benchmark_preprocess_sha256": file_digest(fold/"preprocessing.pt"),
                                  "config_sha256":file_digest(root/"configs/structured_clinical.json"),
                                  "checkpoint_sha256":file_digest(path), **prov})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("fold","foundation","output"):
        p.add_argument(f"--{name}",type=Path,required=True)
    p.add_argument("--device",default="auto")
    a=p.parse_args()
    run(Path(__file__).resolve().parents[1],a.fold,a.foundation,a.output,a.device)
