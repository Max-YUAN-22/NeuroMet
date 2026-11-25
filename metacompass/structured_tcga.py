"""TCGA RNA-only pretraining for the interaction encoder."""
import argparse
import gzip
import json
from importlib.resources import files
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from data_pipeline.download import file_digest
from data_pipeline.research import TCGA, patient_id, registry_at
from metacompass.clinical_research import overlap_prior
from metacompass.foundation import load_foundation, partitions
from metacompass.protein import seed_everything, write_json
from metacompass.structured_data import encode_immune, study_pool
from metacompass.structured_training import optimize, panels, rna_tokens
from metacompass.training_runtime import atomic_save
from models.compass_adapter import CompassAdapter, resolve_device
from models.proteomic_transfer import masked_huber
from models.structured_interaction import InteractionEncoder


DISEASE = dict(zip(
    ["acute myeloid leukemia", "adrenocortical cancer", "bladder urothelial carcinoma", "brain lower grade glioma",
     "breast invasive carcinoma", "cervical & endocervical cancer", "cholangiocarcinoma", "colon adenocarcinoma",
     "diffuse large b-cell lymphoma", "esophageal carcinoma", "glioblastoma multiforme", "head & neck squamous cell carcinoma",
     "kidney chromophobe", "kidney clear cell carcinoma", "kidney papillary cell carcinoma", "liver hepatocellular carcinoma",
     "lung adenocarcinoma", "lung squamous cell carcinoma", "mesothelioma", "ovarian serous cystadenocarcinoma",
     "pancreatic adenocarcinoma", "pheochromocytoma & paraganglioma", "prostate adenocarcinoma", "rectum adenocarcinoma",
     "sarcoma", "skin cutaneous melanoma", "stomach adenocarcinoma", "testicular germ cell tumor", "thymoma",
     "thyroid carcinoma", "uterine carcinosarcoma", "uterine corpus endometrioid carcinoma", "uveal melanoma"],
    "LAML ACC BLCA LGG BRCA CESC CHOL COAD DLBC ESCA GBM HNSC KICH KIRC KIRP LIHC LUAD LUSC MESO OV PAAD PCPG PRAD READ SARC SKCM STAD TGCT THYM THCA UCS UCEC UVM".split(),
    strict=True))


def balance_inputs(raw, studies, genes, per_cancer, seed):
    source = raw / "tcga_RSEM_gene_tpm.gz"
    phenotype = raw / "tcga_pancan_phenotype.tsv.gz"
    map_path = raw / "compass_gene_map.csv"
    known = pd.read_csv(phenotype, sep="\t").set_index("sample")["_primary_disease"].map(DISEASE)
    if not known.index.is_unique:
        raise ValueError("TCGA phenotype requires unique sample IDs")
    mapping = pd.read_csv(map_path).drop_duplicates("ensid", keep=False).drop_duplicates("gene_name", keep=False)
    ens = {e: g for e, g in zip(mapping.ensid, mapping.gene_name, strict=True) if g in genes}
    blocked = {patient_id(p) for study in studies.values() for p in study.patients}
    rows = {}
    with gzip.open(source, "rt") as handle:
        header = handle.readline().strip().split("\t")[1:]
        for j, sample in enumerate(header):
            case = patient_id(sample)
            code = known.get(sample)
            if TCGA.match(sample) and sample[13:15] == "01" and case not in blocked and isinstance(code, str):
                if case not in rows or sample < rows[case][0]:
                    rows[case] = (sample, code, j)
        choices = pd.DataFrame(rows.values(), columns=["sample", "cancer", "column"]).sort_values("sample")
        rng = np.random.default_rng(seed)
        if per_cancer:
            choices = pd.concat([d.iloc[rng.permutation(len(d))[:per_cancer]] for _, d in choices.groupby("cancer")])
        wanted = choices.column.to_numpy()
        foundation = np.full((len(wanted), len(genes)), np.nan, dtype=np.float32)
        columns = {gene: j for j, gene in enumerate(genes)}
        measured = set()
        for line in handle:
            feature, rest = line.split("\t", 1)
            gene = ens.get(feature.split(".", 1)[0])
            if gene is None:
                continue
            if gene in measured:
                raise ValueError("Duplicate mapped TCGA symbol")
            measured.add(gene)
            values = np.fromstring(rest, sep="\t", dtype=np.float32)
            if len(values) != len(header):
                raise ValueError("Nonrectangular TCGA RNA release")
            foundation[:, columns[gene]] = np.maximum(np.exp2(values[wanted]) - .001, 0)
    return (pd.DataFrame(foundation, index=choices["sample"], columns=genes).dropna(axis=1),
            choices["cancer"].to_numpy(), {x.name: file_digest(x) for x in (source, phenotype, map_path)})


def run(root, cache, cfg_path, foundation_path, output, device):
    output.mkdir(parents=True, exist_ok=False)
    device = resolve_device(device)
    cfg = json.loads(cfg_path.read_text())
    seed_everything(cfg["seed"], cfg["threads"])
    registry, digest = registry_at(root)
    genes, pathways, masks, prog = panels(root, registry)
    provider = CompassAdapter(cache, root / "configs/compass.json", "pt", "cpu")
    union = sorted(set(genes) | set(provider.genes))
    rna, groups, sources = balance_inputs(cache, study_pool(root, cache), union, cfg["tcga_per_cancer"], cfg["seed"])
    codes = json.loads(files("compass.tokenizer").joinpath("cancer_code.json").read_text())
    foundation = torch.load(foundation_path, weights_only=True, map_location="cpu")
    tower = load_foundation(foundation, registry, digest, device).eval().requires_grad_(False)
    split = partitions(groups, cfg["validation_fraction"], cfg["split_seed"])
    data = {"train": {}, "validation": {}}
    for group in sorted(set(groups)):
        ix = np.flatnonzero(groups == group)
        if len(ix) < 5:
            continue
        expr = rna.iloc[ix]
        immune, axis = encode_immune(expr, group, provider, codes, cfg["batch_size"])
        tokens = rna_tokens(tower, foundation, expr.reindex(columns=genes).to_numpy(np.float32),
                            masks[-1], cfg["batch_size"], device)
        for phase, selected in zip(data, split, strict=True):
            keep = np.isin(ix, selected)
            if keep.sum() < 2:
                continue
            data[phase][group] = {"rna": tokens[keep], "immune": immune[keep]}
        print(group, len(ix), flush=True)
    if set(data["train"]) != set(data["validation"]):
        raise ValueError("TCGA group missing in a selected partition")
    prior = overlap_prior(axis, pathways).T
    results = {}
    for mode in ("full", "no_immune"):
        seed_everything(cfg["seed"], cfg["threads"])
        model = InteractionEncoder(foundation["model_config"]["width"] + 2, 128, cfg["width"],
                                   cfg["interaction_layers"], prior).to(device)

        def train(study, ix, d, rng, training):
            x, immune = d["rna"][ix].to(device), d["immune"][ix].to(device)
            if mode == "no_immune":
                immune = torch.zeros_like(immune)
            hold = torch.as_tensor(rng.random(x.shape[:2]) < cfg["mask_fraction"], device=device)
            pred, _ = model(immune, x, x.new_zeros(*x.shape[:2], 128), hold)
            loss = masked_huber(model.rna_head(pred).squeeze(-1), x[..., -2].masked_fill(~hold, torch.nan))
            return loss, {}

        results[mode] = optimize(f"tcga_{mode}", model, data, train, cfg, device, output)
    atomic_save({"prior": prior, "axis": axis.tolist(), "foundation_sha256": file_digest(foundation_path),
                 "program_sha256": prog, "compass_sha256": provider.sha256, "config": cfg}, output / "tcga.pt")
    write_json(output / "run.json", {"counts": {p: {g: len(v["rna"]) for g, v in d.items()} for p, d in data.items()},
                                    "models": results, "source_sha256": sources, "config_sha256": file_digest(cfg_path),
                                    "device": device, "metadata_sha256": file_digest(output / "tcga.pt")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--foundation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    run(root, root / "data/raw", args.config, args.foundation, args.output, args.device)
