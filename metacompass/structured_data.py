"""Build aligned, frozen COMPASS inputs from audited CPTAC TPM."""
import json
from importlib.resources import files
from zipfile import ZipFile

import numpy as np
import torch

from data_pipeline.download import file_digest
from data_pipeline.stage_b import read_matrix
from metacompass.clinical_research import overlap_prior
from metacompass.training_runtime import atomic_save
from models.compass_adapter import CompassAdapter

CANCER = {"OV": "OV", "COAD": "COAD", "BRCA": "BRCA", "UCEC": "UCEC", "ccRCC": "KIRC",
          "LUAD": "LUAD", "BC": "BLCA", "GBM": "GBM", "HNSCC": "HNSC", "LUSC": "LUSC", "PDAC": "PAAD"}


def encode_immune(rna, cancer, adapter, codes, batch_size):
    x = rna.reindex(columns=adapter.genes, fill_value=0.).copy()
    if len(set(adapter.genes) & set(rna.columns)) < .95 * len(adapter.genes):
        raise ValueError("Insufficient source COMPASS gene coverage")
    x.insert(0, "cancer_code", codes[cancer])
    s, v = adapter.features(x, batch_size=batch_size)
    names = s.columns.drop("CANCER")
    return torch.tensor(v.to_numpy(), dtype=torch.float32).reshape(len(s), len(names), -1), names


def cptac_immune(root, raw, studies, path, batch_size=32):
    config = root / "configs/compass.json"
    adapter = CompassAdapter(raw, config, "pt", "cpu")
    codes = json.loads(files("compass.tokenizer").joinpath("cancer_code.json").read_text())
    import pandas as pd

    catalog = pd.read_csv(root / "docs/phase1/candidate_qc.csv").set_index("study")["cancer"]
    keys = {name: s.report["rna"]["sha256"] for name, s in studies.items()}
    if path.exists():
        data = torch.load(path, weights_only=True, map_location="cpu")
        if data["sources"] != keys or data["provider"] != adapter.sha256 or data["batch_size"] != batch_size:
            raise ValueError("Frozen CPTAC immune feature source mismatch")
        if any(data["samples"][n] != s.patients for n, s in studies.items() if n in data["tokens"]):
            raise ValueError("Frozen CPTAC immune feature sample order mismatch")
        return data
    tokens, samples, excluded = {}, {}, {}
    axis = None
    with ZipFile(raw / "Transcriptome.zip") as archive:
        for name, study in studies.items():
            if catalog[name] not in CANCER:
                excluded[name] = "No single reviewed COMPASS histology mapping"
                continue
            expression, report = read_matrix(archive, study.report["rna"]["source_member"], protein=False)
            if report["sha256"] != keys[name]:
                raise ValueError("CPTAC RNA changed after paired QC")
            x = expression[study.patients].T
            totals = x.sum(1).to_numpy()
            if not np.isfinite(totals).all() or (totals <= 0).any():
                raise ValueError("Invalid CPTAC TPM source library")
            tokens[name], names = encode_immune(x, CANCER[catalog[name]], adapter, codes, batch_size)
            if axis is not None and not names.equals(axis):
                raise ValueError("COMPASS concept order changed across CPTAC studies")
            axis = names
            samples[name] = study.patients
            print(f"Frozen CPTAC COMPASS {name}: {len(x)}", flush=True)
    data = {"tokens": tokens, "samples": samples, "sources": keys, "provider": adapter.sha256,
            "axis": axis.tolist(), "excluded": excluded, "batch_size": batch_size}
    atomic_save(data, path)
    return data


def study_pool(root, raw):
    from data_pipeline.research import study_eligible

    return {n: s for n, s in study_eligible(root, raw).items() if s.patients}


if __name__ == "__main__":
    from pathlib import Path
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raw = args.root / "data/raw"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cptac_immune(args.root, raw, study_pool(args.root, raw), args.output)
