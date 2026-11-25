"""Join public CMUH RNA and lipidomics specimen metadata before outcome access."""

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from data_pipeline.download import file_digest


CROSSWALK_SHA256 = "764661e1ff1f7ffa45c5b5fbfdca5f6058f55530c79bc56b49fbf30e1fb37e34"
RNA_SOURCES = {
    "TP": ("tumor-tpm.tsv.gz", "GSE242315", "Tumour", "hepatocellular carcinoma tissue"),
    "NT": ("normal-tpm.tsv.gz", "GSE339353", "Non-tumour", "adjacent normal liver tissue"),
}


def rna_headers(path):
    with gzip.open(path, "rt", newline="") as stream:
        gene, *libraries = next(csv.reader(stream, delimiter="\t"))
    if gene != "Gene_ID" or not libraries:
        raise ValueError("Unexpected GEO TPM header")
    lookup = {}
    for column in libraries:
        match = re.fullmatch(r"(NO\d+)_S\d+", column)
        if not match or match[1] in lookup:
            raise ValueError("Unexpected or repeated GEO library")
        lookup[match[1]] = column
    return lookup


def geo_samples(path, series, tissue):
    with gzip.open(path, "rt") as stream:
        lines = stream.read().splitlines()
    if lines.count(f"^SERIES = {series}") != 1:
        raise ValueError(f"Expected GEO series {series}")
    status, = [line.removeprefix("!Series_status = ") for line in lines if line.startswith("!Series_status = ")]
    samples = {}
    for block in "\n".join(lines).split("\n^SAMPLE = ")[1:]:
        accession, *details = block.splitlines()
        title, = [line.removeprefix("!Sample_title = ") for line in details if line.startswith("!Sample_title = ")]
        if accession in samples or f"!Sample_characteristics_ch1 = tissue: {tissue}" not in details:
            raise ValueError(f"Unexpected sample or tissue in GEO series {series}")
        samples[accession] = title
    return samples, status


def audit(inputs, rna_out=None):
    crosswalk = inputs / "sample_crosswalk_public.csv"
    factors = inputs / "workbench-factors.txt"
    if file_digest(crosswalk) != CROSSWALK_SHA256:
        raise ValueError("CMUH crosswalk differs from the Zenodo release manifest")
    with crosswalk.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    keys = [(row["anonymized_patient_id"], row["tissue_type"]) for row in rows]
    if len(set(keys)) != len(keys) or any(not donor or tissue not in RNA_SOURCES for donor, tissue in keys):
        raise ValueError("CMUH crosswalk must contain unique patient and tissue keys")

    reference = list(json.loads(factors.read_text()).values())
    wb = {row["mb_sample_id"]: row for row in reference}
    lipid = [row for row in rows if row["has_lipidomics"] == "Y"]
    if (len(reference) != len(wb) or len(lipid) != len(wb)
            or {row["lipidomics_mb_sample_id"] for row in lipid} != set(wb)):
        raise ValueError("Metabolomics Workbench sample accessions differ from the author crosswalk")
    for row in lipid:
        meta = wb[row["lipidomics_mb_sample_id"]]
        tissue = RNA_SOURCES[row["tissue_type"]][2]
        if (meta["study_id"] != "ST005107" or meta["local_sample_id"] != row["lipidomics_matrix_column"]
                or f"Tissue:{tissue}" not in meta["factors"].split(" | ")):
            raise ValueError("Metabolomics Workbench sample or tissue differs from the author crosswalk")

    frozen = [row for row in rows if row["has_lipidomics"] == row["has_transcriptome"] == "Y"]
    genes, rna_blocks, matched = None, [], []
    source_files, geo_status = [crosswalk, factors], {}
    for tissue, (file, series, _, geo_tissue) in RNA_SOURCES.items():
        path = inputs / file
        soft = inputs / f"{series}.soft.gz"
        source_files.extend((path, soft))
        lookup = rna_headers(path)
        geo, geo_status[series] = geo_samples(soft, series, geo_tissue)
        expected = [row for row in rows if row["tissue_type"] == tissue and row["has_transcriptome"] == "Y"]
        crosswalk_libraries = {row["transcriptome_gsm"]: lookup.get(row["rnaseq_internal_no"]) for row in expected}
        if (len(expected) != len(lookup) or len(expected) != len(crosswalk_libraries)
                or crosswalk_libraries != geo or set(geo.values()) != set(lookup.values())
                or any(row["transcriptome_series"] != series for row in expected)):
            raise ValueError(f"GEO libraries differ from the author crosswalk for {series}")
        if rna_out is not None:
            members = [row for row in frozen if row["tissue_type"] == tissue]
            columns = [lookup[row["rnaseq_internal_no"]] for row in members]
            table = pd.read_csv(path, sep="\t", index_col="Gene_ID", usecols=["Gene_ID", *columns])
            table.index = table.index.str.replace(r"\.\d+$", "", regex=True)
            if not table.index.is_unique or not table.index.str.fullmatch(r"ENSG\d+").all():
                raise ValueError("GEO TPM Ensembl IDs must be unique and unambiguous")
            genes = table.index if genes is None else genes.intersection(table.index)
            rna_blocks.append(table[columns])
            matched.extend(members)

    paired = defaultdict(set)
    for row in frozen:
        paired[row["anonymized_patient_id"]].add(row["tissue_type"])
    result = {"crosswalk_specimens": len(rows), "workbench_specimens": len(lipid),
              "matched_specimens": len(frozen), "matched_donors": len(paired),
              "matched_both_tissues_donors": sum(len(tissues) == 2 for tissues in paired.values()),
              "matched_specimens_by_tissue": dict(Counter(row["tissue_type"] for row in frozen)),
              "assay_values_accessed": False, "geo_release_status": geo_status,
              "input_sha256": {p.name: file_digest(p) for p in source_files}}
    if rna_out is not None:
        values = np.concatenate([table.loc[genes].to_numpy(dtype=np.float32).T for table in rna_blocks])
        if not len(genes) or not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError("Expected finite, nonnegative TPM measurements")
        np.savez_compressed(rna_out, x=values, gene=genes.to_numpy(dtype=str), **{
            key: np.array([row[key] for row in matched]) for key in
            ("anonymized_patient_id", "tissue_type", "transcriptome_gsm", "lipidomics_mb_sample_id")})
        result.update(rna_shape=list(values.shape), rna_sha256=file_digest(rna_out))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rna-out", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--frozen-out", type=Path)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.rna_out is not None and args.rna_out.suffix != ".npz":
        parser.error("RNA output must end in .npz")
    if (args.weights is None) != (args.frozen_out is None):
        parser.error("Supply both --weights and --frozen-out for frozen encoding")
    if args.frozen_out is not None and (args.rna_out is None or args.frozen_out.suffix != ".npy"
                                       or args.frozen_out.exists()):
        parser.error("Frozen encoding requires --rna-out and a new .npy path")
    report = audit(args.inputs, args.rna_out)
    if args.frozen_out is not None:
        import torch
        from metacompass.metabolic_bulkformer_cache import pooled_features

        torch.set_num_threads(6)
        with np.load(args.rna_out, allow_pickle=False) as rna:
            values, encoder = pooled_features(np.log2(rna["x"] + 1), rna["gene"], args.weights, args.device, 1)
        np.save(args.frozen_out, values, allow_pickle=False)
        report["frozen_features"] = {**encoder, "shape": list(values.shape),
                                     "sha256": file_digest(args.frozen_out)}
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
