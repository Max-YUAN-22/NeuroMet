"""Build the donor-isolated GTEx and inherited TCGA/CPTAC pathway pretraining corpus."""
import argparse
import gzip
import hashlib
import json
import re
import shutil
from collections import Counter
from pathlib import Path
from xml.etree.ElementTree import iterparse

import numpy as np
import pandas as pd

from data_pipeline.download import file_digest
from data_pipeline.metabolic_v3 import json_file
from metacompass.v6_pretrain import TRANSFORM, transform


GTEX_TPM = "https://storage.googleapis.com/adult-gtex/bulk-gex/v8/rna-seq/GTEx_Analysis_2017-06-05_v8_RNASeQCv1.1.9_gene_tpm.gct.gz"
GTEX_SAMPLES = "https://storage.googleapis.com/adult-gtex/annotations/v8/metadata-files/GTEx_Analysis_v8_Annotations_SampleAttributesDS.txt"
GTEX_MD5 = "ff6aade0ef5b55e38af9fef98bad760b"
GTEX_DONOR = re.compile(r"\bGTEX-[A-Z0-9]+", re.I)
GROUP = "{http://www.sbml.org/sbml/level3/version1/groups/version1}"


def enzymes(rule):
    if not rule:
        return set()
    if "gene" in rule:
        return {rule["gene"]}
    return set().union(*(enzymes(child) for child in next(iter(rule.values()))))


def subsystems(xml, network, axis):
    reactions = json.loads(network.read_text())["reactions"]
    ids = {axis["ensembl"][symbol]: i for i, symbol in enumerate(axis["genes"])}
    groups = {}
    current = None
    for event, element in iterparse(xml, events=("start", "end")):
        if event == "start" and element.tag == GROUP + "group":
            current = element.attrib[GROUP + "name"]
            groups[current] = set()
        elif event == "end":
            if element.tag == GROUP + "member" and current is not None:
                reaction = element.attrib[GROUP + "idRef"].removeprefix("R_")
                for gene in enzymes(reactions[reaction]["gpr"]):
                    if gene in ids:
                        groups[current].add(ids[gene])
            if element.tag == GROUP + "group":
                current = None
            element.clear()
    # Omit very small sets and subsystems covering over 500 genes.
    selected = {}
    seen = set()
    for name, values in sorted(groups.items()):
        members = tuple(sorted(values))
        if 5 <= len(members) <= 500 and members not in seen:
            selected[name] = members
            seen.add(members)
    mask = np.zeros((len(selected), len(ids)), dtype=bool)
    for i, members in enumerate(selected.values()):
        mask[i, list(members)] = True
    if not mask.any():
        raise ValueError("Human-GEM has no supported gene subsystems")
    return selected, mask


def gtex_matrix(source, metadata, axis, forbidden):
    with source.open("rb") as file:
        if hashlib.file_digest(file, "md5").hexdigest() != GTEX_MD5:
            raise ValueError("Official GTEx object checksum mismatch")
    positions = {ens: i for i, gene in enumerate(axis["genes"]) if (ens := axis["ensembl"][gene])}
    found = Counter()
    with gzip.open(source, "rb") as handle:
        if handle.readline().strip() != b"#1.2":
            raise ValueError("Expected a GCT 1.2 expression matrix")
        genes, cols = map(int, handle.readline().split())
        identifiers = handle.readline().decode().rstrip().split("\t")[2:]
        meta = pd.read_csv(metadata, sep="\t", usecols=["SAMPID", "SMTSD", "SMRIN"])
        meta = meta.set_index("SAMPID", verify_integrity=True).loc[identifiers].reset_index()
        if len(meta) != cols or not meta.SAMPID.is_unique or meta.SMTSD.isna().any():
            raise ValueError("GTEx sample annotation mismatch")
        meta["column"] = np.arange(len(meta))
        meta["donor"] = meta.SAMPID.str.extract(r"^(GTEX-[A-Z0-9]+)-", expand=False)
        if meta.donor.isna().any():
            raise ValueError("Unrecognized GTEx subject format")
        overlap = set(meta.donor) & forbidden
        primary = meta[~meta.SMTSD.str.startswith("Cells - ") & ~meta.donor.isin(overlap)]
        keep = (primary.sort_values(["SMRIN", "SAMPID"], ascending=[False, True])
                .drop_duplicates(["donor", "SMTSD"]).sort_values("column").reset_index(drop=True))
        take = keep.column.to_numpy()
        x = np.full((len(keep), len(axis["genes"])), np.nan, dtype=np.float32)
        count_rows = 0
        for count_rows, line in enumerate(handle, 1):
            key = line.split(b"\t", 1)[0].decode().split(".")[0]
            if key not in positions:
                continue
            found[key] += 1
            if found[key] > 1:
                x[:, positions[key]] = np.nan
                continue
            values = np.fromstring(line.split(b"\t", 2)[2].decode(), dtype=np.float32, sep="\t")
            if len(values) != cols or not np.isfinite(values).all() or values.min() < 0:
                raise ValueError(f"Invalid GTEx TPM row for {key}")
            x[:, positions[key]] = np.log2(1 + values[take])
        if count_rows != genes:
            raise ValueError("Incomplete GTEx expression matrix")
    keep["subset"] = keep.donor.map(lambda s: "validation" if int(hashlib.sha256(
        f"metacompass-v6/{s}".encode()).hexdigest()[:16], 16) % 10 == 0 else "train")
    manifest = keep.rename(columns={"SAMPID": "sample", "SMTSD": "study"})
    manifest["source"] = "GTEx"
    report = dict(source_rows=count_rows, source_samples=cols, source_donors=meta.donor.nunique(),
                  cell_culture_exclusions=int(meta.SMTSD.str.startswith("Cells - ").sum()),
                  excluded_known_donors=sorted(overlap), duplicate_donor_tissues_excluded=len(primary) - len(keep),
                  primary_tissues=keep.SMTSD.nunique(), donors=keep.donor.nunique(),
                  gene_matches=sum(v == 1 for v in found.values()), ambiguous_genes=sum(v > 1 for v in found.values()))
    return x, manifest, report


def build(args):
    args.output.mkdir(parents=True, exist_ok=False)
    axis_file = args.inherited / "rna_axis.json"
    axis = json.loads(axis_file.read_text())
    inherited = pd.read_csv(args.inherited / "rna_split.local.csv", dtype=str)
    forbidden = set()
    sample_paths = [args.inherited / "rna_split.local.csv", args.data / "processed/sample_registry.local.csv",
                    *sorted((args.data / "converted_extensions").glob("*/sample_registry.local.csv")),
                    *sorted((args.data / "converted_extensions/camp_atlas").glob("*/sample_registry.local.csv"))]
    for path in sample_paths:
        forbidden.update(s.upper() for s in GTEX_DONOR.findall(path.read_text()))
    source = args.gtex / "gene_tpm.gct.gz"
    metadata = args.gtex / "sample_attributes.tsv"
    gx, gmeta, g_report = gtex_matrix(source, metadata, axis, forbidden)
    with np.load(args.inherited / "corpus.local.npz") as archive:
        first = np.log2(1 + archive["rna"])
        if not np.array_equal(np.flatnonzero(inherited.subset == "train"), archive["fit"]):
            raise ValueError("Inherited RNA fit manifest mismatch")
        if not np.array_equal(np.flatnonzero(inherited.subset == "validation"), archive["val"]):
            raise ValueError("Inherited RNA validation manifest mismatch")
    inherited = inherited.rename(columns={"case": "donor"}).assign(source="TCGA_CPTAC")
    inherited["sample"] = inherited.donor
    split = pd.concat([inherited, gmeta], ignore_index=True)[["sample", "donor", "study", "source", "subset"]]
    if not split["sample"].is_unique or set(split.loc[split.subset == "train", "donor"]) & set(
            split.loc[split.subset == "validation", "donor"]):
        raise ValueError("Duplicate samples or donors crossing the validation split")
    normalized, observed = transform(np.concatenate([first, gx]))
    if (observed.mean(1) < 0.75).any():
        raise ValueError("Insufficient coverage of gene registry")
    network = args.data / "processed/network_registry.json"
    xml = args.data / "source/human-gem/Human-GEM.xml"
    sets, membership = subsystems(xml, network, axis)
    shutil.copyfile(axis_file, args.output / "axis.json")
    np.save(args.output / "x.npy", normalized)
    np.save(args.output / "seen.npy", observed)
    np.save(args.output / "membership.npy", membership)
    split.to_csv(args.output / "split.local.tsv", sep="\t", index=False)
    json_file(args.output / "subsystems.json", {k: [axis["genes"][i] for i in members] for k, members in sets.items()})
    grouped = split.groupby(["source", "subset"])
    summary = dict(
        transform=TRANSFORM, gtex=g_report, gtex_urls=[GTEX_TPM, GTEX_SAMPLES],
        source_sha256={str(p): file_digest(p) for p in [source, metadata, xml, network,
                       args.inherited / "corpus.local.npz", axis_file, *sample_paths]},
        samples_by_group={str(k): int(v) for k,v in grouped.size().items()},
        donors_by_group={str(k): int(v) for k,v in grouped.donor.nunique().items()},
        observed_by_source={name: float(observed[idx].mean()) for name, idx in split.groupby("source").indices.items()},
        tissue_counts={str(k): int(v) for k,v in split.groupby(["source", "study", "subset"]).size().items()},
        subsystem_count=len(sets), distinct_subsystem_genes=int(membership.any(0).sum()),
        prepared_sha256={p.name: file_digest(p) for p in sorted(args.output.iterdir()) if p.is_file()},
    )
    json_file(args.output / "pretrain_corpus.json", summary)
    print(json.dumps({key: summary[key] for key in ("gtex", "samples_by_group", "donors_by_group",
                                                     "subsystem_count", "distinct_subsystem_genes")}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/v3"))
    parser.add_argument("--gtex", type=Path, default=Path("data/v6/gtex"))
    parser.add_argument("--inherited", type=Path, default=Path("artifacts/metabolic-v3-training/corpus"))
    parser.add_argument("--output", type=Path, default=Path("data/v6/pretrain"))
    build(parser.parse_args())
