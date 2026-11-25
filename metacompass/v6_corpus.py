"""Acquire and align additional measured RNA–metabolomics pairs for v6 development."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from data_pipeline.download import fetch, file_digest
from metacompass.v5_data import Cohort, V5Data, rank_targets


REVISION = "ba55996cb51a8bc4fbe9374633e9cb3223c6ea8c"
BASE = f"https://raw.githubusercontent.com/gmiaslab/TemporalMultiomicsDiabetes/{REVISION}"
RNA = "Transcriptomics_VST_excl_3participants.csv"
MET = "Metabolomics.csv"
VISITS = "VisitSchedules.csv"
IPOP_FILES = {
    RNA: "d75a2b28703df89e411579869e4ca7f2f43e104b09f6af8e0828cecdc849a959",
    MET: "02706aacb0a1ddd604d688e9b15258c46978c6e6708a7d66648ff45a7f6cc8d0",
    VISITS: "b730e60131c41003979908da1b4a1c0d830145ae9acca55d658d66891cd9d985",
    "LICENSE": "324589aab06fa8c3409412a0619faf11f192f7dc0fae868bcaed14cb54a763de",
}


def acquire_ipop(raw, download):
    for name, expected in IPOP_FILES.items():
        path = raw / name
        if download and not path.is_file():
            url = f"{BASE}/{name}" if name == "LICENSE" else f"{BASE}/data/{name}"
            fetch(url, path, timeout=180)
        if not path.is_file() or file_digest(path) != expected:
            raise ValueError(f"Missing or mismatched source file {path}")


def check_donors(data, donors):
    """Compare literal donor/sample aliases across releases, including protected metadata."""
    sources = {
        "legacy_pretraining": data.corpus / "rna_split.local.csv",
        "UnitedMet": data.processed / "sample_registry.local.csv",
        "CCLE": data.extensions / "ccle/sample_registry.local.csv",
    }
    sources.update({p.parent.name: p for p in sorted(data.camp_root.glob("*/sample_registry.local.csv"))})
    columns = {"case", "sample_id", "RNAID", "MetabID", "CommonID", "ITHID", "Identifier",
               "depmap_id", "ccle_id", "patient_link"}
    tested = set(str(v).strip().upper() for v in donors)
    audit = {}
    for name, path in sources.items():
        frame = pd.read_csv(path, dtype=str, usecols=lambda col: col in columns)
        observed = {str(v).strip().upper() for v in frame.to_numpy().flat if pd.notna(v)}
        overlap = tested & observed
        audit[name] = {"distinct_reference_aliases": len(observed), "exact_alias_overlap": len(overlap)}
        if overlap:
            raise ValueError(f"Unresolved donor alias collision with {name}: {sorted(overlap)}")
    return audit


def align_targets(features, data, source):
    """Merge one-to-one exact, unambiguous aliases only; keep unresolved assay features local."""
    aliases = defaultdict(set)
    for item in data.targets.values():
        for alias in item["aliases"]:
            aliases[" ".join(alias.casefold().split())].add(item["identity_key"])
    candidates = []
    for feature in features:
        matched = aliases.get(" ".join(feature.casefold().split()), set())
        candidate = next(iter(matched)) if len(matched) == 1 else ""
        if "|" in feature or candidate.startswith("camp-local:"):
            candidate = ""
        candidates.append(candidate)
    counts = Counter(candidates)
    return [key if key and counts[key] == 1 else f"{source}-local:{feature}"
            for feature, key in zip(features, candidates, strict=True)]


def align_ensembl(rna, axis):
    columns = [str(gene).split(".")[0] if "_PAR_" not in gene else "" for gene in rna.columns]
    counts = Counter(columns)
    valid = [bool(gene) and counts[gene] == 1 for gene in columns]
    frame = rna.loc[:, valid].copy()
    frame.columns = [gene for gene, keep in zip(columns, valid, strict=True) if keep]
    ensembl = [axis["ensembl"][gene].split(".")[0] for gene in axis["genes"]]
    return frame.reindex(columns=ensembl).to_numpy(dtype=np.float32)


def write_archive(path, **arrays):
    with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as stream:
        tmp = Path(stream.name)
    try:
        np.savez_compressed(tmp, **arrays)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def cache_paths(data):
    return data.root.parent / "v6"


def prepare_ipop(data, report, download=False):
    cache = cache_paths(data)
    raw = cache / "source/ipop"
    acquire_ipop(raw, download)
    rna = pd.read_csv(raw / RNA, index_col=0)
    metabolites = pd.read_csv(raw / MET, index_col=0)
    schedule = pd.read_csv(raw / VISITS)
    baseline = schedule.loc[schedule.Event.eq("Exercise") & schedule.Event_Note1.eq("Baseline")]
    if rna.index.has_duplicates or metabolites.index.has_duplicates or baseline.SubjectID.duplicated().any():
        raise ValueError("Duplicate RNA, metabolite visit or exercise baseline donor")
    matched = rna.index.intersection(metabolites.index)
    # Two visit IDs in the schedule differ from the matrix spelling. SubjectID and
    # the exercise time suffix cross-reference those visits without positional joins.
    visits = sorted(set(matched) & set(baseline.SubjectID + "-E11"))
    donors = [visit.removesuffix("-E11") for visit in visits]
    if len(visits) != 33 or len(donors) != len(set(donors)):
        raise ValueError("The pinned exercise baseline donor population has changed")
    overlaps = check_donors(data, donors + visits)
    x = align_ensembl(rna.loc[visits], data.axis)
    block = metabolites.loc[visits]
    keys = align_targets(block.columns, data, "ipop")
    lineage = np.repeat("PBMC_plasma", len(visits))
    y = rank_targets(block.to_numpy(dtype=np.float32), lineage)
    output = cache / "processed"
    output.mkdir(parents=True, exist_ok=True)
    archive = output / "ipop.local.npz"
    write_archive(archive, x=x, y=y, sample_ids=np.asarray(["IPOP:" + s for s in visits]),
                  target_keys=np.asarray(keys), target_features=block.columns.to_numpy(dtype=str),
                  lineage=lineage)
    metadata = {"source": "IPOP", "revision": REVISION, "files_sha256": IPOP_FILES,
                "axis_sha256": data.corpus_hashes["rna_axis"], "data_sha256": file_digest(archive),
                "all_rna_visits": len(rna), "all_metabolomics_visits": len(metabolites),
                "paired_visits": len(matched), "paired_donors": len({v.split("-")[0] for v in matched}),
                "baseline_pairs": len(visits), "rna_source_features": rna.shape[1],
                "axis_genes": x.shape[1], "genes_with_observations": int(np.isfinite(x).any(0).sum()),
                "assay_features": len(keys), "shared_identifiers": sum(not k.startswith("ipop-local:") for k in keys),
                "source_detection_mask_available": False,
                "upstream_imputation": "source RNA uses kNN imputation; plasma LC-MS uses low-intensity random draws",
                "baseline_assay_nan_fraction_as_released": float(np.isnan(y).mean()),
                "baseline_assay_zero_fraction_as_released": float((block == 0).to_numpy().mean()),
                "overlap_checks": overlaps, "gt_ex_accession_matches": sum(d.startswith("GTEX-") for d in donors)}
    (output / "ipop.json").write_text(json.dumps(metadata, indent=2) + "\n")
    report.mkdir(parents=True, exist_ok=True)
    (report / "corpus_ipop.json").write_text(json.dumps(metadata, indent=2) + "\n")
    pd.DataFrame({"donor": donors, "paired_visit": visits, "time": "pre-exercise", "role": "training"}).to_csv(
        report / "corpus_ipop_samples.csv", index=False)
    pd.DataFrame({"feature": block.columns, "target_key": keys,
                  "source_reported_nonmissing": block.notna().sum().to_numpy()}).to_csv(
        report / "corpus_ipop_targets.csv", index=False)
    return metadata


def _load(data, name):
    folder = cache_paths(data) / "processed"
    receipt = json.loads((folder / f"{name}.json").read_text())
    archive = folder / f"{name}.local.npz"
    if receipt["axis_sha256"] != data.corpus_hashes["rna_axis"] or file_digest(archive) != receipt["data_sha256"]:
        raise ValueError("v6 extra cohort axis or file digest differs from preparation")
    with np.load(archive, allow_pickle=False) as arrays:
        cohort = Cohort(name=receipt["source"], source=receipt["source"], sample_ids=arrays["sample_ids"], lineage=arrays["lineage"],
                        x=arrays["x"], y=arrays["y"], target_keys=tuple(arrays["target_keys"].tolist()),
                        target_features=tuple(arrays["target_features"].tolist()),
                        input_sha256={"array": receipt["data_sha256"], "axis": receipt["axis_sha256"],
                                      **receipt["files_sha256"]})
    return cohort


def load_extra(data):
    """Read both verified donor-isolated paired cohorts."""
    return [_load(data, name) for name in ("ipop", "fuscc")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/v3"))
    parser.add_argument("--report", type=Path, default=Path("docs/metabolic-v6-results"))
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    data = V5Data(args.data)
    print(json.dumps(prepare_ipop(data, args.report, args.download), indent=2))
    from metacompass.v6_corpus_fuscc import prepare
    print(json.dumps(prepare(data, args.report, args.download), indent=2))
    cohorts = load_extra(data)
    genes = data.axis["genes"]
    registry = pd.DataFrame({"axis_column": np.arange(len(genes)), "symbol": genes,
                             "ensembl": [data.axis["ensembl"][gene] for gene in genes]})
    for cohort in cohorts:
        registry[cohort.name.lower() + "_observed_rows_as_released"] = np.isfinite(cohort.x).sum(0)
    registry.to_csv(args.report / "corpus_gene_registry.csv", index=False)


if __name__ == "__main__":
    main()
