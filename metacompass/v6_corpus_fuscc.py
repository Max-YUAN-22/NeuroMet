"""Match primary FUSCC TNBC tumors between the released MS2 peaks and recount3 RNA."""

from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from data_pipeline.download import fetch, file_digest
from data_pipeline.metabolic_v3 import chemical_indexes, xref_terms

SHEET = "supplement.xlsx"
COUNTS = "sra.gene_sums.SRP157974.G026.gz"
LENGTHS = "human.gene_sums.G026.gtf.gz"
RUNS = "SRP157974_runs.tsv"
RECOUNT = "https://recount-opendata.s3.amazonaws.com/recount3/release/human"
FUSCC_FILES = {
    SHEET: ("https://media.springernature.com/full/springer-static/esm/art%3A10.1038%2Fs41422-022-00614-0/"
            "MediaObjects/41422_2022_614_MOESM12_ESM.xlsx",
            "a4165c115a90a92f2db51cfcdc806520a6117c4ec03fe0ece2db5d74cbd8c5b0"),
    COUNTS: (f"{RECOUNT}/data_sources/sra/gene_sums/74/SRP157974/{COUNTS}",
             "804cbda65727937214067639463c27774ce7917e1a304902ac622224c298af86"),
    LENGTHS: (f"{RECOUNT}/annotations/gene_sums/{LENGTHS}",
              "2d1bdff8d91e08f1291fd47850d9d61cfa6768cc3a4cb8516775a873b007d0f6"),
    RUNS: ("https://www.ebi.ac.uk/ena/portal/api/filereport?accession=SRP157974&result=read_run&"
           "fields=run_accession,sample_alias,library_name,library_strategy,sample_title,experiment_title"
           "&format=tsv&limit=0", "a19c8aad16a816269c7ff56408707e2c86909bb4afc10ebc6d6b218d32cc9d1a"),
}


def acquire(raw, download):
    for filename, (url, expected) in FUSCC_FILES.items():
        path = raw / filename
        if download and not path.is_file():
            fetch(url, path, timeout=240)
        if not path.is_file() or file_digest(path) != expected:
            raise ValueError(f"Missing or mismatched FUSCC file {path}")


def paired_runs(data):
    raw = data.root.parent / "v6/source/fuscc"
    runs = pd.read_csv(raw / RUNS, sep="\t")
    rna = runs.loc[runs.library_strategy.eq("RNA-Seq")].copy()
    rna["donor"] = rna.sample_alias.str.extract(r"^(FUSCCTNBC\d+)_ForRNAseq\.TumorTissue(?:\.2018|\.rep)?$")[0]
    rna = rna.dropna(subset=["donor"])
    # The authors' .rep spelling identifies distinct tumor donors in this deposit.
    # A new or corrected deposit with two runs per donor requires reconciliation.
    if rna.donor.duplicated().any() or rna.run_accession.duplicated().any():
        raise ValueError("FUSCC RNA run or tumor donor is non-unique")
    clinical = pd.read_excel(raw / SHEET, sheet_name="Table S5", skiprows=1,
                             usecols=["Project_ID", "RNA_Seqencing", "Metabolite"])
    paired = clinical.loc[clinical.RNA_Seqencing.eq("YES") & clinical.Metabolite.eq("YES"), "Project_ID"]
    rna = rna.loc[rna.donor.isin(paired)].sort_values("donor").reset_index(drop=True)
    if len(rna) != 258 or set(rna.donor) != set(paired):
        raise ValueError("Incomplete primary tumor RNA matches against the published pairing table")
    return rna[["donor", "run_accession", "sample_alias"]]


def fuscc_expression(data):
    """Log2(1 + length-normalized transcripts per million) by FUSCC-prefixed donor and Ensembl."""
    raw = data.root.parent / "v6/source/fuscc"
    rna = paired_runs(data)
    annotations = pd.read_csv(raw / LENGTHS, sep="\t", comment="#", header=None,
                              usecols=[5, 8], names=["exonic_bp", "attributes"])
    annotations.index = annotations.attributes.str.extract(r'gene_id "([^"]+)"', expand=False)
    counts = pd.read_csv(raw / COUNTS, sep="\t", comment="#", index_col="gene_id",
                         usecols=["gene_id", *rna.run_accession])
    lengths = annotations.exonic_bp.reindex(counts.index)
    if not lengths.index.is_unique or not np.all(lengths.to_numpy() > 0):
        raise ValueError("Gene coverage and GENCODE v26 non-overlapping exonic lengths differ")
    density = counts.loc[:, rna.run_accession].to_numpy(dtype=np.float64) / lengths.to_numpy()[:, None]
    totals = density.sum(axis=0)
    if not np.isfinite(totals).all() or (totals <= 0).any():
        raise ValueError("Empty or nonfinite FUSCC RNA library")
    matrix = np.log2(1.0 + density * (1e6 / totals)).T.astype(np.float32)
    return pd.DataFrame(matrix, index="FUSCC:" + rna.donor, columns=counts.index)


def identify(data, ann, named_keys):
    _, _, xrefs = chemical_indexes(data.network)
    parent_to_keys, key_to_parents = defaultdict(set), defaultdict(set)
    for row in data.targets.values():
        if row["gem_parent"]:
            parent_to_keys[row["gem_parent"]].add(row["identity_key"])
            key_to_parents[row["identity_key"]].add(row["gem_parent"])
    result = []
    for (_, row), name_key in zip(ann.iterrows(), named_keys, strict=True):
        supports = []
        for kind, col in [("metKEGGID", "KEGG ID"), ("metHMDBID", "HMDB ID"), ("metChEBIID", "ChEBI ID")]:
            text = str(row[col])
            if kind == "metChEBIID" and pd.notna(row[col]):
                text = "CHEBI:" + text.removesuffix(".0")
            candidates = set().union(*(xrefs.get((kind, value), set()) for value in xref_terms(text, kind)))
            if candidates:
                supports.append(candidates)
        exact = "" if name_key.startswith("fuscc-local:") else name_key
        parent = set.intersection(*supports) if supports else set()
        key, status = "", "cohort_local"
        if supports and len(parent) != 1:
            status = "ambiguous_or_conflicting_identifiers"
        elif parent:
            matches = parent_to_keys.get(next(iter(parent)), set())
            if exact and key_to_parents.get(exact) and key_to_parents[exact] != parent:
                status = "name_identifier_conflict"
            elif len(matches) == 1 and (not exact or exact in matches):
                key, status = next(iter(matches)), "unique_identifier_bridge"
            elif exact and not matches:
                key, status = exact, "exact_unique_alias"
        elif exact:
            key, status = exact, "exact_unique_alias"
        result.append([key, status])
    # Keep distinct peaks after collisions; no arbitrary selection by variance or outcome.
    counts = Counter(key for key, _ in result if key)
    for idx, (key, status) in enumerate(result):
        if key and counts[key] > 1:
            result[idx] = ["", "multiple_peaks_same_identity"]
    return result


def prepare(data, report, download=False):
    import json
    from metacompass.v5_data import rank_targets
    from metacompass.v6_corpus import align_ensembl, align_targets, check_donors, write_archive

    cache = data.root.parent / "v6"
    raw = cache / "source/fuscc"
    acquire(raw, download)
    pairs = paired_runs(data)
    overlaps = check_donors(data, pairs.donor.tolist() + pairs.sample_alias.tolist() + pairs.run_accession.tolist())
    rna = fuscc_expression(data)
    x = align_ensembl(rna, data.axis)
    value = pd.read_excel(raw / SHEET, sheet_name="Table S1", skiprows=1)
    ann = pd.read_excel(raw / SHEET, sheet_name="Table S3", skiprows=1)
    if not value.Peak.is_unique or list(value.Peak) != list(ann["Peak no."]):
        raise ValueError("FUSCC peak metadata differ from polar assay rows")
    features = value.Name.astype(str).tolist()
    if not np.array_equal(value.Name, ann.iloc[:, 2]):
        raise ValueError("FUSCC assay and annotation names differ")
    keys = align_targets(features, data, "fuscc")
    matches = identify(data, ann, keys)
    keys = [key or f"fuscc-local:{peak}" for (key, status), peak in zip(matches, value.Peak, strict=True)]
    samples = [donor + "_T" for donor in pairs.donor]
    block = value.loc[:, samples].to_numpy(dtype=np.float32).T
    if (np.isinf(block)).any():
        raise ValueError("Infinite FUSCC intensities")
    lineage = np.repeat("TNBC", len(pairs))
    y = rank_targets(block, lineage)
    folder = cache / "processed"
    folder.mkdir(parents=True, exist_ok=True)
    archive = folder / "fuscc.local.npz"
    write_archive(archive, x=x, y=y, sample_ids=rna.index.to_numpy(dtype=str), lineage=lineage,
                  target_keys=np.asarray(keys), target_features=np.asarray(features))
    summary = {"source": "FUSCC", "files_sha256": {n: v[1] for n, v in FUSCC_FILES.items()},
               "axis_sha256": data.corpus_hashes["rna_axis"], "data_sha256": file_digest(archive),
               "metabolomics_tumor_donors": sum(str(c).endswith("_T") for c in value.columns),
               "tumor_paired_donors": len(pairs), "all_tumor_and_normal_RNA_runs": 448,
               "gene_expression_unit": "log2(1 + TPM from exonic coverage / GENCODE v26 exonic bp)",
               "full_rna_source_features": rna.shape[1], "axis_genes": x.shape[1],
               "genes_with_observations": int(np.isfinite(x).any(0).sum()),
               "assay": "log2 relative LC-MS/MS polar metabolite peak area, author processed",
               "assay_features": len(keys), "shared_identifiers": sum(not k.startswith("fuscc-local:") for k in keys),
               "identification_counts": dict(Counter(status for _, status in matches)),
               "targets_metadata_class": ann.iloc[:, 12].value_counts().to_dict(),
               "source_detection_mask_available": False,
               "upstream_imputation": "half per-peak minimum for missing intensities before TIC normalization and QC LOESS",
               "label_nan_fraction_as_released": float(np.isnan(block).mean()),
               "label_zero_fraction_as_released": float((block == 0).mean()), "overlap_checks": overlaps,
               "gt_ex_accession_matches": sum(d.startswith("GTEX-") for d in pairs.donor)}
    (folder / "fuscc.json").write_text(json.dumps(summary, indent=2) + "\n")
    report.mkdir(parents=True, exist_ok=True)
    (report / "corpus_fuscc.json").write_text(json.dumps(summary, indent=2) + "\n")
    pairs.assign(metabolomics_column=samples, role="training").to_csv(report / "corpus_fuscc_samples.csv", index=False)
    features_df = ann[["Peak no.", "HMDB ID", "ChEBI ID", "KEGG ID", "PubChem ID"]].copy()
    features_df["source_name"] = features
    features_df["target_key"] = keys
    features_df["resolution"] = [s for _, s in matches]
    features_df["source_reported_nonmissing"] = np.isfinite(block).sum(axis=0)
    features_df.to_csv(report / "corpus_fuscc_targets.csv", index=False)
    return summary
