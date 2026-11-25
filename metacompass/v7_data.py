"""Development-only RNA/assay inputs with explicit units and functional joins."""
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
import pandas as pd

from data_pipeline.download import file_digest
from data_pipeline.stage_b import load_studies, read_matrix
from metacompass.v5_data import V5Data
from metacompass.v5_experiment import _support
from metacompass.v6_corpus_fuscc import fuscc_expression
from metacompass.v6_experiment import aligned, cohorts
from metacompass.v7_bulk import TPM_UNITS


DEP_CRF_MD5 = "d10d73692672380b3792231549e97d5a"
DEP_RNA_MD5 = "f00c434db50d811544ac4d047003979f"
DEP_MODEL_MD5 = "e5b60d1ce7636542d93f45494019eded"
PROTEIN_DEV = ("PDC000125",)
PILOT_COVERAGE_FLOOR = .85
ENTREZ = re.compile(r"(.+)\s+\((\d+)\)$")
ENSEMBL = re.compile(r"ENSG\d+(?:\.\d+)?$", re.I)


@dataclass
class ExpressionPanel:
    name: str
    unit: str
    matrix: pd.DataFrame
    source_files: tuple[str, ...]


def unique_map(keys, values):
    frame = pd.DataFrame({"key": keys, "value": values}).dropna().drop_duplicates()
    valid = frame.loc[~frame.key.duplicated(keep=False)]
    return dict(zip(valid.key, valid.value, strict=True))


def gene_catalog(root):
    """Augment COMPASS's restricted panel with versioned GENCODE v26 IDs."""
    root = Path(root)
    compass = pd.read_csv(root / "data/raw/compass_gene_map.csv", dtype=str)
    path = root / "data/v6/source/fuscc/human.gene_sums.G026.gtf.gz"
    attributes = pd.read_csv(path, sep="\t", comment="#", header=None, usecols=[8])[8]
    gencode = pd.DataFrame({
        "gene_name": attributes.str.extract(r'gene_name "([^"]+)"', expand=False),
        "ensid": attributes.str.extract(r'gene_id "(ENSG[0-9]+)', expand=False),
    }).dropna()
    return pd.concat((compass[["gene_name", "ensid", "entrezgene"]], gencode), ignore_index=True)


def source_gene_ids(features, catalog, direct=None):
    """Resolve exact Ensembl, unique Entrez or unique approved symbol. Drop conflicts."""
    entrez = unique_map(catalog.entrezgene, catalog.ensid)
    symbol = unique_map(catalog.gene_name.str.upper(), catalog.ensid)
    direct = direct or {}
    identified = []
    for feature in features:
        name = str(feature).strip()
        if ENSEMBL.fullmatch(name):
            identified.append(name.split(".")[0].upper())
            continue
        match = ENTREZ.fullmatch(name)
        sym = match[1] if match else name
        candidates = {symbol.get(sym.upper()), direct.get(name),
                      entrez.get(match[2]) if match else None} - {None, ""}
        identified.append(next(iter(candidates)) if len(candidates) == 1 else None)
    return identified


def align(frame, axis):
    if not frame.index.is_unique:
        raise ValueError("Expression subject is not unique")
    keep = frame.columns.notna() & ~frame.columns.duplicated(keep=False)
    return frame.loc[:, keep].reindex(columns=axis).to_numpy(np.float32)


def read_aligned_csv(path, catalog, axis, identifiers=None):
    with Path(path).open(newline="") as file:
        header = next(csv.reader(file))
    axis_set = set(axis)
    mapped = source_gene_ids(header[1:], catalog)
    count = pd.Series(mapped).value_counts()
    columns = {h: g for h, g in zip(header[1:], mapped, strict=True)
               if g in axis_set and count.get(g, 0) == 1}
    if not columns:
        raise ValueError(f"No compatible gene columns in {path}")
    identifier_column = header[0] or "Unnamed: 0"
    dtype = {identifier_column: str, **dict.fromkeys(columns, np.float32)}
    chunks = pd.read_csv(path, usecols=[identifier_column, *columns], index_col=identifier_column,
                         dtype=dtype, chunksize=128)
    parts = [chunk if identifiers is None else chunk.loc[chunk.index.isin(identifiers)] for chunk in chunks]
    table = pd.concat(parts).rename(columns=columns)
    if not table.index.is_unique:
        raise ValueError(f"Non-unique specimen ID in {path}")
    return table


def expression_panels(data, cohort_rows, axis, catalog, dep_rna=None):
    panels = {}
    for cohort in cohort_rows:
        name = cohort.name
        direct = {}
        if name == "CCLE":
            folder = data.root / "source/ccle"
            unit = "log2_TPM_plus_1"
            rna_path = folder / "OmicsExpressionProteinCodingGenesTPMLogp1.csv"
            rna = dep_rna if dep_rna is not None else read_aligned_csv(rna_path, catalog, axis, set(cohort.sample_ids))
            source_files = (rna_path.name,)
        elif name == "FUSCC":
            unit = "length_normalized_log2_TPM_plus_1"
            rna = fuscc_expression(data)
            source_files = ("sra.gene_sums.SRP157974.G026.gz", "human.gene_sums.G026.gtf.gz", "SRP157974_runs.tsv")
        elif name == "IPOP":
            unit = "author_processed_VST"
            rna = pd.read_csv(data.root.parent / "v6/source/ipop/Transcriptomics_VST_excl_3participants.csv", index_col=0)
            rna.index = "IPOP:" + rna.index.astype(str)
            source_files = ("Transcriptomics_VST_excl_3participants.csv", "VisitSchedules.csv")
        else:
            folder = data.camp_root / name
            ids = pd.read_csv(folder / "sample_registry.local.csv")
            units = set(ids.rna_unit)
            if len(units) != 1:
                raise ValueError(f"Mixed RNA units inside {name}")
            unit = next(iter(units))
            entries = pd.read_csv(folder / "gene_registry.csv", dtype=str).fillna("")
            direct = unique_map(entries.feature, entries.gem_ensembl.replace("", np.nan))
            with np.load(folder / "rna.local.npz", allow_pickle=False) as values:
                rna = pd.DataFrame(values["value"], index=ids.sample_id, columns=entries.feature)
            source_files = (f"camp_atlas/{name}/rna.local.npz", f"camp_atlas/{name}/gene_registry.csv")
        if not set(cohort.sample_ids) <= set(rna.index) or not rna.index.is_unique:
            raise ValueError(f"Original expression source fails exact join for {name}")
        rna = rna.loc[cohort.sample_ids].copy()
        rna.columns = source_gene_ids(rna.columns, catalog, direct)
        panels[name] = ExpressionPanel(name, unit, rna, source_files)
    return panels


def cptac_development(root, catalog, genes):
    """Prepare joined proteomic labels from the previously studied PDC training anchor."""
    root = Path(root)
    raw = root / "data/raw"
    config = root / "configs"
    studies = load_studies(raw, config / "metabolic_pathways.json", config / "protein_studies.json",
                           json.loads((config / "stage_b.json").read_text()), requested=PROTEIN_DEV)
    result = {}
    with ZipFile(raw / "Transcriptome.zip") as rna_zip, ZipFile(raw / "Proteome.zip") as protein_zip:
        for key in PROTEIN_DEV:
            study = studies[key]
            rna, _ = read_matrix(rna_zip, study.report["rna"]["source_member"], protein=False)
            protein, _ = read_matrix(protein_zip, study.report["protein"]["source_member"], protein=True)
            rna = rna[study.patients].T
            protein = protein[study.patients].T
            rna.columns = source_gene_ids(rna.columns, catalog)
            protein.columns = source_gene_ids(protein.columns, catalog)
            y = align(protein, genes)
            files = (study.report["rna"]["source_member"], study.report["protein"]["source_member"])
            result[key] = (ExpressionPanel(key, "TPM", rna, files), y)
    return result


def check_depmap_file(path, expected):
    with Path(path).open("rb") as file:
        if hashlib.file_digest(file, "md5").hexdigest() != expected:
            raise ValueError(f"DepMap 24Q2 checksum mismatch: {Path(path).name}")


def depmap_pairs(catalog, genes, dep_rna, metadata, chronos):
    """Join exact ModelIDs, resolve donor aliases within the release, retain real CRISPR labels."""
    meta = pd.read_csv(metadata, dtype=str).set_index("ModelID", verify_integrity=True)
    dependency = read_aligned_csv(chronos, catalog, genes)
    paired = dep_rna.index.intersection(dependency.index).intersection(meta.index)
    annotation = meta.loc[paired].copy()
    observed_donor = annotation.PatientID.notna() & annotation.PatientID.ne("")
    all_eligible = annotation.loc[observed_donor].sort_index()
    canonical = all_eligible.drop_duplicates("PatientID")
    eligibility = all_eligible.loc[~all_eligible.OncotreeLineage.eq("Lung")].drop_duplicates("PatientID")
    # A donor with any lung model belongs to the historically held lineage.
    lung_donors = set(all_eligible.loc[all_eligible.OncotreeLineage.eq("Lung"), "PatientID"])
    eligibility = eligibility.loc[~eligibility.PatientID.isin(lung_donors)]
    values = align(dependency.loc[eligibility.index], genes)
    paired_stats = {
        "RNA_models": len(dep_rna), "CRISPR_models": len(dependency), "metadata_models": len(meta),
        "exact_three_way_ModelID_pairs": len(paired), "known_unique_donors": len(canonical),
        "missing_donor_ID_excluded": int((~observed_donor).sum()), "development_non_lung_donors": len(eligibility),
        "development_genes_measured": int(np.isfinite(values).any(0).sum()),
        "development_genes_at_least_8": int((np.isfinite(values).sum(0) >= 8).sum()),
        "source_md5": {"RNA": DEP_RNA_MD5, "CRISPR": DEP_CRF_MD5, "Model": DEP_MODEL_MD5},
        "source_sha256": {"CRISPR": file_digest(Path(chronos))},
    }
    panel = ExpressionPanel("DepMap24Q2", "log2_TPM_plus_1", dep_rna.loc[eligibility.index],
                            ("OmicsExpressionProteinCodingGenesTPMLogp1.csv", "Model.csv", Path(chronos).name))
    return panel, values, eligibility, paired_stats


def panel_coverage(panel, net, bulk_axes, *, measured_floor=PILOT_COVERAGE_FLOOR):
    raw = align(panel.matrix, net.genes)
    seen = np.isfinite(raw)
    count = seen.sum(1)
    rx_counts = np.asarray(net.gene_reaction.sum(0)).ravel()
    measured_links = net.gene_reaction.T @ seen.T.astype(np.float32)
    has_gpr = rx_counts > 0
    missing_gpr = (measured_links[has_gpr] < rx_counts[has_gpr, None]).sum(0)
    coverage = {
        "donors_or_models": len(count),
        "rna_unit": panel.unit,
        "source_files": panel.source_files,
        "GEM_genes_any": int(seen.any(axis=0).sum()), "GEM_genes_median_per_profile": float(np.median(count)),
        "GPR_with_missing_leaf_median": float(np.median(missing_gpr)),
        "GPR_with_missing_leaf_max": int(missing_gpr.max()),
    }
    for model, axis in bulk_axes.items():
        # Sample-specific missing calls determine eligibility, even if the source axis contains the gene.
        finite = np.isfinite(align(panel.matrix, axis))
        n = finite.sum(1)
        coverage[model] = {
            "axis_genes_with_data": int(finite.any(0).sum()),
            "min_seen": int(n.min()), "median_seen": float(np.median(n)), "max_seen": int(n.max()),
            "unit_is_compatible": panel.unit in TPM_UNITS,
            "coverage_floor": measured_floor,
            "profiles_at_least_90pct": int((n >= .90 * len(axis)).sum()) if panel.unit in TPM_UNITS else 0,
            "profiles_above_pilot_coverage_floor": int((n >= measured_floor * len(axis)).sum())
            if panel.unit in TPM_UNITS else 0,
        }
    return coverage


def development_inputs(root, net, bulk_axes, chronos=None, audit_protein=False):
    root = Path(root)
    data = V5Data(root / "data/v3", root / "artifacts/metabolic-v3-training/corpus")
    data_root = data.root / "source/ccle"
    catalog = gene_catalog(root)
    axis = sorted(set(net.genes).union(*(set(v) for v in bulk_axes.values())))
    rows = cohorts(data, True)
    dep_rna = read_aligned_csv(data_root / "OmicsExpressionProteinCodingGenesTPMLogp1.csv", catalog, axis)
    panels = expression_panels(data, rows, axis, catalog, dep_rna)
    keys = sorted(set().union(*(set(c.target_keys) for c in rows)))
    y = np.concatenate([aligned(c, keys) for c in rows])
    support = _support(y, np.concatenate([np.repeat(c.name, len(c.x)) for c in rows]))[0]
    mapping = data.graph_mapping()
    receipt = {"pairs": {}, "outcome_union": len(keys), "outcome_supported": int(support.sum()),
               "outcome_supported_mapped": sum(bool(s) and bool(mapping.get(k)) for s, k in zip(support, keys, strict=True))}
    for c in rows:
        item = panel_coverage(panels[c.name], net, bulk_axes)
        item.update(assayed_targets=len(c.target_keys), targets_any_label=int(np.isfinite(c.y).any(0).sum()),
                    targets_at_least_8=int((np.isfinite(c.y).sum(0) >= 8).sum()),
                    targets_mapped_any=sum(bool(mapping.get(key)) for key in c.target_keys))
        receipt["pairs"][c.name] = item
    receipt["encoder_development_support"] = {}
    for model, encoder_genes in bulk_axes.items():
        values, sources = [], []
        for row in rows:
            panel = panels[row.name]
            if panel.unit in TPM_UNITS:
                available = np.isfinite(align(panel.matrix, encoder_genes)).mean(1) >= PILOT_COVERAGE_FLOOR
                if available.any():
                    values.append(aligned(row, keys)[available])
                    sources.extend([row.name] * int(available.sum()))
        supported = _support(np.concatenate(values), np.asarray(sources))[0] if values else np.zeros(len(keys), bool)
        receipt["encoder_development_support"][model] = {
            "donors": len(sources), "sources": sorted(set(sources)),
            "supported": int(supported.sum()),
            "supported_mapped": sum(bool(s) and bool(mapping.get(k)) for s,k in zip(supported, keys, strict=True)),
        }
    functional = None
    if chronos is not None:
        for p, expected in ((data_root / "OmicsExpressionProteinCodingGenesTPMLogp1.csv", DEP_RNA_MD5),
                            (data_root / "Model.csv", DEP_MODEL_MD5), (chronos, DEP_CRF_MD5)):
            check_depmap_file(p, expected)
        functional = depmap_pairs(catalog, net.genes, dep_rna, data_root / "Model.csv", chronos)
        panel, dep, eligibility, summary = functional
        shared = panels["CCLE"].matrix.index.intersection(panel.matrix.index)
        receipt["chronos"] = {**summary, "CCLE_development_exact_same_ModelID": len(shared),
                              "coverage": panel_coverage(panel, net, bulk_axes)}
    proteins = cptac_development(root, catalog, net.genes) if audit_protein else {}
    if proteins:
        receipt["cptac"] = {study: {**panel_coverage(panel, net, bulk_axes),
                                   "enzyme_proteins_any": int(np.isfinite(y).any(0).sum()),
                                   "enzyme_proteins_at_least_8": int((np.isfinite(y).sum(0) >= 8).sum())}
                            for study, (panel, y) in proteins.items()}
    return data, rows, panels, functional, proteins, receipt


def audit_nci60(directory, net, registry, metadata_path):
    """Validate the re-released NCI-60 subset as cross-collection cell-line matches."""
    directory = Path(directory)
    tpm_path = directory / "data/rna_seq/nci_60_cell_lines_tpm.csv"
    flux_path = directory / "data/exchange_fluxes/exchangeFluxes_NCI60_formatted.txt"
    tpm = pd.read_csv(tpm_path, index_col="gene").T
    flux = pd.read_csv(flux_path, sep="\t", index_col=0)
    tpm.columns = tpm.columns.str.replace(r"\.\d+$", "", regex=True)
    duplicate_rna = tpm.columns.duplicated(keep=False)
    excluded_rna_columns = int(duplicate_rna.sum())
    tpm = tpm.loc[:, ~duplicate_rna]
    if not flux.index.is_unique or not np.isfinite(tpm.to_numpy()).all() or (tpm.to_numpy() < 0).any():
        raise ValueError("Unexpected NCI-60 RNA or flux values")

    def key(name):
        normalized = re.sub(r"[^A-Z0-9]", "", str(name).upper())
        return {"SR786": "SR", "MDAMB231ATCC": "MDAMB231"}.get(normalized, normalized)

    rna_ids = [key(name) for name in tpm.index]
    flux_ids = [key(name) for name in flux.columns[1:]]
    if len(set(rna_ids)) != len(rna_ids) or len(set(flux_ids)) != len(flux_ids):
        raise ValueError("Ambiguous NCI-60 alias collision")
    paired = sorted(set(rna_ids) & set(flux_ids))
    meta = pd.read_csv(metadata_path, dtype=str)
    names = set()
    for column in ("CellLineName", "StrippedCellLineName", "CCLEName"):
        if column in meta:
            names.update(zip(meta[column].dropna().map(key), meta[column].dropna().index, strict=True))
    ccle = meta.loc[meta.CCLEName.notna(), "CCLEName"].str.rsplit("_", n=1).str[0]
    names.update(zip(ccle.map(key), ccle.index, strict=True))
    model_ids = {line: {meta.at[i, "ModelID"] for norm, i in names if norm == line} for line in paired}
    # Require a unique actual one-species extracellular boundary in the current physical GEM.
    by_hmr = {}
    species = registry["metabolites"]
    for reaction, row in registry["reactions"].items():
        side = row["substrates"] + row["products"]
        if len(side) == 1 and species[side[0][0]]["compartment"] == "e":
            for alias in row.get("rxnHMR2ID", "").split(";"):
                if alias.strip():
                    by_hmr.setdefault(alias.strip(), set()).add(reaction)
    resolved = {old_id: next(iter(matches)) for old_id in flux.index.astype(str).str.strip()
                if len(matches := by_hmr.get(old_id, ())) == 1}
    measured = flux.iloc[:, 1:].to_numpy(dtype=np.float64)
    used = [i for i, name in enumerate(flux_ids) if name in paired]
    return {
        "source": "Huijer et al. FluxProfilingREGP snapshot of Robinson/Jain NCI-60 subset",
        "RNA_profiles": len(rna_ids), "flux_profiles": len(flux_ids),
        "paired_line_aliases": len(paired),
        "unique_DepMap_ModelID_matches": sum(len(ids) == 1 for ids in model_ids.values()),
        "ambiguous_DepMap_aliases": sum(len(ids) > 1 for ids in model_ids.values()),
        "duplicated_RNA_gene_columns_excluded": excluded_rna_columns,
        "RNA_GEM_exact_gene_count": len(set(tpm.columns) & set(net.genes)),
        "measured_exchange_rows": len(flux), "paired_finite_rates": int(np.isfinite(measured[:, used]).sum()),
        "GEM_unique_extracellular_exchange_mapping": len(resolved),
        "source_units": "TPM and mmol / g dry weight / hour (Robinson-formatted CORE)",
        "culture_status": "matched cell line across released collections; exact same passage/medium not verified",
        "source_sha256": {"RNA": file_digest(tpm_path), "exchange": file_digest(flux_path)},
        "training_eligible": 0,
    }


def prepare_functional_archives(directory, net, functional, proteins):
    """Write local, ordered supervision packs for reuse without rejoining source files."""
    from metacompass.v6_corpus import write_archive

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    names = np.asarray(net.genes)
    archives = {}
    if functional is not None:
        panel, target, metadata, _ = functional
        path = directory / "depmap-24q2-gem.local.npz"
        write_archive(path, genes=names, rna=align(panel.matrix, net.genes), target=target,
                      rna_unit=np.asarray(panel.unit), target_unit=np.asarray("Chronos gene effect"),
                      identifiers=np.asarray(metadata.index, dtype=str),
                      donor=np.asarray(metadata.PatientID, dtype=str),
                      lineage=np.asarray(metadata.OncotreeLineage.fillna("unknown"), dtype=str))
        archives[path.name] = {"rows": len(target), "sha256": file_digest(path)}
    for study, (panel, target) in proteins.items():
        path = directory / f"{study.lower()}-enzyme-protein.local.npz"
        write_archive(path, genes=names, rna=align(panel.matrix, net.genes), target=target,
                      identifiers=np.asarray(panel.matrix.index, dtype=str),
                      rna_unit=np.asarray(panel.unit), target_unit=np.asarray("CDAP unshared log ratio"))
        archives[path.name] = {"rows": len(target), "sha256": file_digest(path)}
    return archives
