"""Study-aware data assembly for end-to-end metabolic representation research."""

import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from data_pipeline.download import file_digest
from data_pipeline.metabolic_v3 import chemical_indexes, chemical_key, xref_terms
from data_pipeline.v3_foundation_data import normalization_id
from metacompass.v4_ccle import CCLE, HELD as CCLE_HELD


CAMP_DEVELOPMENT = ("PRAD", "ICC", "DLBCL", "BRCA1")
CAMP_EXTERNAL = ("BRCA2", "COAD", "HCC", "HurthleCC", "OV", "PDAC", "ccRCC1")
CAMP_QUARANTINED = ("ccRCC2", "ccRCC3", "ccRCC4")
CAMP_METADATA = CAMP_DEVELOPMENT + CAMP_EXTERNAL


def _clean(value):
    if value is None or pd.isna(value):
        return ""
    text = str(value).strip()
    return "" if text.casefold() in {"", "nan", "none", "na", "n/a"} else text


def _identity_text(value):
    return " ".join(_clean(value).casefold().split())


def _annotation_rows(path, features):
    frame = pd.read_excel(path, sheet_name="metanno", dtype=str).fillna("")
    aliases = ("BIOCHEMICAL", "H_name", "name")
    available = [column for column in aliases if column in frame]
    if not available:
        raise ValueError(f"No analyte name column in {path}")
    key = max(available, key=lambda column: len(set(frame[column]) & set(features)))
    if not (set(frame[key]) & set(features)):
        raise ValueError(f"CAMP metadata does not identify analytes in {path}")
    rows = {}
    for feature in features:
        matched = frame.loc[frame[key].eq(feature)]
        rows[feature] = matched
    return rows


def _camp_reference(root, network):
    camp_root = root / "converted_extensions/camp_atlas"
    candidates = {}
    id_features = defaultdict(lambda: defaultdict(set))
    _, exact_names, xrefs = chemical_indexes(network)
    for study in CAMP_METADATA:
        folder = camp_root / study
        registry = json.loads((folder / "metabolite_registry.json").read_text())
        features = [row["feature"] for row in registry]
        meta_rows = _annotation_rows(
            camp_root / "source_members" / f"PreprocessedData_{study}.xlsx", features
        )
        for row in registry:
            feature = row["feature"]
            matched = meta_rows[feature]
            metabolon = sorted({_clean(value) for value in matched.get("H_MetabolonID", []) if _clean(value)})
            names = {
                _clean(value)
                for column in ("H_name", "BIOCHEMICAL", "name")
                if column in matched
                for value in matched[column]
                if _clean(value)
            }
            preferred = next((
                _clean(matched[column].iloc[0])
                for column in ("H_name", "BIOCHEMICAL", "name")
                if column in matched and len(matched) and _clean(matched[column].iloc[0])
            ), feature)
            aliases_for_target = {feature, *names}
            if len(metabolon) == 1:
                id_features[study][metabolon[0]].add(feature)
            parent, mapping_status = _gem_candidate(matched, row, exact_names, xrefs)
            candidates[study, feature] = {
                "study": study,
                "feature": feature,
                "metabolon_id": metabolon[0] if len(metabolon) == 1 else "",
                "metabolon_ambiguous": len(metabolon) != 1,
                "canonical_name": preferred,
                "aliases": sorted(_clean(value) for value in aliases_for_target if _clean(value)),
                "gem_parent_candidate": parent or "",
                "gem_mapping_status": mapping_status,
                "registry_mapping_status": row.get("status", ""),
            }

    local_collisions = {
        (study, metabolon)
        for study, by_id in id_features.items()
        for metabolon, features in by_id.items()
        if len(features) > 1
    }
    for key, row in candidates.items():
        study, feature = key
        ident = row["metabolon_id"]
        row["identity_key"] = (
            f"camp:{ident}" if ident and not row["metabolon_ambiguous"]
            and (study, ident) not in local_collisions
            else f"camp-local:{study}:{feature}"
        )
        row["identity_status"] = (
            "metabolon_id" if row["identity_key"].startswith("camp:")
            else "cohort_local_collision" if ident and (study, ident) in local_collisions
            else "cohort_local_missing_or_ambiguous"
        )

    alias_to_identity = defaultdict(set)
    for row in candidates.values():
        for alias in row["aliases"]:
            alias_to_identity[_identity_text(alias)].add(row["identity_key"])

    # CCLE names are bridged only when an exact alias resolves to one curated CAMP identity.
    for item in json.loads((root / "converted_extensions/ccle/metabolite_registry.json").read_text()):
        name = _clean(item["feature"])
        matches = alias_to_identity.get(_identity_text(name), set())
        match = next(iter(matches)) if len(matches) == 1 else ""
        identity = match if match.startswith("camp:") else f"ccle-local:{name}"
        parent, status = _gem_candidate(None, item, exact_names, xrefs)
        candidates["CCLE", name] = {
            "study": "CCLE", "feature": name, "metabolon_id": "",
            "metabolon_ambiguous": False, "canonical_name": name, "aliases": [name],
            "identity_key": identity,
            "identity_status": "exact_unique_camp_alias" if match.startswith("camp:") else "ccle_local",
            "gem_parent_candidate": parent or "", "gem_mapping_status": status,
            "registry_mapping_status": item.get("status", ""),
        }

    parent_identities = defaultdict(set)
    identity_parents = defaultdict(set)
    for row in candidates.values():
        parent = row["gem_parent_candidate"]
        if parent:
            parent_identities[parent].add(row["identity_key"])
            identity_parents[row["identity_key"]].add(parent)
    conflicted_parents = {parent for parent, ids in parent_identities.items() if len(ids) > 1}
    invalid_identities = {identity for identity, parents in identity_parents.items() if len(parents) > 1}
    for row in candidates.values():
        parent = row["gem_parent_candidate"]
        identity = row["identity_key"]
        if parent in conflicted_parents or identity in invalid_identities:
            row["gem_parent"] = ""
            row["gem_mapping_status"] = "parent_conflict"
        else:
            row["gem_parent"] = parent
    return candidates, {
        "camp_id_collisions": {study: sorted(ident for s, ident in local_collisions if s == study)
                                 for study in CAMP_METADATA},
        "gem_parent_conflicts": sorted(conflicted_parents),
        "target_records": len(candidates),
        "metabolon_targets": sum(r["identity_status"] == "metabolon_id" for r in candidates.values()),
        "gem_mapped_records": sum(bool(r["gem_parent"]) for r in candidates.values()),
    }


def _gem_candidate(matched, registry_row, exact_names, xrefs):
    reference_columns = {
        "metKEGGID": ("H_KEGG", "KEGG"),
        "metHMDBID": ("H_HMDB", "HMDB"),
        "metChEBIID": ("H_ChEBI", "ChEBI", "CHEBI"),
        "InChIKey": ("INCHIKEY", "InChIKey"),
    }
    supports = []
    if matched is not None:
        for kind, columns in reference_columns.items():
            values = {
                term
                for column in columns
                if column in matched
                for raw in matched[column]
                for term in xref_terms(raw, kind)
            }
            mapped = set().union(*(xrefs.get((kind, value), set()) for value in values))
            if mapped:
                supports.append(mapped)
    if supports:
        result = set.intersection(*supports)
        if len(result) != 1:
            return "", "identifier_conflict"
        parent = next(iter(result))
        names = set()
        if matched is not None:
            for column in ("H_name", "BIOCHEMICAL", "name"):
                if column in matched:
                    for value in matched[column]:
                        names.update(exact_names.get(chemical_key(value), set()))
        if names and parent not in names:
            return "", "name_identifier_discordant"
        return parent, "identifier_agreement"

    names = set()
    sources = []
    if matched is not None:
        sources.extend(value for column in ("H_name", "BIOCHEMICAL", "name")
                       if column in matched for value in matched[column])
    sources.extend((registry_row.get("feature", ""), registry_row.get("author_name", "")))
    for value in sources:
        names.update(exact_names.get(chemical_key(value), set()))
    if len(names) == 1:
        return next(iter(names)), "unique_exact_name"
    return "", "ambiguous_or_unmapped"


def _expression_to_axis(folder, axis, unit, values=None, gene_table=None):
    if gene_table is None:
        gene_table = pd.read_csv(folder / "gene_registry.csv", dtype=str).fillna("")
    ensembl = axis["ensembl"]
    positions = {value.split(".")[0]: i for i, gene in enumerate(axis["genes"])
                 if (value := ensembl[gene])}
    if values is None:
        with np.load(folder / "rna.local.npz") as archive:
            value = archive["value"].astype(np.float32, copy=False)
    else:
        value = np.asarray(values, dtype=np.float32)
    if len(gene_table) != value.shape[1]:
        raise ValueError(f"RNA registry differs from expression matrix in {folder}")
    mapping_column = "gem_ensembl"
    if mapping_column not in gene_table:
        raise ValueError(f"Missing network gene mapping in {folder}")
    feature_to_col = defaultdict(list)
    for j, gene in gene_table[mapping_column].items():
        key = _clean(gene).split(".")[0]
        if key in positions:
            feature_to_col[positions[key]].append(j)
    if "symbol" in gene_table:
        symbols = gene_table.symbol
    elif "feature" in gene_table:
        symbols = gene_table.feature
    else:
        symbols = pd.Series("", index=gene_table.index)
    symbol_positions = {name: i for i, name in enumerate(axis["genes"])}
    for j, symbol in symbols.items():
        dest = symbol_positions.get(_clean(symbol))
        if dest is not None:
            feature_to_col[dest].append(j)
    result = np.full((len(value), len(axis["genes"])), np.nan, dtype=np.float32)
    for dest, cols in feature_to_col.items():
        cols = sorted(set(cols))
        if len(cols) == 1:
            result[:, dest] = value[:, cols[0]]
    if unit == "TPM":
        result = np.log2(1 + np.maximum(result, 0))
    elif unit not in {"log2_TPM_plus_1", "author_normalized_microarray_intensity"}:
        raise ValueError(f"Unsupported RNA unit {unit} in {folder}")
    return result


def rank_targets(values, groups):
    result = np.full(values.shape, np.nan, dtype=np.float32)
    groups = np.asarray(groups)
    for group in np.unique(groups):
        rows = np.flatnonzero(groups == group)
        block = values[rows]
        count = np.isfinite(block).sum(0)
        ranks = rankdata(block, axis=0, nan_policy="omit")
        result[rows] = ((ranks - 0.5) / count.clip(1)).astype(np.float32)
        result[np.ix_(rows, count == 0)] = np.nan
    result[~np.isfinite(values)] = np.nan
    return result


def rank_expression(values):
    """Make transcriptomic inputs invariant to monotone platform-scale changes."""
    values = np.asarray(values, dtype=np.float32)
    seen = np.isfinite(values)
    ranked = np.full(values.shape, np.nan, dtype=np.float32)
    count = seen.sum(1).clip(1)
    ranks = rankdata(values, axis=1, nan_policy="omit")
    ranked[seen] = ((ranks[seen] - 0.5) / np.broadcast_to(count[:, None], values.shape)[seen])
    return ranked, seen


@dataclass
class Cohort:
    name: str
    source: str
    sample_ids: np.ndarray
    lineage: np.ndarray
    x: np.ndarray
    y: np.ndarray | None
    target_keys: tuple[str, ...]
    target_features: tuple[str, ...]
    input_sha256: dict


class V5Data:
    def __init__(self, root, corpus=None):
        self.root = Path(root)
        self.processed = self.root / "processed"
        self.extensions = self.root / "converted_extensions"
        self.camp_root = self.extensions / "camp_atlas"
        self.corpus = Path(corpus or "artifacts/metabolic-v3-training/corpus")
        self.axis = json.loads((self.corpus / "rna_axis.json").read_text())
        with np.load(self.corpus / "corpus.local.npz") as archive:
            self.center = archive["center"].astype(np.float32)
            self.scale = archive["scale"].astype(np.float32)
        self.network = json.loads((self.processed / "network_registry.json").read_text())
        self.targets, self.audit = _camp_reference(self.root, self.network)
        self.excluded, self.sample_audit = self.sample_exclusions()
        self.corpus_hashes = {
            "rna_axis": file_digest(self.corpus / "rna_axis.json"),
            "corpus": file_digest(self.corpus / "corpus.local.npz"),
            "network": file_digest(self.processed / "network_registry.json"),
        }
        self._ccle = None

    def sample_exclusions(self):
        corpus = pd.read_csv(self.corpus / "rna_split.local.csv", dtype=str)
        training_cases = {normalization_id(value) for value in corpus.case if _clean(value)}
        studies = CAMP_METADATA + CAMP_QUARANTINED + ("GBM",)
        rows = []
        for study in studies:
            sample_path = self.camp_root / study / "sample_registry.local.csv"
            frame = pd.read_csv(sample_path, dtype=str).fillna("")
            for row in frame.itertuples(index=False):
                aliases = {
                    normalization_id(getattr(row, key))
                    for key in ("CommonID", "RNAID", "MetabID", "ITHID")
                    if _clean(getattr(row, key))
                }
                rows.append((study, row.sample_id, aliases, row))

        alias_rows = defaultdict(set)
        for _, sample_id, aliases, _ in rows:
            for alias in aliases:
                if alias:
                    alias_rows[alias].add(sample_id)
        duplicated = {sample_id for samples in alias_rows.values() if len(samples) > 1 for sample_id in samples}
        excluded = {}
        for study, sample_id, aliases, row in rows:
            reasons = []
            if aliases & training_cases:
                reasons.append("pretraining_donor")
            if sample_id in duplicated:
                reasons.append("reused_camp_identifier")
            if study in CAMP_METADATA and _clean(row.unitedmet_overlap).casefold() == "true":
                reasons.append("unitedmet_overlap")
            if reasons:
                excluded[sample_id] = reasons
        return excluded, {
            "pretraining_donor_rows": sum("pretraining_donor" in reasons for reasons in excluded.values()),
            "reused_identifier_rows": sum("reused_camp_identifier" in reasons for reasons in excluded.values()),
            "unitedmet_overlap_rows": sum("unitedmet_overlap" in reasons for reasons in excluded.values()),
            "excluded_rows": len(excluded),
        }

    def camp(self, study, load_labels=False, *, scoring=False):
        if load_labels and study in CAMP_EXTERNAL and not scoring:
            raise ValueError("Reserved CAMP outcomes require the locked scoring stage")
        if study not in CAMP_METADATA:
            raise ValueError(f"CAMP study {study} is not in the predeclared panel")
        folder = self.camp_root / study
        samples = pd.read_csv(folder / "sample_registry.local.csv", dtype=str).fillna("")
        take = samples.tissue.eq("Tumor") & ~samples.sample_id.isin(self.excluded)
        if "unitedmet_overlap" in samples:
            take &= ~samples.unitedmet_overlap.str.casefold().eq("true")
        chosen = samples.loc[take].reset_index(drop=True)
        x_all = _expression_to_axis(folder, self.axis, samples.rna_unit.iloc[0])
        x = x_all[np.flatnonzero(take.to_numpy())]
        registry = json.loads((folder / "metabolite_registry.json").read_text())
        records = [self.targets[study, row["feature"]] for row in registry]
        target_keys = tuple(row["identity_key"] for row in records)
        if len(set(target_keys)) != len(target_keys):
            raise ValueError(f"Multiple CAMP columns resolve to one identity in {study}")
        y = None
        if load_labels:
            with np.load(folder / "metabolite.local.npz") as archive:
                values = archive["value"][np.flatnonzero(take.to_numpy())].astype(np.float32)
                observed = archive["observed"][np.flatnonzero(take.to_numpy())]
            if values.shape != (len(chosen), len(target_keys)) or not np.array_equal(np.isfinite(values), observed):
                raise ValueError(f"CAMP outcome axis mismatch in {study}")
            y = rank_targets(values, np.repeat(study, len(values)))
        return Cohort(
            name=study, source=study, sample_ids=chosen.sample_id.to_numpy(),
            lineage=np.repeat(study, len(chosen)), x=x, y=y, target_keys=target_keys,
            target_features=tuple(row["feature"] for row in records),
            input_sha256={
                name: file_digest(folder / name) for name in (
                    "sample_registry.local.csv", "rna.local.npz", "gene_registry.csv",
                    "metabolite_registry.json",
                )
            } | {"source_metanno": file_digest(self.camp_root / "source_members" / f"PreprocessedData_{study}.xlsx")},
        )

    def ccle(self):
        if self._ccle is None:
            self._ccle = CCLE(self.root)
        data = self._ccle
        take = data.samples.study.ne(CCLE_HELD).to_numpy()
        samples = data.samples.loc[take].reset_index(drop=True)
        folder = self.extensions / "ccle"
        x = _expression_to_axis(
            folder, self.axis, "TPM", values=data.x[take], gene_table=data.gene_registry
        )
        registry = json.loads((folder / "metabolite_registry.json").read_text())
        target_keys = tuple(self.targets["CCLE", row["feature"]]["identity_key"] for row in registry)
        if len(set(target_keys)) != len(target_keys):
            raise ValueError("Multiple CCLE columns resolve to one analyte identity")
        y = data.dev.astype(np.float32)
        if len(y) != len(samples) or y.shape[1] != len(target_keys):
            raise ValueError("CCLE labels do not align with its donor-isolated RNA rows")
        label_digest = hashlib.sha256()
        label_digest.update("\0".join(samples.depmap_id.astype(str)).encode())
        label_digest.update(np.asarray(y, dtype="<f4").tobytes())
        lineage = samples.lineage.to_numpy()
        y = rank_targets(y, lineage)
        return Cohort(
            name="CCLE", source="CCLE", sample_ids=samples.depmap_id.to_numpy(),
            lineage=lineage, x=x, y=y, target_keys=target_keys,
            target_features=tuple(row["feature"] for row in registry),
            input_sha256={
                name: file_digest(folder / name) for name in (
                    "sample_registry.local.csv", "rna.local.npz",
                    "gene_registry.csv", "metabolite_registry.json",
                )
            } | {
                "ccle_development_pairing_sha256": label_digest.hexdigest(),
                "network": self.corpus_hashes["network"],
            },
        )

    def cohort(self, study, load_labels=False, *, scoring=False):
        return self.camp(study, load_labels, scoring=scoring) if study in CAMP_METADATA else self.ccle()

    def graph_mapping(self):
        species = self.network["metabolites"]
        parent_species = defaultdict(list)
        for identifier, row in species.items():
            parent_species[row["metsNoComp"]].append(identifier)
        result = {}
        for row in self.targets.values():
            identity = row["identity_key"]
            parent = row["gem_parent"]
            if parent and parent in parent_species:
                result.setdefault(identity, set()).update(parent_species[parent])
        return {key: tuple(sorted(value)) for key, value in result.items()}

    def input_manifest(self):
        return {
            "development": {study: self.camp(study, load_labels=False).input_sha256
                           for study in CAMP_DEVELOPMENT},
            "external_metadata": {study: self.camp(study, load_labels=False).input_sha256
                                  for study in CAMP_EXTERNAL},
            "ccle_development": self.ccle().input_sha256,
            "corpus": self.corpus_hashes,
            "identity_audit": self.audit,
            "sample_overlap_audit": self.sample_audit,
        }
