"""Prepare donor-split real endpoints and the exact frozen bulk input contract."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from data_pipeline.download import file_digest
from data_pipeline.research import patient_id
from data_pipeline.stage_b import load_studies, read_matrix
from metacompass.v5_experiment import _support
from metacompass.v6_corpus import write_archive
from metacompass.v7_bulk import BULK_REVISION, BULK_WEIGHTS, TPM_UNITS, gene_axis
from metacompass.v7_data import align, development_inputs, gene_catalog, source_gene_ids
from metacompass.v7_network import load_network

# Existing CPGTA tissue datasets. The frozen-transfer study is isolated before any fitting.
PROTEIN_FIT = ("PDC000125", "PDC000120", "PDC000116", "PDC000118", "PDC000127",
               "PDC000221", "PDC000234", "PDC000153", "PDC000113", "PDC000173",
               "PDC000434", "PDC000464", "PDC000204", "PDC000248", "PDC000270", "PDC000446")
PROTEIN_TRANSFER = "PDC000180"
ABUNDANCE_FLOOR = .85
PROTEIN_FLOOR = .80


def json_write(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def exact_assays(data, keys):
    """Use singleton parent identities; preserve ambiguous and ungrounded fallback outputs."""
    species = data.network["metabolites"]
    raw = data.graph_mapping()
    statuses = {key: "unmapped" for key in keys}
    confirmed = {}
    for key in keys:
        links = raw.get(key, ())
        parents = {species[m]["metsNoComp"] for m in links}
        if len(parents) == 1:
            confirmed[key] = list(links)
            statuses[key] = "mapped"
        elif len(parents) > 1:
            statuses[key] = "ambiguous"
    for row in data.targets.values():
        key = row["identity_key"]
        reasons = [str(row.get(field, "")).casefold() for field in
                   ("gem_mapping_status", "registry_mapping_status", "mapping_status", "status")]
        conflicting = any("conflict" in reason or "discordant" in reason
                          or ("ambiguous" in reason and reason != "ambiguous_or_unmapped") for reason in reasons)
        if key in statuses and statuses[key] == "unmapped" and conflicting:
            statuses[key] = "ambiguous"
    return confirmed, statuses


def cptac_panels(root, net, axis):
    raw, config = root / "data/raw", root / "configs"
    catalog = gene_catalog(root)
    keys = (*PROTEIN_FIT, PROTEIN_TRANSFER)
    eligible = load_studies(raw, config / "metabolic_pathways.json", config / "protein_studies.json",
                            json.loads((config / "stage_b.json").read_text()), requested=keys)
    result = {}
    with ZipFile(raw / "Transcriptome.zip") as r, ZipFile(raw / "Proteome.zip") as p:
        # Reserve transfer identities first. Never let a duplicate enter Stage A or B.
        seen_case, seen_uuid = set(), set()
        for key in (PROTEIN_TRANSFER, *PROTEIN_FIT):
            study = eligible.get(key)
            if study is None or not study.patients:
                continue
            complete = []
            for case in study.patients:
                alias = patient_id(case)
                uuid = study.identities[case][0]
                if alias not in seen_case and uuid not in seen_uuid:
                    seen_case.add(alias)
                    seen_uuid.add(uuid)
                    complete.append(case)
            rna, _ = read_matrix(r, study.report["rna"]["source_member"], protein=False)
            protein, _ = read_matrix(p, study.report["protein"]["source_member"], protein=True)
            tpms = rna[complete].T
            targets = protein[complete].T
            tpms.columns = source_gene_ids(tpms.columns, catalog)
            targets.columns = source_gene_ids(targets.columns, catalog)
            x = align(tpms, axis)
            keep = np.isfinite(x).mean(1) >= PROTEIN_FLOOR
            rows = np.flatnonzero(keep)
            if len(rows):
                result[key] = (
                    np.log2(1 + x[rows]), np.log2(1 + align(tpms, net.genes)[rows]),
                    align(targets, net.genes)[rows], ["tumor/" + patient_id(complete[i]) for i in rows],
                )
    return result


def fold(donor, seed, fraction=.20):
    token = hashlib.sha256(f"{seed}/{donor}".encode()).digest()
    return int.from_bytes(token[:8], "big") < fraction * 2**64


def finite_targets(labels, positions, minimum):
    train = labels[positions]
    n = np.isfinite(train).sum(0)
    center = np.where(np.isfinite(train), train, 0).sum(0) / np.maximum(n, 1)
    var = np.where(np.isfinite(train), (train-center)**2, 0).sum(0) / np.maximum(n, 1)
    return (n >= minimum) & (var > 1e-10)


def prepare(root, bulk_directory, chronos, output, seed=3019):
    root, output = Path(root), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    net = load_network(root / "data/v3")
    axis = gene_axis(bulk_directory)
    data, cohorts, panels, functional, _, meta = development_inputs(
        root, net, {"BulkRNABert": axis}, chronos=chronos,
    )
    dep, dep_y, dep_ids, _ = functional
    models = pd.read_csv(root / "data/v3/source/ccle/Model.csv", dtype=str).set_index("ModelID")
    canonical, packs, samples = {}, {}, []
    bulk, local, held, groups = [], [], [], []
    corpus_meta = {}
    reserved_proteins = cptac_panels(root, net, axis)
    reserved_donors = set(reserved_proteins.get(PROTEIN_TRANSFER, (None, None, None, []))[3])

    def register(source, identifiers, donors, full, gem, label, task):
        keep = [i for i, donor in enumerate(donors) if donor not in reserved_donors or task == "transfer"]
        stack = []
        for i in keep:
            key = (donors[i], str(identifiers[i]))
            if key not in canonical:
                canonical[key] = len(bulk)
                bulk.append(full[i])
                local.append(gem[i])
                declared_held = task == "transfer" or fold(donors[i], seed)
                held.append(declared_held)
                groups.append(hashlib.sha256(donors[i].encode()).hexdigest())
                samples.append(hashlib.sha256(f"{key[0]}/{key[1]}".encode()).hexdigest())
            stack.append(canonical[key])
        position = np.asarray(stack, dtype=np.int64)
        if not len(position):
            return
        data_key = source + "__" + task
        packs[data_key] = (position, label[keep].astype(np.float32))
        obs = np.isfinite(gem[keep])
        full_seen = np.isfinite(full[keep]).mean(1)
        corpus_meta[data_key] = {
            "task": task, "source": source, "donors": len({donors[i] for i in keep}),
            "train_rows": sum(not held[i] for i in stack), "development_rows": sum(held[i] for i in stack),
            "raw_GEM_median": float(np.median(obs.sum(1))), "bulk_coverage_min": float(full_seen.min()),
        }
        print(data_key, len(position), flush=True)

    def ccle_donor(identifiers):
        return ["depmap/" + alias if isinstance(alias, str) and alias else "unresolved/" + ident
                for ident, alias in zip(identifiers, models.loc[identifiers].PatientID, strict=True)]

    # Include every compatible validated dependency row. Maintain a single fold across CCLE/DepMap aliases.
    full = align(dep.matrix, axis)
    use = np.flatnonzero(np.isfinite(full).mean(1) >= ABUNDANCE_FLOOR)
    ids = dep.matrix.index[use]
    register("DepMap", ids, ccle_donor(ids), full[use], align(dep.matrix, net.genes)[use], dep_y[use], "dependency")

    compatible = [row for row in cohorts if panels[row.name].unit in TPM_UNITS]
    keys = sorted({key for row in compatible for key in row.target_keys})
    key_to_index = {key: i for i, key in enumerate(keys)}
    for row in compatible:
        panel = panels[row.name]
        full, gem = align(panel.matrix, axis), align(panel.matrix, net.genes)
        if panel.unit == "TPM":
            full, gem = np.log2(1 + full), np.log2(1 + gem)
        use = np.flatnonzero(np.isfinite(full).mean(1) >= ABUNDANCE_FLOOR)
        ids = panel.matrix.index[use]
        donors = (ccle_donor(ids) if row.name == "CCLE"
                  else ["tumor/" + patient_id(str(key)) for key in ids])
        y = np.full((len(use), len(keys)), np.nan, dtype=np.float32)
        # Released fit targets may be pre-ranked in legacy loaders. Refit from native labels only.
        if row.name == "CCLE":
            values = data._ccle.dev
        elif row.name == "FUSCC":
            from metacompass.v6_corpus_fuscc import SHEET, paired_runs

            base = data.root.parent / "v6/source/fuscc"
            runs = paired_runs(data)
            table = pd.read_excel(base / SHEET, sheet_name="Table S1", skiprows=1)
            if (not table.Peak.is_unique or tuple(table.Name.astype(str)) != tuple(row.target_features)
                    or not np.array_equal("FUSCC:" + runs.donor.to_numpy(), row.sample_ids)):
                raise ValueError("FUSCC workbook does not match the native target contract")
            values = table.loc[:, [donor + "_T" for donor in runs.donor]].to_numpy(np.float32).T
        else:
            folder = data.camp_root / row.name
            registry = pd.read_csv(folder / "sample_registry.local.csv")
            with np.load(folder / "metabolite.local.npz", allow_pickle=False) as native:
                positions = pd.Index(registry.sample_id).get_indexer(row.sample_ids)
                if (positions < 0).any():
                    raise ValueError("Missing CAMP donor in native outcome rows")
                values = native["value"][positions]
        y[:, [key_to_index[k] for k in row.target_keys]] = values[use]
        register(row.name, ids, donors, full[use], gem[use], y, "abundance")

    for study, (x, gem, target, donors) in reserved_proteins.items():
        register(study, donors, donors, x, gem, target,
                 "transfer" if study == PROTEIN_TRANSFER else "protein")

    held = np.asarray(held)
    interventions = net.gene_reaction.getnnz(axis=1) > 0
    fit_abundance = [(idx[~held[idx]], y[~held[idx]], source) for source, (idx, y) in packs.items()
                     if source.endswith("__abundance")]
    shared_support = _support(np.concatenate([x[1] for x in fit_abundance]),
                       np.concatenate([np.repeat(x[2], len(x[0])) for x in fit_abundance]))[0]
    support = np.logical_or.reduce([finite_targets(y, np.arange(len(y)), 8) for _, y, _ in fit_abundance])
    keys = [k for k, ok in zip(keys, support, strict=True) if ok]
    mapping, statuses = exact_assays(data, keys)
    for group, (idx, target) in packs.items():
        if group.endswith("__abundance"):
            target = target[:, support]
            eligible = finite_targets(target, ~held[idx], 8)
        elif group.endswith("__transfer"):
            eligible = np.isfinite(target).any(0)
        else:
            eligible = finite_targets(target, ~held[idx], 8) & interventions
        target[:, ~eligible] = np.nan
        packs[group] = idx, target
        corpus_meta[group]["fit_supported_targets"] = int(eligible.sum()) if not group.endswith("__transfer") else 0
        corpus_meta[group]["observed_transfer_targets"] = int(eligible.sum()) if group.endswith("__transfer") else 0
        write_archive(output / (group + ".npz"), rows=idx, targets=target)

    np.save(output / "bulk.npy", np.asarray(bulk, np.float32), allow_pickle=False)
    np.save(output / "gem.npy", np.asarray(local, np.float32), allow_pickle=False)
    write_archive(output / "split.npz", held=held, donor=np.asarray(groups), row=np.asarray(samples))
    receipt = {
        "version": 1, "seed": seed, "physical_sha256": net.physical_sha256, "genes": net.genes,
        "bulk_axis": axis, "bulk_revision": BULK_REVISION, "bulk_weight_sha256": BULK_WEIGHTS,
        "sources": corpus_meta, "assay_keys": keys, "assay_mapping": mapping, "assay_status": statuses,
        "unique_profiles": len(samples), "unique_donors": len(set(groups)),
        "shared_abundance_targets": int((shared_support & support).sum()),
        "shared_depmap_ccle_model_ids_historical": meta["chronos"]["CCLE_development_exact_same_ModelID"],
        "held_protein_study": PROTEIN_TRANSFER, "coverage_floors": [ABUNDANCE_FLOOR, PROTEIN_FLOOR],
        "ignored_units": {row.name: panels[row.name].unit for row in cohorts if panels[row.name].unit not in TPM_UNITS},
    }
    receipt["sha256"] = {path.name: file_digest(path) for path in sorted(output.iterdir())
                         if path.suffix in {".npy", ".npz"}}
    json_write(output / "manifest.json", receipt)
    return receipt


def rna_contract(manifest):
    """Identify the exact arrays, row order, embedding weights and axes."""
    axes = {"bulk": manifest["bulk_axis"], "gem": manifest["genes"]}
    digest = hashlib.sha256(json.dumps(axes, sort_keys=True).encode()).hexdigest()
    return {"rna_sha256": manifest["sha256"]["bulk.npy"], "axes_sha256": digest,
            "upstream_revision": manifest["bulk_revision"], "weights_sha256": manifest["bulk_weight_sha256"]}


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--chronos", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=3019)
    cfg = parser.parse_args()
    prepare(cfg.root, cfg.upstream, cfg.chronos, cfg.out, cfg.seed)


if __name__ == "__main__":
    main()
