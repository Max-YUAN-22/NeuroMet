"""Prepare measured transcriptome pairs with real controls from public study releases."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
from zipfile import ZipFile
import io
import zlib

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from data_pipeline.download import file_digest
from metacompass.expanded_pdc_assets import RemoteZip
from metacompass.expanded_registry import key
from metacompass.v71_data import json_write
from metacompass.v8_perturb import held_gene, indexed, values


def gene_map(annotation):
    frame = pd.read_csv(annotation, usecols=["gene_name", "ensid"], dtype=str).dropna().drop_duplicates()
    return frame.loc[~frame.gene_name.duplicated(keep=False)].set_index("gene_name").ensid.to_dict()


def align(raw, genes, axis):
    idx = pd.Index(genes)
    if not idx.is_unique:
        raise ValueError("Ambiguous expression gene identity")
    select = idx.get_indexer(axis)
    valid = select >= 0
    x = np.full((len(raw), len(axis)), np.nan, np.float32)
    x[:, valid] = raw[:, select[valid]]
    return x


def write_conditions(out, base, treatment, records, controls, axis, receipt, mode):
    if not records:
        raise ValueError("No control-paired source records")
    out.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(records)
    if frame.condition_id.duplicated().any():
        raise ValueError("Condition identity is ambiguous")
    index = frame.control_index.to_numpy(np.int64)
    x, post = np.asarray(base, np.float32), np.asarray(treatment, np.float32)
    delta = post - x[index]
    donor = frame.donor.to_numpy(dtype=str)
    target = frame.target.to_numpy(dtype=str)
    donors = sorted(set(donor), key=lambda d: key(f"v11/perturbation-outer/{mode}/{d}"))
    withheld = set(donors[:max(1, len(donors)//5)])
    donor_held = np.isin(donor, list(withheld))
    if "downstream_held" in frame:
        donor_held |= frame.downstream_held.to_numpy(bool)
    if mode == "genetic":
        target_held = np.array([held_gene(g, 3019) for g in target])
    else:
        target_held = np.array([int(key(f"v11/cytokine/{g}")[:2], 16)<51 for g in target])
    fit = ~(donor_held | target_held)
    if not (fit.any() and donor_held.any()):
        raise ValueError("No donor-disjoint development partition")
    eligible = np.isfinite(delta[fit]).sum(axis=0) >= 8
    variance = np.full(len(axis), -np.inf)
    variance[eligible] = np.nanvar(delta[fit][:, eligible], axis=0)
    chosen = np.argsort(-variance, kind="stable")[:min(512, int(eligible.sum()))]
    if not len(chosen):
        raise ValueError("No fit-supported response features")
    mask = np.isfinite(delta)
    target_lookup = {g: j for j, g in enumerate(axis)}
    if mode == "genetic":
        for i, gene in enumerate(target):
            j = target_lookup.get(gene)
            if j is not None:
                mask[i, j] = False
    delta[~mask] = np.nan
    pool = np.unique(index)
    if pool.min() < 0 or pool.max() >= len(base):
        raise ValueError("A target row refers to an unknown control")
    np.savez_compressed(out / "conditions.npz", base=x, perturbed=post, axes=np.arange(len(axis)),
                        condition=index, y=delta[:, chosen], response_axis=chosen, full_delta=delta,
                        full_delta_observed=mask, vocabulary=np.asarray(axis), held=~fit,
                        donor_held=donor_held, target_held=target_held,
                        donor=donor, target_id=target, context=frame.context.to_numpy(dtype=str),
                        **({"target": np.array([target_lookup[v] for v in target])} if mode == "genetic" else {}))
    frame.assign(fit=fit, donor_held=donor_held, target_held=target_held).to_csv(
        out / "condition_index.private.csv", index=False, lineterminator="\n")
    json_write(out / "controls.private.json", controls)
    result = {**receipt, "mode": mode, "conditions": len(records), "fit_conditions": int(fit.sum()),
              "held_conditions": int((~fit).sum()), "donor_held_conditions": int(donor_held.sum()),
              "donor_count": len(set(donor)), "fitting_donors": len(set(donor[fit])),
              "target_count": len(set(target)), "fitting_targets": len(set(target[fit])),
              "context_counts": dict(Counter(frame.context)), "control_profiles": len(pool),
              "modeled_response_features": len(chosen),
              "control_profiles_in_fit_and_donor_hold": len(set(index[fit]) & set(index[donor_held])),
              "fitting_target_in_genetic_target_hold": len(set(target[fit]) & set(target[target_held])),
              "units": "difference of log(1+CPM); structural non-coverage remains NaN",
              "sha256": file_digest(out / "conditions.npz")}
    json_write(out / "conditions.json", result)
    print(result)
    return result


def parse_h5(file, mapping, axis):
    import h5py

    with h5py.File(file, "r") as f:
        obs, x = f["obs"], f["X"]
        fields = ("donor", "cell_type", "cytokine", "bc1_well", "sample", "psbulk_n_cells", "psbulk_counts")
        meta = pd.DataFrame({n: values(obs[n]) if n in obs else "" for n in fields})
        array = csr_matrix((x["data"][:], x["indices"][:], x["indptr"][:]), shape=tuple(x.attrs["shape"]))
        den = np.asarray(array.astype(np.float64).sum(axis=1)).ravel()
        if (array.data < 0).any():
            raise ValueError("Parse count layer contains negative counts")
        valid = (den > 0) & np.isclose(den, meta.psbulk_counts, rtol=1e-5)
        raw = np.log1p(array[valid].multiply((1e6/den[valid])[:, None]).toarray())
        genes = np.asarray([mapping.get(g, g) for g in indexed(f["var"])])
    unique = ~pd.Index(genes).duplicated(keep=False)
    return meta.loc[valid], align(raw[:, unique], genes[unique], axis), int((~valid).sum())


def fetch_parse(manifest, destination, member_pattern, workers):
    info = json.loads(manifest.read_text())
    use = re.compile(member_pattern)
    entries = [entry for entry in info["entries"] if entry["path"].startswith("pseudobulks/pbulk_")
               and use.fullmatch(Path(entry["path"]).name)]
    destination.mkdir(parents=True, exist_ok=True)

    def download(entry):
        path = destination / Path(entry["path"]).name
        if path.exists() and path.stat().st_size == entry["bytes"]:
            return path.name, None
        for attempt in range(3):
            try:
                with ZipFile(RemoteZip(info["url"], info["archive_bytes"])) as source:
                    member = source.getinfo(entry["path"])
                    if member.file_size != entry["bytes"] or f"{member.CRC:08x}" != entry["crc32"]:
                        raise ValueError(f"Public Parse ZIP has changed: {member.filename}")
                    temporary = path.with_suffix(".partial")
                    temporary.write_bytes(source.read(member))
                    temporary.replace(path)
                return path.name, None
            except (OSError, RuntimeError) as exc:
                if attempt == 2:
                    return path.name, type(exc).__name__

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = dict(pool.map(download, entries))
    summary = {"requested": len(entries), "downloaded": sum(x is None for x in results.values()),
               "failed": {n: cause for n, cause in results.items() if cause}}
    json_write(destination / "download.json", summary)
    print(summary)


def parse_pbmc(source, manifest, annotation, axis, out):
    info = json.loads(manifest.read_text())
    mapping = gene_map(annotation)
    archive = ZipFile(source) if source.is_file() else None
    files = {}
    for item in info["entries"]:
        name = item["path"]
        if not name.startswith("pseudobulks/pbulk_") or not name.endswith(".h5ad"):
            continue
        local = source / Path(name).name
        if archive is not None or local.is_file():
            files[name] = (item, local)
    def read(name):
        item, local = files[name]
        if archive:
            data = archive.read(name)
        else:
            data = local.read_bytes()
        if len(data) != item["bytes"] or f"{zlib.crc32(data):08x}" != item["crc32"]:
            raise ValueError(f"Source member differs from the pinned Parse ZIP: {name}")
        return parse_h5(io.BytesIO(data), mapping, axis)
    base, treatment, records, control_index, controls = [], [], [], {}, []
    excluded = Counter()
    for name in sorted(n for n in files if n.endswith("_PBS.h5ad")):
        meta, expr, bad_denominators = read(name)
        excluded["invalid_count_denominator"] += bad_denominators
        for i, row in enumerate(meta.itertuples(index=False)):
            if str(row.cytokine) != "PBS":
                raise ValueError("Declared Parse control was not PBS")
            group = (row.donor, row.cell_type)
            if row.psbulk_n_cells < 8:
                continue
            if group in control_index:
                raise ValueError("Multiple PBS groups with the same identity")
            control_index[group] = len(base)
            base.append(expr[i])
            controls.append({"sample": row.sample, "donor": row.donor, "context": row.cell_type,
                             "cells": row.psbulk_n_cells, "well": row.bc1_well})
    for name in sorted(n for n in files if not n.endswith("_PBS.h5ad")):
        meta, expr, bad_denominators = read(name)
        excluded["invalid_count_denominator"] += bad_denominators
        for i, row in enumerate(meta.itertuples(index=False)):
            group = (row.donor, row.cell_type)
            if group not in control_index or row.psbulk_n_cells < 8:
                excluded["insufficient_cell_count_or_control"] += 1
                continue
            records.append({"condition_id": f"{row.cell_type}|{row.sample}", "donor": f"Parse10M/{row.donor}",
                            "context": row.cell_type, "target": row.cytokine, "control_index": control_index[group],
                            "treatment_cells": row.psbulk_n_cells, "well": row.bc1_well, "time_hours": 24})
            treatment.append(expr[i])
    if archive:
        archive.close()
    return write_conditions(out, base, treatment, records, controls, axis, {
        "study": "Parse 10M PBMC", "tier": "B", "license": "CC-BY-NC-4.0",
        "source": info["url"], "study_url": "https://www.parsebiosciences.com/datasets/10-million-human-pbmcs-in-a-single-experiment/",
        "verified_members_used": len(files), "archived_members": len(info["entries"]),
        "matching": "Non-pooled same donor and annotated cell type, PBS treatment",
        "released_analyte": "author pseudobulk count matrix", "excluded": dict(excluded),
        "clinical_held_alias_scope": "Source-specific healthy anonymous PBMC donor IDs with no shared clinical ID space."
    }, "chemical")


def geo_libraries(soft):
    rows = {}
    for chunk in soft.read_text().split("^SAMPLE = ")[1:]:
        lines = chunk.splitlines()
        library = [l.split(": ", 1)[1] for l in lines if l.startswith("!Sample_description = Library name: ")]
        if len(library) != 1:
            continue
        fields = {"GSM": lines[0]}
        for l in lines:
            if l.startswith("!Sample_characteristics_ch1 = "):
                k, sep, v = l.split(" = ", 1)[1].partition(": ")
                if sep:
                    fields[k] = v
        if library[0] in rows:
            raise ValueError("A GEO library name resolved to multiple samples")
        rows[library[0]] = fields
    return rows


def cd4(geo, soft, annotation, axis, out):
    lookup = geo_libraries(soft)
    symbols = gene_map(annotation)
    grouped = defaultdict(list)
    targets = set(axis)
    receipts = {}
    rejected = Counter()
    pattern = re.compile(r"^(IL10IL21|Tact_cluster|Th1Th2)_validation_(Diff\d+)_Donor[^_]+(_Stim\d+hr_Rep\d+)?_")
    for file in sorted(geo.glob("*.csv.gz")):
        if not any(x in file.name for x in ("IL10IL21_", "Tact_cluster_", "Th1Th2_")):
            continue
        x = pd.read_csv(file, usecols=lambda c: c == "gene_id" or c.endswith("_cpm"))
        if x.gene_id.duplicated().any():
            raise ValueError("Repeated Ensembl gene ID in CD4 source")
        key_columns = [c for c in x if c.endswith("_cpm")]
        val = x[key_columns].to_numpy(np.float32).T
        if np.isinf(val).any() or np.nanmin(val) < 0:
            raise ValueError("Bad source CD4 CPM")
        data = align(np.log1p(val), x.gene_id, axis)
        for i, col in enumerate(key_columns):
            name = col.removesuffix("_cpm")
            record = lookup.get(name)
            m = pattern.match(name)
            if not record or not m or not record.get("donor id") or not record.get("treatment"):
                rejected["unresolved_GEO_or_design"] += 1
                continue
            donor = record["donor id"]
            exp, batch, times = m.groups()
            polarity = name.rsplit("_", 1)[-1] if exp == "Th1Th2" else ""
            if exp == "Th1Th2" and polarity not in ("Th1", "Th2", "non"):
                rejected["unresolved_polarization"] += 1
                continue
            perturb = record["experimental perturbation"]
            control = "non-targeting control" in perturb.lower()
            match = re.search(r"knockdown of ([^ ]+)", perturb)
            gene = symbols.get(match[1], "") if match else ""
            if not control and gene not in targets:
                rejected["unresolved_target"] += 1
                continue
            context = f"{exp}|{record['treatment']}|{polarity}"
            group = donor, exp, batch, times or "", record["treatment"], polarity
            grouped[group].append((record["GSM"], control, gene, data[i], context))
        receipts[file.name] = file_digest(file)
    base, treatment, pairs, controls = [], [], [], []
    seen = set()
    for group, rows in sorted(grouped.items()):
        donor = group[0]
        negative = []
        available = defaultdict(list)
        for gsm, control, gene, x, context in rows:
            if gsm in seen:
                raise ValueError("Repeated CD4 library in source releases")
            seen.add(gsm)
            if control:
                negative.append((gsm, x))
            else:
                available[gene].append((gsm,x))
        if not negative:
            rejected["no_matched_ntc"] += sum(len(v) for v in available.values())
            continue
        if not available:
            continue
        ctrl = len(base)
        base.append(average_arrays([x for _, x in negative]))
        controls.append({"group": group, "ntc_GSMs":[gsm for gsm, _ in negative]})
        for gene, reps in sorted(available.items()):
            pairs.append({"condition_id": "|".join((*group,gene)), "donor": f"CD4/{donor}", "context": context,
                          "target": gene, "control_index": ctrl, "treatment_GSMs": ";".join(gsm for gsm, _ in reps)})
            treatment.append(average_arrays([x for _,x in reps]))
    return write_conditions(out, base, treatment, pairs, controls, axis, {
        "study": "GSE314342", "tier": "A", "license": "CZI study release MIT (see author Data Sharing README)",
        "source": "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE314342",
        "design": "Arrayed validation experiments; genome-scale pooled perturbation matrices are separate",
        "matching": "Exact source library to GSM; same donor, design, assay batch, stimulus/time and polarization",
        "asset_sha256": receipts, "GEO_metadata_sha256": file_digest(soft), "excluded": dict(rejected)
    }, "genetic")


def average_arrays(arrays):
    values_ = np.asarray(arrays)
    count = np.isfinite(values_).sum(0)
    return np.divide(np.nansum(values_, axis=0), count, out=np.full(values_.shape[1], np.nan, np.float32), where=count>0)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("parse", "cd4", "fetch-parse"))
    for item in ("source", "metadata", "axis", "annotation", "out"):
        p.add_argument(f"--{item}", type=Path)
    p.add_argument("--member-pattern")
    p.add_argument("--workers", type=int, default=6)
    c = p.parse_args()
    os.umask(0o077)
    if c.mode == "fetch-parse":
        if not (c.metadata and c.out and c.member_pattern):
            p.error("fetch-parse requires --metadata, --out and --member-pattern")
        fetch_parse(c.metadata, c.out, c.member_pattern, c.workers)
        return
    if not all((c.source, c.metadata, c.axis, c.annotation, c.out)):
        p.error("preparation requires --source, --metadata, --axis, --annotation and --out")
    axis = json.loads(c.axis.read_text())["bulk_axis"]
    method = parse_pbmc if c.mode == "parse" else cd4
    method(c.source, c.metadata, c.annotation, axis, c.out)


if __name__ == "__main__":
    main()
