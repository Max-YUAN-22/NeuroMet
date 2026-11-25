"""Load the official GPSAdb bulk release, audit exact controls, and exclude protected cell-line aliases."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
import pandas as pd

from data_pipeline.download import file_digest
from metacompass.expanded_registry import key
from metacompass.expanded_v11_perturb import align, write_conditions
from metacompass.v8_optimization import internal_donor_mask


def verified_zip(directory, item):
    path = directory / item["key"]
    if not path.is_file():
        return None
    with path.open("rb") as f:
        actual = hashlib.file_digest(f, "md5").hexdigest()
    if path.stat().st_size != item["size"] or actual != item["checksum"].removeprefix("md5:"):
        raise ValueError(f"Corrupt GPSAdb file: {path.name}")
    return path


def no_collision(frame, field, value):
    pairs = frame[[field, value]].dropna().drop_duplicates()
    return pairs.loc[~pairs[field].duplicated(keep=False)].set_index(field)[value].to_dict()


def run(directory, release, registry, models, prepared, out, holdout_corpus=(), prospective_panels=()):
    os.umask(0o077)
    source = json.loads(release.read_text())
    if source["id"] != 23585244 or source["metadata"]["license"]["id"] != "cc-by-4.0":
        raise ValueError("Unexpected GPSAdb release or terms")
    metadata = next(x for x in source["files"] if x["key"].endswith("metadata.zip"))
    with ZipFile(verified_zip(directory, metadata)) as archive:
        catalog = pd.read_csv(archive.open("metadata_detail_table.csv")).set_index("Dataset",verify_integrity=True)
        cells = pd.read_csv(archive.open("celline_annotation_table.csv"))
    depmap = pd.read_csv(models,dtype=str)
    dep_ach = no_collision(depmap,"ModelID","PatientID")
    dep_rrid = no_collision(depmap,"RRID","PatientID")
    by_cell = {}
    for cell, meta in cells.groupby("CellLineName"):
        donors = {dep_ach.get(r.DepmapModelID) for r in meta.itertuples()} | {dep_rrid.get(r.Cellosaurus) for r in meta.itertuples()}
        donors.discard(None)
        if len(donors) == 1:
            by_cell[cell] = f"depmap/{next(iter(donors))}"
    cross = pd.read_csv(registry.parent / "split_and_dedup.csv",dtype=str)
    held = set(cross.loc[cross.split.ne("fitting"),"canonical_donor_sha256"])
    held.update(pd.read_csv(registry / "protected_donors.csv").donor_sha256)
    for corpus in holdout_corpus:
        mapping = pd.read_csv(corpus / "split_and_dedup.csv", dtype=str)
        held.update(mapping.loc[mapping.split.ne("fitting"), "canonical_donor_sha256"])
        held.update(pd.read_csv(corpus / "registry/protected_donors.csv").donor_sha256)
    for panel in prospective_panels:
        with np.load(panel, allow_pickle=False) as packet:
            donors = np.asarray([key(x) for x in sorted(set(packet["donors"]))])
        outer = np.asarray([int(str(donor)[:2], 16) < 51 for donor in donors], dtype=bool)
        prospective_validation = outer | internal_donor_mask(donors, outer)
        held.update(donors[prospective_validation])
    axis=json.loads(prepared.read_text())["bulk_axis"]
    targets=set(axis)
    base, experiments, records, control_records = [],[],[],[]
    control_key = {}
    control_count_reference = {}
    obs_used = set()
    excluded = Counter()
    archive_receipt = []
    for item in sorted(source["files"],key=lambda x:x["key"]):
        if "-counts-" not in item["key"]:
            continue
        path = verified_zip(directory,item)
        if path is None:
            continue
        archive_receipt.append({"key":path.name,"md5":item["checksum"],"sha256":file_digest(path),"url":item["links"]["self"]})
        with ZipFile(path) as z:
            for name in sorted(n for n in z.namelist() if re.fullmatch(r"D\d+_metadata.csv",n)):
                dataset = name.removesuffix("_metadata.csv")
                if dataset not in catalog.index:
                    raise ValueError(f"Unknown official metadata row: {dataset}")
                annot = catalog.loc[dataset]
                gene = str(annot.pb_ENSEMBL)
                line = str(annot.CellLineName)
                donor = by_cell.get(line)
                if donor is None or gene not in targets:
                    excluded["unresolved_cell_alias" if donor is None else "unresolved_target"]+=1
                    continue
                samples = pd.read_csv(z.open(name),dtype=str).fillna("")
                study_field = "Experiment_group" if "Experiment_group" in samples else "GSE"
                if (not samples["sample"].is_unique or set(samples.group)!={"control","treat"}
                        or set(samples.celline)!={line}
                        or ("Dataset" in samples and set(samples.Dataset)!={dataset})
                        or len(set(samples[study_field])-{""}) != 1):
                    excluded["ambiguous_context_or_controls"]+=1
                    continue
                def ordered(role):
                    frame = samples.loc[samples.group.eq(role)].sort_values("sample")
                    return frame["sample"].tolist()
                fit_samples, ntc = ordered("treat"), ordered("control")
                if len(fit_samples)<2 or len(ntc)<2:
                    excluded["fewer_than_two_replicates"]+=1
                    continue
                condition = (donor,gene,str(annot.method),tuple(fit_samples),tuple(ntc))
                if condition in obs_used:
                    excluded["duplicate_treated_control_pair"]+=1
                    continue
                obs_used.add(condition)
                x = pd.read_csv(z.open(f"{dataset}_expression.csv"))
                if set(x.columns)-{"gene_id"} != set(fit_samples+ntc) or x.gene_id.duplicated().any():
                    excluded["count_axis_mismatch"]+=1
                    continue
                raw=x[fit_samples+ntc].to_numpy(np.float64).T
                if not np.isfinite(raw).all() or np.any(raw<0) or np.any(raw.sum(axis=1)<=0):
                    excluded["count_QC"]+=1
                    continue
                def pseudobulk(rows):
                    v=np.log1p(1e6*rows.sum(0)/rows.sum())
                    return align(v[None],x.gene_id,axis)[0]
                controls_raw = raw[len(fit_samples):]
                reference = pseudobulk(controls_raw)
                ctrl=(donor,tuple(ntc))
                indexed_counts = align(controls_raw, x.gene_id, axis)
                previous_counts = control_count_reference.get(ctrl)
                if previous_counts is not None:
                    both = np.isfinite(indexed_counts) & np.isfinite(previous_counts)
                    if not both.any() or not np.array_equal(indexed_counts[both], previous_counts[both]):
                        excluded["shared_control_counts_conflict"] += 1
                        continue
                else:
                    control_count_reference[ctrl] = indexed_counts
                normalization_key = (ctrl, hashlib.sha256(reference.tobytes()).hexdigest())
                index=control_key.get(normalization_key)
                if index is None:
                    index=len(base)
                    control_key[normalization_key]=index
                    base.append(reference)
                    control_records.append({"donor":donor,"source_samples":ntc,"contrast":dataset})
                experiments.append(pseudobulk(raw[:len(fit_samples)]))
                records.append({"condition_id":dataset,"donor":donor,"target":gene,"context":line,
                                "method":str(annot.method),"control_index":index,
                                "source_annotation": str(samples.get("DatasetName",samples[study_field]).iloc[0]),
                                "downstream_held":key(donor) in held,
                                "treatment_members": ";".join(fit_samples), "control_members": ";".join(ntc)})
    return write_conditions(out,base,experiments,records,control_records,axis,{
        "study":"GPSAdb 2026.10.22", "primary_source":"https://doi.org/10.5281/zenodo.23585244",
        "license":"CC-BY-4.0","tier":"A","released_matrices":len(catalog),
        "archives_used":len(archive_receipt),"source_archives":archive_receipt,
        "archives_available":sum("-counts-" in a["key"] for a in source["files"]),
        "source_metadata_sha256":file_digest(verified_zip(directory,metadata)),
        "downstream_exclusion_inputs": {"registered_split_sha256": file_digest(registry.parent / "split_and_dedup.csv"),
            "additional_split_sha256": [file_digest(c / "split_and_dedup.csv") for c in holdout_corpus],
            "new_panel_sha256": [file_digest(p) for p in prospective_panels]},
        "excluded":dict(excluded),"downstream_held_rows":sum(x["downstream_held"] for x in records),
        "distinct_control_sample_sets":len(control_count_reference),
        "ENCODE_annotated_conditions":sum(bool(re.search(r"ENCODE|ENCSR|ENCLB|ENCS?FF", x["source_annotation"], re.I))
                                           for x in records),
        "control_normalization":"Shared original control counts must agree on overlapping model genes. Each contrast keeps its original matrix coverage and denominator.",
        "true_control_definition":"Study-defined control group, identical cell-line identity and curated contrast."
    },"genetic")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("directory","release","registry","models","prepared","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--holdout-corpus", type=Path, action="append", default=[])
    p.add_argument("--prospective-panels", type=Path, nargs="*", default=[])
    run(**vars(p.parse_args()))


if __name__=="__main__":
    main()
