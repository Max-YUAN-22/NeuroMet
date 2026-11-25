"""Recover published dimensions and build a four-cohort RNA-only input manifest."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from data_pipeline.download import file_digest
from metacompass.metabolic_external_audit import RENAL, header, resolved_donor, rows
from metacompass.v71_data import json_write


def audit_dimensions(workbook):
    from kneed import KneeLocator
    from openpyxl import load_workbook

    result = {}
    grid = np.arange(1, 352, 10)
    with workbook.open("rb") as stream:
        book = load_workbook(stream, read_only=True, data_only=True)
        try:
            # Extended Data Fig. 1a consists only of aggregate CV MAE entries.
            entries = list(book["Figure S1a"].values)
        finally:
            book.close()
    for i, study in enumerate(RENAL):
        j = 4 * i
        if entries[0][j] != study or entries[1][j:j+3] != ("n_dims", "fold", "mae"):
            raise ValueError("Unexpected author's MAE sheet schema")
        records = {(int(d), int(f)): float(v) for row in entries[2:]
                   for d, f, v in (row[j:j+3],) if d is not None}
        expected = {(d, f) for d in grid for f in range(10)}
        if set(records) != expected or sum(row[j] is not None for row in entries[2:]) != len(records):
            raise ValueError("Missing or repeated dimension/fold")
        means = np.array([[records[d,f] for f in range(10)] for d in grid]).mean(axis=1)
        knee = KneeLocator(grid, means, curve="convex", direction="decreasing").knee
        if knee is None:
            raise ValueError("Author Kneedle could not locate a dimension")
        result[study] = {"dimension": int(knee), "minimum_mae_dimension": int(grid[means.argmin()]),
                         "mean_mae_at_knee": float(means[grid == knee][0]), "fold_grid_rows": len(records)}
    return result


def extra_identity_audit(tang, golkaram, cohort_rows):
    from openpyxl import load_workbook

    def norm(value):
        return str(value or "").strip().casefold().replace(".", "-")

    unknown = [r for k in ("RC18","RC20") for r in cohort_rows[k] if not resolved_donor(r)]
    summary = {}
    exact_names = {norm(r["RNAID"]) for r in unknown}
    workbook = load_workbook(tang, read_only=True, data_only=True)
    try:
        for sheet, column in (("WTS Sample Batch Info", "Sample ID"), ("WES Sample Batch Info", "Sample"),
                              ("Multiregion Patients Sampling", "RNA ID")):
            values = workbook[sheet].values
            i = next(values).index(column)
            ids = {norm(r[i]) for r in values}
            summary[sheet] = {"unresolved_rna_key_matches": len(exact_names & ids),
                              "new_donor_confirmations": 0}
    finally:
        workbook.close()
    if golkaram:
        supplement = load_workbook(golkaram, read_only=True, data_only=True)
        try:
            sheet = supplement["Table S3 (WTS related gene sig)"]
            data = sheet.iter_rows(min_row=4,max_col=6,values_only=True)
            fields=next(data)
            i,j,k=(fields.index(name) for name in ("Sample","Patient_ID","Sample_Type"))
            lookup=defaultdict(set)
            for row in data:
                if row[i] and row[j]:
                    lookup[norm(row[i])].add((norm(row[j]),norm(row[k])))
        finally:
            supplement.close()
        anchor, reverse = defaultdict(set), defaultdict(set)
        all_rc = [r for study in ("RC18","RC20") for r in cohort_rows[study]]
        for row in all_rc:
            hits=lookup.get(norm(row["RNAID"]),set())
            if resolved_donor(row) and len(hits)==1:
                donor,tissue=next(iter(hits))
                if tissue==norm(row["TN"]):
                    anchor[donor].add(row["donor"])
                    reverse[row["donor"]].add(donor)
        recovered = Counter()
        withheld = Counter()
        for row in unknown:
            hits=lookup.get(norm(row["RNAID"]),set())
            if len(hits)!=1:
                continue
            donor,tissue=next(iter(hits))
            linked=anchor[donor]
            if "conflict" in row["donor_evidence"].lower():
                withheld[row["study"]]+=1
                continue
            if len(linked)==1 and tissue==norm(row["TN"]):
                canonical=next(iter(linked))
                if reverse[canonical]=={donor}:
                    row["donor"]=canonical
                    row["donor_evidence"]="Golkaram S3 exact RNA specimen and tissue, donor alias anchored by Tang"
                    recovered[row["study"]]+=1
        summary["Golkaram public Table S3"]={
            "unresolved_rna_key_matches":len(exact_names & set(lookup)),
            "anchored_donor_aliases":sum(len(v)==1 and reverse[next(iter(v))]=={k}
                                         for k,v in anchor.items()),
            "new_donor_confirmations_by_study":dict(recovered),
            "matching_rna_with_unresolved_assay_conflict":dict(withheld),
            "sha256":file_digest(golkaram)}
    return summary


def build(renal, author_map, exposure, figure, tang, golkaram, zenodo, out):
    out.mkdir(parents=True, exist_ok=False, mode=0o700)
    source = rows(author_map)
    exposures = rows(exposure, "\t")
    cohort_rows={study:[r for r in exposures if r["source"]=="UnitedMet" and r["study"]==study]
                 for study in RENAL}
    identity_evidence=extra_identity_audit(tang,golkaram,cohort_rows)
    assay_columns, rna, studies = {}, {}, {}
    for study, suffix in RENAL.items():
        records=cohort_rows[study]
        keyed = {r["RNAID"]: r for r in records}
        author = {r["RNAID"]: r["MetabID"] for r in source if r["sub_dir"] == study}
        if len(keyed) != len(records) or author != {k:v["MetabID"] for k,v in keyed.items()}:
            raise ValueError(f"Prior crosswalk differs from author cohort {study}")
        path = renal/f"matched_tpm_{study}.csv"
        gene_names = header(path)
        # Match the author's pandas CSV loader, including suffixed duplicate names.
        duplicates=len(gene_names)-len(set(gene_names))
        x = pd.read_csv(path, index_col=0)
        if list(x.index.astype(str)) != list(author):
            raise ValueError(f"RNA order differs from author metadata for {study}")
        rna[study] = x.loc[:,x.notna().any() & x.ne(0).any()]
        # The assay reader stops after the first CSV row. Never decode numerical labels here.
        assay_columns[study] = set(header(renal/f"matched_Harmonized_{suffix}.csv"))
        confirmed = [r for r in records if resolved_donor(r)]
        studies[study] = {"author_specimens": len(records), "resolved_specimens": len(confirmed),
            "resolved_donors": len({r["donor"] for r in confirmed}),
            "unresolved": dict(Counter(r["donor_evidence"] for r in records if not resolved_donor(r))),
            "historical_v3_benchmark_specimens": sum(bool(r["v3_unitedmet_actual"]) for r in records),
            "historical_v4_query_specimens": sum(r["v4_unitedmet_query"].lower()=="true" for r in records),
            "v6_locked_query_specimens": sum(r["v6_locked_external"].lower()=="true" for r in records),
            "recorded_v1p2_fit_and_upstream_hits": {k:sum(bool(r[k]) for r in records)
               for k in ("v3_upstream","v6_upstream","existing_rna_cohorts","existing_donor_folds")},
            "rna_sha256": file_digest(path), "duplicate_raw_rna_header_names":duplicates}
    genes = sorted(set.intersection(*(set(x.columns) for x in rna.values())))
    targets = sorted(set.union(*assay_columns.values()))
    seal = {}
    for study, x in rna.items():
        records = {r["RNAID"]: r for r in cohort_rows[study]}
        sample_keys = x.index.astype(str)
        encode = lambda x: hashlib.sha256(x.encode()).hexdigest()
        donors = [encode(records[k]["donor"]) if resolved_donor(records[k]) else "" for k in sample_keys]
        path = out/f"{study}.rna-only.npz"
        np.savez_compressed(path, x=x[genes].to_numpy(), genes=np.array(genes), study=np.array(study),
                            sample=np.array([encode(k) for k in sample_keys]), donor=np.array(donors),
                            target_axis=np.array(targets), assay_header_member=np.isin(targets, sorted(assay_columns[study])))
        seal[study] = file_digest(path)
        reference = set.union(*(v for k,v in assay_columns.items() if k != study))
        studies[study].update(assay_header_columns=len(assay_columns[study]),
                              reference_common_header_columns=len(assay_columns[study] & reference),
                              query_only_header_columns=len(assay_columns[study] - reference),
                              post_filter_study_rna_columns=x.shape[1])
    resolved = {k:{r["donor"] for r in v if resolved_donor(r)} for k,v in cohort_rows.items()}
    archive = json.loads(zenodo.read_text())
    return {"protected_assay_values_read": 0, "cohorts": studies,
        "gene_intersection_post_author_filter": len(genes), "union_assay_headers": len(targets),
        "resolved_cross_cohort_donor_intersections": {f"{a}:{b}":len(resolved[a]&resolved[b]) for a,b in combinations(RENAL,2)},
        "dimension_source": "Extended Data Fig. 1a, author aggregate MAE sheet, Kneedle 0.8.5",
        "dimension_workbook_sha256": file_digest(figure), "latent_dimensions": audit_dimensions(figure),
        "archive_declared_license": archive["metadata"].get("license"),
        "archive_declared_checksums": {f["key"]:f["checksum"] for f in archive["files"]},
        "author_map_sha256": file_digest(author_map), "private_crosswalk_sha256": file_digest(exposure),
        "additional_identity_source_sheets": identity_evidence,
        "sealed_rna_only_packet_sha256":seal, "source_sha256": file_digest(Path(__file__))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("renal", "author-map", "exposure", "figure", "tang", "golkaram", "zenodo", "out"):
        parser.add_argument(f"--{name}", type=Path, required=name!="golkaram")
    args = parser.parse_args()
    os.umask(0o077)
    json_write(args.out/"audit.json", build(**vars(args)))


if __name__ == "__main__":
    main()
