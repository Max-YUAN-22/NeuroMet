"""Build an audit-only, zero-dose-matched sci-Plex2 A549 response packet."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from data_pipeline.download import file_digest
from metacompass.expanded_v11_perturb import align
from metacompass.v71_data import json_write


def prepare(source, manifest, out):
    os.umask(0o077)
    out.mkdir(parents=True, exist_ok=True)
    names = ("cell.annotations.txt.gz", "gene.annotations.txt.gz", "pData.txt.gz", "hashSampleSheet.txt.gz", "UMI.count.matrix.gz")
    files = {name: next(source.glob("*" + name)) for name in names}
    cells = pd.read_csv(files[names[0]], sep="\t", header=None)[0]
    genes = pd.read_csv(files[names[1]], sep="\t", header=None)[0].str.replace(r"\.\d+(?=_|$)", "", regex=True)
    qc = pd.read_csv(files[names[2]], sep=r"\s+").set_index("Cell", verify_integrity=True).reindex(cells)
    wells = pd.read_csv(files[names[3]], sep="\t", header=None)[0]
    well_details = wells.str.extract(r"^(?P<compound>[^_]+)_(?P<dose>[\d.]+)_(?P<well>[A-Z]+\d+)$")
    if well_details.isna().any().any() or not cells.is_unique or not wells.is_unique:
        raise ValueError("Ambiguous author sci-Plex2 metadata")
    well_details["dose"] = well_details.dose.astype(float)
    well_index = pd.Index(wells).get_indexer(qc.top_oligo)
    keep = (well_index >= 0) & qc.qval.le(.01).to_numpy() & qc["n.umi"].ge(500).to_numpy()
    group = np.where(keep, well_index, -1)
    wells_sizes = np.bincount(group[keep], minlength=len(wells))
    counts = np.zeros((len(wells), len(genes)), dtype=np.int64)
    matrix_cells = np.zeros(len(cells), dtype=np.int64)
    for raw in pd.read_csv(files[names[4]], sep="\t", header=None, dtype=np.int32, chunksize=1_000_000):
        g, c, u = raw.to_numpy().T
        if g.min() < 1 or c.min() < 1 or g.max() > len(genes) or c.max() > len(cells) or u.min() <= 0:
            raise ValueError("Invalid sci-Plex2 author sparse axis")
        np.add.at(matrix_cells, c-1, u)
        slot = group[c-1]
        use = slot >= 0
        np.add.at(counts, (slot[use], g[use]-1), u[use])
    if not np.array_equal(matrix_cells, qc["n.umi"].to_numpy()):
        raise ValueError("Author per-cell counts disagree with the expression matrix")
    axis = json.loads(manifest.read_text())["bulk_axis"]
    good = (wells_sizes >= 8) & (counts.sum(1) > 0)
    gene_keep = ~genes.duplicated(keep=False).to_numpy()
    baseline, response, details = [], [], []

    def transform(vector):
        return align(np.log1p(1e6 * vector[gene_keep][None] / vector.sum()), genes[gene_keep], axis)[0]

    for compound, frame in well_details.groupby("compound"):
        ref = frame.index[(frame.dose.eq(0).to_numpy()) & good[frame.index]]
        if ref.empty:
            continue
        untreated = transform(counts[ref].sum(0))
        for index in frame.index[(frame.dose.gt(0).to_numpy()) & good[frame.index]]:
            baseline.append(untreated)
            response.append(transform(counts[index]) - untreated)
            details.append({"study":"GSM4150377", "cell_context":"A549", "compound":compound,
                            "dose_on_author_label":float(frame.loc[index, "dose"]), "original_well":str(wells.iloc[index]),
                            "control_wells":[str(wells.iloc[i]) for i in ref],"cells":int(wells_sizes[index])})
    delta = np.asarray(response, dtype=np.float32)
    if not len(delta):
        raise ValueError("No qualified same-compound zero-dose pairs")
    packet = out / "response_audit_only.npz"
    np.savez_compressed(packet, vocabulary=np.asarray(axis), base=np.asarray(baseline), delta=delta, observed=np.isfinite(delta),
                        held=np.ones(len(delta), dtype=bool))
    json_write(out / "measurements.private.json", details)
    receipt = {"source":"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM4150377", "role":"audit_only",
               "genes_on_frozen_axis":int(np.isfinite(delta).any(0).sum()), "cells_in_author_matrix":len(cells),
               "cells_passing_hash_and_count_QC":int(keep.sum()), "matched_treated_wells":len(details),
               "fitting_conditions":0,"treated_wells_by_compound":dict(Counter(d["compound"] for d in details)),
               "control_rule":"Author well hash, A549, same compound zero-dose wells. Raw sum-CPM, one row per well.",
               "source_files_sha256": {file.name: file_digest(file) for file in files.values()}, "packet_sha256":file_digest(packet)}
    json_write(out / "audit.json", receipt)
    return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "manifest", "out"):
        p.add_argument(f"--{name}", type=Path, required=True)
    print(prepare(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
