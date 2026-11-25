"""Audit the authors' SH-HCC archive without reading metabolite intensities."""

import argparse
from collections import Counter, defaultdict
from io import BytesIO
import json
from pathlib import Path
import re
from zipfile import ZipFile

import pandas as pd
from openpyxl import load_workbook

from metacompass.expanded_renal import digest


RELEASE_MD5 = "e97fc95fb6881a6c526e5f253f8a46d8"
ASSAYS = {
    "primary_metabolism": ("data", 9),
    "biogenic_amines": ("Data", 10),
    "lipidomics": ("Data", 9),
}


def audit(path, probe_rna=None):
    if digest(path, "md5") != RELEASE_MD5:
        raise ValueError("Expected the pinned SH-HCC v_1.5 release")
    with ZipFile(path) as release:
        members = {Path(name).name: name for name in release.namelist() if "/raw_data/" in name}
        metadata = load_workbook(BytesIO(release.read(members["sample_list.xlsx"])), read_only=True, data_only=True)
        with release.open(members["transcriptomics_counts.txt"]) as stream:
            rna_header = stream.readline().decode().rstrip().split("\t")
        rna = {int(match[1]) for name in rna_header if (match := re.fullmatch(r"S(\d+)", name))}
        specimens = {}
        for row in metadata.active.iter_rows(min_row=2, max_col=5, values_only=True):
            sample, _, _, tissue, donor = row
            if sample is None:
                continue
            if sample in specimens or not isinstance(sample, int) or tissue not in {"Normal adjacent", "Cancerous"} or not donor:
                raise ValueError("Unexpected specimen metadata")
            specimens[sample] = str(donor), tissue
        metadata.close()
        if not rna <= specimens.keys():
            raise ValueError("RNA profiles lack specimen metadata")

        def groups(samples):
            grouped = defaultdict(list)
            for sample in sorted(samples):
                grouped[specimens[sample][0]].append(sample)
            return grouped

        def counts(samples):
            grouped = groups(samples)
            tissue = Counter(specimens[sample][1] for sample in samples)
            donor_tissues = [Counter(specimens[sample][1] for sample in ids) for ids in grouped.values()]
            exact_pairs = sum(pair == {"Normal adjacent": 1, "Cancerous": 1} for pair in donor_tissues)
            return {"specimens": len(samples), "donors": len(grouped),
                    "donors_with_both_tissues": sum(len(pair) == 2 for pair in donor_tissues),
                    "single_pair_donors": exact_pairs,
                    "specimens_by_tissue": dict(tissue)}

        panel_samples, formats = {}, {}
        for panel, (sheet, header_row) in ASSAYS.items():
            workbook = load_workbook(BytesIO(release.read(members[f"metabolomics_{panel}.xlsx"])),
                                     read_only=True, data_only=True)
            worksheet = workbook[sheet]
            header = next(worksheet.iter_rows(min_row=header_row, max_row=header_row, values_only=True))
            labels = [int(label) for label in header if str(label).isdigit() and int(label) in specimens]
            if len(set(labels)) != len(labels):
                raise ValueError(f"Duplicate specimen columns in {panel}")
            panel_samples[panel] = set(labels)
            formats[panel] = {**counts(rna & set(labels)), "assay_specimen_columns": len(labels),
                              "rows_after_header": worksheet.max_row - header_row}
            workbook.close()

        if probe_rna is not None:
            pair = next(ids for _, ids in sorted(groups(rna).items())
                        if Counter(specimens[sample][1] for sample in ids) == {"Normal adjacent": 1, "Cancerous": 1})
            columns = [f"S{sample}" for sample in pair]
            with release.open(members["transcriptomics_counts.txt"]) as stream:
                frame = pd.read_csv(stream, sep="\t", usecols=["gene_id", *columns], index_col="gene_id")
            frame[columns].T.set_axis([specimens[sample][1] for sample in pair]).to_csv(probe_rna)

    return {"archive_sha256": digest(path), "metadata": counts(set(specimens)), "rna": counts(rna),
            "rna_assay_overlap": formats, "all_modalities": counts(rna.intersection(*panel_samples.values()))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--probe-rna", type=Path)
    args = parser.parse_args()
    report = audit(args.archive, args.probe_rna)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
