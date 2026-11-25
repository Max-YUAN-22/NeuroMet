"""Import measured CMUH pmol values after verifying the original prediction lock."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from data_pipeline.download import file_digest
from metacompass.metabolic_cmuh_forecasts import PANEL, read_json
from metacompass.metabolic_cmuh_score import prediction_inputs
from scripts.metabolic_cmuh_audit import CROSSWALK_SHA256


SOURCE = "https://www.metabolomicsworkbench.org/rest/study/study_id/ST005107/mwtab/txt"
HEADER_SHA256 = "d9c812042496b84bc2bbbb1ded364a9fee340527d2c81dc8eb0560ac7f1dfc21"
ARCHIVED_SCOPE = "058ff5f98675dd12005637522ae6da6e416bac35ba6dd538bbcd63aa7deeaad6"
START = "MS_METABOLITE_DATA_START"
END = "MS_METABOLITE_DATA_END"


def read_structure(stream):
    lines = []
    for line in stream:
        if line.rstrip("\r\n") == START:
            break
        lines.append(line)
        if len(lines) > 3000:
            raise ValueError("Missing Workbench data block sentinel")
    header = "".join(lines)
    if hashlib.sha256(header.encode()).hexdigest() != HEADER_SHA256:
        raise ValueError("Workbench deposit metadata differs from the audited pmol release")
    samples = stream.readline().rstrip("\r\n").split("\t")
    factors = stream.readline().rstrip("\r\n").split("\t")
    if (samples[0] != "Samples" or factors[0] != "Factors" or len(samples) != len(factors)
            or len(samples[1:]) != len(set(samples[1:])) or "" in samples[1:]):
        raise ValueError("Unexpected Workbench sample or factor header")
    return samples[1:]


def extract_measured(stream, columns_by_sample, name_by_target, samples, targets):
    columns = read_structure(stream)
    if len(columns) != len(columns_by_sample) or set(columns) != set(columns_by_sample.values()):
        raise ValueError("Workbench sample columns differ from the author crosswalk")
    lookup = {name: i for i, name in enumerate(columns)}
    positions = [lookup[columns_by_sample[sample]] for sample in samples]
    names = {name_by_target[target]: j for j, target in enumerate(targets)}
    if len(names) != len(targets):
        raise ValueError("Locked lipid names are not one-to-one")
    values = np.full((len(samples), len(targets)), np.nan)
    found = set()
    for line in stream:
        line = line.rstrip("\r\n")
        if line == END:
            break
        name, _, cells = line.partition("\t")
        if name not in names:
            continue
        parts = cells.split("\t")
        if name in found or len(parts) != len(columns):
            raise ValueError(f"Repeated or malformed measured lipid row: {name}")
        found.add(name)
        for i, col in enumerate(positions):
            value = parts[col].strip()
            if value:
                amount = float(value)
                if not np.isfinite(amount) or amount < 0:
                    raise ValueError(f"Invalid measured pmol in {name}")
                values[i, names[name]] = amount
    else:
        raise ValueError("Truncated Workbench metabolite data block")
    if found != set(names):
        raise ValueError("The Workbench table is missing a locked lipid feature")
    return values, np.isfinite(values)


def import_workbench(lock, eligibility, crosswalk, mwtab, out):
    if out.exists():
        raise FileExistsError(out)
    receipt, samples, _, _, targets, _ = prediction_inputs(lock)
    if receipt["scope_sha256"] != ARCHIVED_SCOPE or receipt["inputs_sha256"]["eligibility"] != file_digest(eligibility):
        raise ValueError("Official outcomes require the original v1.2 prediction lock and its eligibility audit")
    audit = read_json(eligibility)["frozen_lipid_coordinate_candidates"]
    names = {row["refmet_id"]: row["cmuh_submitted_name"] for row in audit["records"]
             if row["panel"] == PANEL and row["same_reported_adduct"] and row["ontology_polarity_agrees"]
             and row["formula_agrees"] and row["submitted_composition_agrees"]}
    if set(names) != set(targets) or set(targets) != set(audit["same_reported_adduct_refmet_ids"]):
        raise ValueError("The locked candidates differ from the audited assay crosswalk")
    if file_digest(crosswalk) != CROSSWALK_SHA256:
        raise ValueError("The author crosswalk differs from the audited release")
    with crosswalk.open(newline="") as stream:
        columns = {row["lipidomics_mb_sample_id"]: row["lipidomics_matrix_column"] for row in csv.DictReader(stream)
                   if row["has_lipidomics"] == "Y"}
    if not set(samples) <= columns.keys() or len(columns) != 168 or len(set(columns.values())) != len(columns):
        raise ValueError("Locked specimens cannot be linked to the audited Workbench columns")

    with mwtab.open(encoding="utf-8", newline="") as stream:
        values, observed = extract_measured(stream, columns, names, samples, targets)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp) / "outcome"
        stage.mkdir(mode=0o700)
        product = stage / "measured.npz"
        np.savez_compressed(product, sample=samples, refmet=targets, pmol=values, observed=observed)
        record = {"source": SOURCE, "unit": "pmol", "sha256": file_digest(product),
                  "observed_mask_provenance": "ST005107 AN008693 deposited numeric pmol cells, with blanks unobserved",
                  "workbench_mwtab_sha256": file_digest(mwtab), "workbench_header_sha256": HEADER_SHA256,
                  "lock_receipt_sha256": file_digest(lock / "completed.json"), "source_sha256": file_digest(Path(__file__))}
        (stage / "completed.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
        stage.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("lock", "eligibility", "crosswalk", "mwtab", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    import_workbench(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
