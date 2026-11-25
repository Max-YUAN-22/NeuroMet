"""Assemble an isolated v8-compatible corpus from audited matrices and frozen holdouts."""
import argparse
import csv
from collections import Counter
import json
import os
from pathlib import Path
import re
import shutil
import tempfile

import numpy as np
from scipy.sparse import csr_matrix, save_npz

from data_pipeline.download import file_digest
from metacompass.expanded_registry import csv_write, key
from metacompass.v71_data import json_write
from metacompass.v8_optimization import internal_donor_mask


FIT_TIERS = {"A", "B"}
TASKS = {"abundance", "protein", "drug", "dependency"}
VALID_ID = re.compile(r"[a-zA-Z0-9_.-]+")


def align_expression(expression, genes, axis, unit):
    """Stage declared TPM or DepMap log2(TPM+1) for the existing training loader."""
    clean = [str(g).split(".")[0] for g in genes]
    if len(clean) != len(set(clean)) or expression.ndim != 2 or expression.shape[1] != len(clean):
        raise ValueError("Invalid RNA gene axis or repeated versionless Ensembl identifier")
    finite = np.isfinite(expression)
    if np.isinf(expression).any() or np.any(expression[finite] < 0):
        raise ValueError("Expression has infinite or negative values under a nonnegative RNA contract")
    if unit not in {"TPM", "log2_TPM_plus_1"}:
        raise ValueError(f"RNA unit not supported by the v8 bulk loader: {unit}")
    locate = {g: i for i, g in enumerate(clean)}
    overlap = [(j, locate[g]) for j, g in enumerate(axis) if g in locate]
    if not overlap:
        raise ValueError("No exact Ensembl coverage on the BulkFormer axis")
    dst, src = np.asarray(overlap).T
    aligned = np.full((len(expression), len(axis)), np.nan, np.float32)
    values = expression[:, src].astype(np.float32)
    aligned[:, dst] = np.log2(1 + values) if unit == "TPM" else values
    return aligned


def validate_packet(meta, data):
    if meta["tier"] not in FIT_TIERS or meta["role"] != "fit" or meta["task"] not in TASKS:
        raise ValueError("Only audited fit-eligible packets with v8-compatible modalities can enter training")
    if (meta["stage"] != "A5" or not meta["license_evidence"] or not meta["identity_evidence"]
            or meta["imputation"] != "none" or not meta["measured"]):
        raise ValueError("An admitted packet must document A5 eligibility, terms, identity and measured values")
    profile, donor, features, target = (data[n] for n in ("profiles", "donors", "features", "targets"))
    if (profile.ndim != 1 or donor.shape != profile.shape or features.ndim != 1
            or target.shape != (len(profile), len(features)) or not len(profile) or not len(features)
            or len(set(profile)) != len(profile) or len(set(features)) != len(features)
            or any(not str(x) for x in np.r_[profile, donor, features]) or np.isinf(target).any()):
        raise ValueError("Invalid label packet dimensions, identities or measured values")
    if "rna" not in data and not meta.get("uses_registered_rna"):
        raise ValueError("A label-only packet needs explicit reuse of registered RNA")


def pack(base, legacy_assays, registry, ledger, packets, perturbation, destination, academic=False,
         evidence=None, version="MetaCOMPASS_Expanded_Corpus_v1"):
    os.umask(0o077)
    destination = destination.resolve()
    if destination.exists():
        raise FileExistsError(f"Use a new release directory: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".build-expanded-") as tmp:
        work = Path(tmp) / "release"
        work.mkdir()
        summary = build_in(work, base, legacy_assays, registry, ledger, packets, perturbation, academic, evidence or {}, version)
        work.rename(destination)
    return summary


def build_in(work, base, legacy_assays, registry, ledger, packets, perturbation, academic, evidence, version):
    nested_release = version.endswith(("_v1.1", "_v1.2"))
    parent_inventory = legacy_assays.parent / "data_inventory.json"
    expanding_v12 = version.endswith("_v1.2")
    historical_perturbations = set(json.loads(parent_inventory.read_text())["perturbation"]) if expanding_v12 else set()
    prepared = work / "prepared"
    assays = work / "assays"
    sparse = work / "sparse"
    for path in (prepared, assays, sparse, work / "perturbation", work / "registry"):
        path.mkdir()
    frozen = json.loads((registry / "freeze.json").read_text())
    old = json.loads((base / "manifest.json").read_text())
    if frozen["legacy_manifest_sha256"] != file_digest(base / "manifest.json"):
        raise ValueError("Registered legacy manifest does not match input")
    for name, expected in (old["sha256"] | {"split.npz": frozen["legacy_split_sha256"]}).items():
        if file_digest(base / name) != expected:
            raise ValueError(f"Changed legacy artifact: {name}")
    for name, expected in frozen["artifacts"].items():
        if file_digest(registry / name) != expected:
            raise ValueError(f"Changed identity or holdout artifact: {name}")
        shutil.copyfile(registry / name, work / "registry" / name)
    shutil.copyfile(registry / "freeze.json", work / "registry" / "freeze.json")
    with (registry / "protected_donors.csv").open(newline="") as source:
        protected = {row["donor_sha256"] for row in csv.DictReader(source)}
    with np.load(base / "split.npz", allow_pickle=False) as f:
        profiles, donors, held = (f[n].tolist() for n in ("row", "donor", "held"))
    profile_rows = {p: i for i, p in enumerate(profiles)}
    donor_held = {d: h for d, h in zip(donors, held, strict=True)}
    n_old = len(profiles)
    legacy_rule = {"excluded_inherited_panels": {
        "CCLE__abundance": "Original screening endpoint in old corpus uses the Broad imputed matrix.",
        "CCLE_TMT": "Repository protein matrix data-use terms remain unverified for expanded fitting."
    }}
    plans = []
    added_rna = []
    raw_links = []
    for path in sorted(packets):
        name = path.stem
        if not VALID_ID.fullmatch(name):
            raise ValueError(f"Invalid panel identifier: {name}")
        meta = json.loads(path.with_suffix(".json").read_text())
        if meta["tier"] == "B" and not academic:
            raise ValueError(f"Academic-only packet requires an explicit separate release: {name}")
        if meta.get("packet_sha256") != file_digest(path):
            raise ValueError(f"Missing or changed packet checksum: {path}")
        with np.load(path, allow_pickle=False) as f:
            validate_packet(meta, f)
            raw_profiles, raw_donors, features, values = (f[k] for k in ("profiles", "donors", "features", "targets"))
            rna = align_expression(f["rna"], f["genes"], old["bulk_axis"], meta["rna_unit"]) if "rna" in f else None
            reuse = f["reuse_rna"] if "reuse_rna" in f else np.zeros(len(raw_profiles), bool)
            if reuse.shape != (len(raw_profiles),) or (reuse.any() and not meta.get("uses_registered_rna")):
                raise ValueError(f"Invalid registered RNA reuse declaration in {name}")
            anchors = f["gene_anchor"] if "gene_anchor" in f else np.full((len(features), 1), -1, np.int64)
        if rna is not None and len(rna) != len(raw_profiles):
            raise ValueError(f"Misaligned RNA rows in {name}")
        counters = Counter()
        rows, labels = [], []
        for i, (profile, donor) in enumerate(zip(raw_profiles, raw_donors, strict=True)):
            d = key(str(donor))
            if d in protected:
                counters["protected"] += 1
                continue
            p = key(f"{donor}/{profile}")
            row = profile_rows.get(p)
            if row is None:
                if reuse[i]:
                    raise ValueError(f"Verified registered profile is missing in {name}")
                if rna is None:
                    counters["unmatched_rna"] += 1
                    continue
                if np.isfinite(rna[i]).mean() < max(old["coverage_floors"]):
                    counters["low_coverage"] += 1
                    continue
                row = len(profiles)
                profile_rows[p] = row
                profiles.append(p)
                donors.append(d)
                # Keep a known donor's outer assignment. New donors use a fixed, identity-level holdout.
                held.append(donor_held.setdefault(d, int(d[:2], 16) < 51))
                added_rna.append(rna[i])
            elif rna is not None and not reuse[i]:
                reference = (np.load(base / "bulk.npy", mmap_mode="r")[row] if row < n_old
                             else added_rna[row-n_old])
                if not np.array_equal(rna[i], reference, equal_nan=True):
                    raise ValueError(f"Profile aliases identify different RNA measurements in {name}")
            if np.isfinite(values[i]).any():
                rows.append(row)
                labels.append(values[i])
                raw_links.append({"panel": name, "profile_id": profile, "canonical_donor": donor, "rna_row": row})
        if not rows:
            raise ValueError(f"No retained, measured labels in supplied fit packet {name}")
        plans.append((name, np.asarray(rows), np.asarray(labels, np.float32), anchors, features, meta, dict(counters)))
    profiles, donors, held = np.asarray(profiles), np.asarray(donors), np.asarray(held)
    protected_mask = np.isin(donors, list(protected))
    held |= protected_mask
    if set(donors[held]) & set(donors[~held]):
        raise ValueError("A canonical donor crosses the expanded outer partition")
    bulk = np.load(base / "bulk.npy", mmap_mode="r")
    gem = np.load(base / "gem.npy", mmap_mode="r")
    gem_idx = {g: i for i, g in enumerate(old["bulk_axis"])}
    indexes = [(i, gem_idx[g]) for i, g in enumerate(old["genes"]) if g in gem_idx]
    out_bulk = np.lib.format.open_memmap(prepared / "bulk.npy", mode="w+", dtype=np.float32,
                                        shape=(len(profiles), bulk.shape[1]))
    out_gem = np.lib.format.open_memmap(prepared / "gem.npy", mode="w+", dtype=np.float32,
                                       shape=(len(profiles), gem.shape[1]))
    out_bulk[:n_old] = bulk
    out_gem[:n_old] = gem
    if added_rna:
        out_bulk[n_old:] = added_rna
        out_gem[n_old:] = np.nan
        dst, src = np.asarray(indexes).T
        out_gem[n_old:, dst] = out_bulk[n_old:, src]
    mask = np.lib.format.open_memmap(work / "rna_observed_bits.npy", mode="w+", dtype=np.uint8,
                                    shape=(len(donors), (bulk.shape[1] + 7) // 8))
    for start in range(0, len(donors), 128):
        mask[start:start+128] = np.packbits(np.isfinite(out_bulk[start:start+128]), axis=1, bitorder="little")
    del mask, out_bulk, out_gem
    np.savez_compressed(prepared / "split.npz", row=profiles, donor=donors, held=held)
    inner = internal_donor_mask(donors, held)
    fit = ~(inner | held)
    split = np.select([protected_mask, held, inner], ["reserved_external", "outer_development", "inner_validation"],
                      default="fitting")
    fields = ("rna_row", "profile_sha256", "canonical_donor_sha256", "split")
    csv_write(work / "split_and_dedup.csv", fields,
              (dict(zip(fields, vals, strict=True)) for vals in zip(range(len(profiles)), profiles, donors, split, strict=True)))
    csv_write(work / "registry" / "new_source_links.private.csv",
              ("panel", "profile_id", "canonical_donor", "rna_row"), raw_links)
    inventory = {}
    inherited_reserved = legacy_assays.parent / "reserved"
    if nested_release and inherited_reserved.is_dir():
        shutil.copytree(inherited_reserved, work / "reserved")

    def save_panel(directory, name, rows, y, task, features, anchors=None, extra=None):
        guarded = ~protected_mask[rows]
        rows, y = rows[guarded], y[guarded]
        finite = np.isfinite(y)
        observations = {}
        for group in ("fitting", "inner_validation", "outer_development"):
            select = split[rows] == group
            observations[group] = {"profiles": int(select.sum()), "donors": len(set(donors[rows[select]])),
                                   "labels": int(finite[select].sum())}
        inventory[name] = {"task": task, "targets": len(features), "rows": len(rows),
                           "observations": int(finite.sum()), "missing": int(y.size-finite.sum()),
                           "protected_rows_excluded": int((~guarded).sum()), "splits": observations, **(extra or {})}
        data = {"rows": rows, "targets": y}
        if anchors is not None:
            data |= {"gene_anchor": anchors, "task": np.asarray(task)}
        np.savez_compressed(directory / f"{name}.npz", **data)
        i, j = np.nonzero(finite)
        save_npz(sparse / f"{name}.observed.npz", csr_matrix((y[i, j], (i, j)), shape=y.shape))
        np.savez_compressed(sparse / f"{name}.axes.npz", rna_rows=rows, targets=np.asarray(features))
        return inventory[name]

    old["sources"] = dict(old["sources"])
    for name, descriptor in list(old["sources"].items()):
        task = descriptor["task"]
        if task == "transfer":
            # The released holdout is retained as an immutable separate read-only artifact.
            holdout = work / "reserved"
            holdout.mkdir(exist_ok=True)
            shutil.copyfile(base / f"{name}.npz", holdout / f"{name}.npz")
            del old["sources"][name]
            continue
        if name in legacy_rule["excluded_inherited_panels"]:
            del old["sources"][name]
            continue
        with np.load(base / f"{name}.npz", allow_pickle=False) as f:
            features = old["assay_keys"] if task == "abundance" else old["genes"]
            save_panel(prepared, name, f["rows"], f["targets"], task, features,
                       extra={"tier": "inherited", "source_matrix_sha256": frozen["legacy_manifest_sha256"]})
    old.update(unique_profiles=len(profiles), unique_donors=len(set(donors)),
               expanded_corpus_version=version.rsplit("_", 1)[1])
    old["sha256"] = {p.name: file_digest(p) for p in sorted(prepared.iterdir())}
    json_write(prepared / "manifest.json", old)
    prior_receipt = json.loads((legacy_assays / "coverage.json").read_text())
    if prior_receipt["prepared_rna_sha256"] != frozen["legacy_manifest_sha256"]:
        raise ValueError("Legacy extra assays do not share the registered RNA order")
    for path in sorted(legacy_assays.glob("*.npz")):
        if path.stem in legacy_rule["excluded_inherited_panels"]:
            continue
        with np.load(path, allow_pickle=False) as f:
            inherited_axes = legacy_assays.parent / "sparse" / f"{path.stem}.axes.npz"
            if nested_release and inherited_axes.is_file():
                with np.load(inherited_axes, allow_pickle=False) as source:
                    features = source["targets"]
                    if not np.array_equal(source["rna_rows"], f["rows"]):
                        raise ValueError(f"Inherited target descriptor RNA order differs: {path.stem}")
            else:
                features = f["features"] if "features" in f else np.array(
                    [f"{path.stem}/{i}" for i in range(f["targets"].shape[1])])
            prior = prior_receipt.get("panels", {}).get(path.stem, {}) if nested_release else {}
            past = prior.get("provenance", {})
            save_panel(assays, path.stem, f["rows"], f["targets"], str(f["task"]), features, f["gene_anchor"],
                       {"tier": prior.get("tier", "inherited") if expanding_v12 else "inherited",
                        "source_matrix_sha256": file_digest(path), **({"provenance": past} if past else {})})
    for name, rows, y, anchors, features, meta, counts in plans:
        if name in inventory:
            raise ValueError(f"Overlapping panel identifier: {name}")
        save_panel(assays, name, rows, y, meta["task"], features, anchors,
                   {"tier": meta["tier"], "qc": counts, "provenance": meta})
    json_write(assays / "coverage.json", {"prepared_rna_sha256": file_digest(prepared / "manifest.json"),
                                        "panels": inventory})
    perturb = {}
    for name, item in sorted(perturbation.items()):
        if not VALID_ID.fullmatch(name):
            raise ValueError(f"Invalid perturbation identifier: {name}")
        conditions_receipt = item.with_name("conditions.json")
        if nested_release and name not in historical_perturbations and conditions_receipt.exists():
            with np.load(item, allow_pickle=False) as pack_file:
                if "donor" in pack_file:
                    fitting_donors = {key(str(d)) for d in pack_file["donor"][~pack_file["held"]]}
                    downstream = set(donors[~fit]) | protected
                    if fitting_donors & downstream:
                        raise ValueError(f"{name} contains a perturbation fitting donor in a downstream holdout")
        if (not expanding_v12 and name == "Tahoe_14_v11") or (expanding_v12 and name == "Tahoe_14_v12"):
            transfer = json.loads(item.with_name("coverage.json").read_text())
            if transfer["downstream_prepared_sha256"] != file_digest(prepared / "manifest.json"):
                raise ValueError("Tahoe transfer has a different downstream RNA and holdout contract")
        target = work / "perturbation" / name
        target.mkdir()
        shutil.copyfile(item, target / "conditions.npz")
        perturb[name] = {"sha256": file_digest(target / "conditions.npz")}
        if name in historical_perturbations:
            perturb[name]["role"] = "frozen_parent_reference"
        receipts = ("conditions.json", "coverage.json")
        if nested_release:
            receipts += ("condition_index.private.csv", "controls.private.json")
        for receipt_name in receipts:
            receipt = item.with_name(receipt_name)
            if receipt.exists():
                shutil.copyfile(receipt, target / receipt_name)
    if evidence:
        (work / "evidence").mkdir()
        for name, source in sorted(evidence.items()):
            if not VALID_ID.fullmatch(name) or not source.is_file():
                raise ValueError(f"Invalid evidence attachment: {name}")
            shutil.copyfile(source, work / "evidence" / name)
    for name in ("Dataset_Manifest_v4.csv", "Dataset_Manifest_v4.json", "coverage_ledger.csv", "coverage_summary.json"):
        shutil.copyfile(ledger / name, work / name)
    json_write(work / "data_inventory.json", {
        "version": version,
        "academic_overlay": academic,
        "legacy_identity_registry_sha256": file_digest(registry / "freeze.json"),
        "rna": {"profiles": len(profiles), "donors": len(set(donors)), "profiles_added": len(profiles)-n_old,
                "donors_added": len(set(donors) - set(donors[:n_old])), "features": len(old["bulk_axis"]),
                "unit": "log2_TPM_plus_1", "mask": "packbits little-endian across the gene axis"},
        "profiles_by_split": dict(Counter(split)), "protected_donor_overlap_in_fit": len(set(donors[fit]) & protected),
        "assays": inventory, "perturbation": perturb, **legacy_rule,
    })
    assets = {str(p.relative_to(work)): file_digest(p) for p in sorted(work.rglob("*")) if p.is_file()}
    fingerprint = key(json.dumps(assets, sort_keys=True, separators=(",", ":")))
    summary = {"sha256": fingerprint, "file_sha256": assets}
    json_write(work / "fingerprint.json", summary)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for option in ("base", "legacy-assays", "registry", "ledger", "destination"):
        p.add_argument(f"--{option}", type=Path, required=True)
    p.add_argument("--packet", type=Path, nargs="*", default=[])
    p.add_argument("--perturbation", type=Path, nargs=2, action="append", metavar=("NAME", "NPZ"), default=[])
    p.add_argument("--academic", action="store_true")
    p.add_argument("--version", default="MetaCOMPASS_Expanded_Corpus_v1")
    p.add_argument("--evidence", type=Path, nargs=2, action="append", metavar=("NAME", "PATH"), default=[])
    args = p.parse_args()
    paths = {str(k): v for k, v in args.perturbation}
    evidence = {str(k): v for k, v in args.evidence}
    result = pack(args.base, args.legacy_assays, args.registry, args.ledger, args.packet, paths,
                  args.destination, args.academic, evidence, args.version)
    print(json.dumps({"sha256": result["sha256"], "files": len(result["file_sha256"])}))


if __name__ == "__main__":
    main()
