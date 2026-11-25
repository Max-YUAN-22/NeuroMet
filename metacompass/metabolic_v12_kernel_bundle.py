"""Export and replay fitting-only kernels without transferring RNA profiles or the split registry."""

import argparse
import hashlib
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np
from threadpoolctl import threadpool_limits

from data_pipeline.download import file_digest
from metacompass.metabolic_formal_baselines import file_verified
from metacompass.metabolic_kernel_complementarity import (
    MIXTURES, check_outer, common_predictions, oof_from_kernels, oof_kernel_inputs, replay_scores,
    verified_fitting_inputs,
)
from metacompass.metabolic_program_compare import study_groups
from metacompass.metabolic_v12_input_audit import check_panel, evidence


FORMAT = "metacompass-v12-fitting-kernels-v1"
VIEWS = ("raw", *MIXTURES)
WEIGHTS = {"abundance": 0.7, "lipid": 0.3}


def is_sha256(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def pack_views(arrays, prefix, views):
    for name in VIEWS:
        gram, cross = views[name]
        arrays[f"{prefix}_{name}_fit"] = gram
        arrays[f"{prefix}_{name}_query"] = cross


def pack_panel(panel, auxiliary, outer, donor_axis):
    arrays = {"targets": panel.targets, "truth": panel.y_fit, "outer": outer,
              "donor": np.searchsorted(donor_axis, panel.fit_donors)}
    for fold, (views, episodes) in enumerate(oof_kernel_inputs(panel.x_fit, auxiliary, panel.fit_donors, outer)):
        assignment = np.full(np.count_nonzero(outer != fold), -1, dtype=np.int8)
        for inner, (_, held, inner_views) in enumerate(episodes):
            assignment[held] = inner
            pack_views(arrays, f"fold{fold}_inner{inner}", inner_views)
        arrays[f"fold{fold}_inner_assignment"] = assignment
        pack_views(arrays, f"fold{fold}_final", views)
    return arrays


def export(release, scope, frozen, out, legacy_packet=None, *, reference=None):
    if out.exists():
        raise FileExistsError(out)
    if reference is None:
        reference = evidence()
    verified, contract, _, entries = verified_fitting_inputs(release, scope, frozen, legacy_packet, reference)
    inputs = list(entries)
    names = [panel.name for panel, _, _ in inputs]
    if len(names) != len(set(names)) or set(names) != reference[1]["panels"].keys():
        raise ValueError("Fitting panels do not reproduce the published scope")
    for panel, _, _ in inputs:
        check_panel(panel, reference[1]["panels"][panel.name])
    # Ranking donor codes in the original sort order preserves the bootstrap draws.
    donor_axis = np.unique(np.concatenate([panel.fit_donors for panel, _, _ in inputs]))
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as folder:
        stage = Path(folder) / "fitting-kernels"
        stage.mkdir(mode=0o700)
        packets = {}
        for panel, auxiliary, outer in inputs:
            path = stage / f"{panel.name}.npz"
            np.savez_compressed(path, **pack_panel(panel, auxiliary, outer, donor_axis))
            packets[panel.name] = {"sha256": file_digest(path), "inherited_transform": panel.inherited_transform}
        receipt = {"format": FORMAT, "scope_sha256": reference[1]["scope_sha256"], "panel_order": names,
                   "study_by_panel": study_groups(contract, names), "selection_weights": contract["selection_weights"],
                   "fitting_donor_count": len(donor_axis), "packets": packets,
                   "custodian_source_verification": verified,
                   "contents": "ordered donor codes, fitting targets, fold assignments and fold-specific kernels"}
        completed = stage / "completed.json"
        completed.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
        digest = file_digest(completed)
        stage.rename(out)
    return digest


def verify_source(receipt, reference):
    archive, formal, protected = reference
    proof = receipt["custodian_source_verification"]
    expected = {"scope_contract": formal["scope_sha256"], "target_strata": formal["strata_sha256"],
                "prepared_manifest": formal["manifest_sha256"], "donor_split": formal["split_sha256"],
                "prepared_rna": formal["bulk_sha256"], "protected_registry": protected}
    items = [(proof["files"][key], sha) for key, sha in expected.items()]
    items += [(proof["panel_files"][name], panel["assay_sha256"]) for name, panel in formal["panels"].items()]
    cache = proof["frozen_cache"]
    if cache["source"] == "archived":
        items.extend((cache[key], archive["frozen_sources"][field]) for key, field in (
            ("features", "feature_sha256"), ("packet", "input_sha256")))
    elif (cache["source"] != "regenerated" or any(cache[k]["status"] != "verified" for k in ("features", "rows"))):
        raise ValueError("Unexpected frozen feature source")
    if (proof["ready"] is not True or proof["assay_arrays_decoded"] is not False
            or proof["scope_sha256"] != formal["scope_sha256"]
            or proof["files"]["added_assay_ledger"]["status"] != "verified" or cache["status"] != "verified"
            or any(item != {"status": "verified", "expected_sha256": sha, "observed_sha256": sha}
                   for item, sha in items)):
        raise ValueError("Custodian source verification differs from the published fingerprints")


def verified_bundle(directory, digest, reference):
    receipt_path = directory / "completed.json"
    if not is_sha256(digest):
        raise ValueError("Provide the custodian's independently received SHA-256 for completed.json")
    file_verified(receipt_path, digest)
    receipt = json.loads(receipt_path.read_text())
    formal = reference[1]
    names = receipt["panel_order"]
    weights = receipt["selection_weights"]
    if (receipt["format"] != FORMAT or receipt["scope_sha256"] != formal["scope_sha256"]
            or len(names) != len(set(names)) or set(names) != formal["panels"].keys()
            or set(names) != receipt["packets"].keys() or set(names) != receipt["study_by_panel"].keys()
            or weights != WEIGHTS):
        raise ValueError("Bundle scope, panel order or endpoint weights differ")
    verify_source(receipt, reference)
    required = {"completed.json", *(f"{name}.npz" for name in names)}
    if {part.name for part in directory.iterdir()} != required or any(
            not part.is_file() or part.is_symlink() for part in directory.iterdir()):
        raise ValueError("Unexpected files in the fitting kernel bundle")
    for name in names:
        declared = receipt["packets"][name]
        if (set(declared) != {"sha256", "inherited_transform"} or type(declared["inherited_transform"]) is not bool
                or not is_sha256(declared["sha256"])):
            raise ValueError(f"Unexpected cache receipt for {name}")
        file_verified(directory / f"{name}.npz", declared["sha256"])
    return receipt


def take_views(arrays, prefix, kept, held):
    views = {}
    for name in VIEWS:
        gram, cross = (arrays.pop(f"{prefix}_{name}_{side}") for side in ("fit", "query"))
        if (gram.shape != (kept, kept) or cross.shape != (held, kept)
                or gram.dtype.kind != "f" or cross.dtype.kind != "f"
                or not np.isfinite(gram).all() or not np.isfinite(cross).all()
                or not np.allclose(gram, gram.T, atol=1e-8, rtol=1e-6)):
            raise ValueError(f"Unexpected kernel axes or values in {prefix} for {name}")
        views[name] = gram, cross
    return views


def unpack_panel(path, formal, donor_count):
    with np.load(path, allow_pickle=False) as packet:
        if len(packet.files) != len(set(packet.files)):
            raise ValueError(f"Repeated array names in {path.name}")
        arrays = dict(packet)
    targets, truth, outer, donor = (arrays.pop(k) for k in ("targets", "truth", "outer", "donor"))
    n, q = formal["fit_profiles"], formal["probe_count"]
    if (targets.shape != (q,) or targets.dtype.kind not in "iu" or len(set(targets)) != q
            or hashlib.sha256(targets.astype("<i8").tobytes()).hexdigest() != formal["probe_sha256"]
            or truth.shape != (n, q) or truth.dtype.kind not in "fiu" or np.isinf(truth).any()
            or outer.shape != (n,) or outer.dtype.kind not in "iu" or donor.shape != (n,)
            or donor.dtype.kind not in "iu" or len(set(donor)) != formal["fit_donors"]
            or not isinstance(donor_count, int) or not 0 < donor_count < 10**10
            or np.any(donor < 0) or np.any(donor >= donor_count)):
        raise ValueError(f"Bundle fitting axes differ for {path.name}")
    donors = np.char.zfill(donor.astype(str), 10)
    check_outer(donors, outer)
    result = []
    for fold in range(3):
        fitting = outer != fold
        kept, held = np.count_nonzero(fitting), np.count_nonzero(~fitting)
        assignment = arrays.pop(f"fold{fold}_inner_assignment")
        if assignment.dtype.kind not in "iu":
            raise ValueError(f"Invalid inner assignments in {path.name}")
        check_outer(donors[fitting], assignment)
        views = take_views(arrays, f"fold{fold}_final", kept, held)
        episodes = []
        for inner in range(3):
            validation = assignment == inner
            bank = take_views(arrays, f"fold{fold}_inner{inner}", np.count_nonzero(~validation),
                              np.count_nonzero(validation))
            episodes.append((~validation, validation, bank))
        result.append((views, episodes))
    if arrays:
        raise ValueError(f"Bundle includes unexpected arrays in {path.name}")
    return truth, donors, outer, result


def replay(bundle, receipt_sha256, nboot=2000, *, reference=None):
    if reference is None:
        reference = evidence()
    receipt = verified_bundle(bundle, receipt_sha256, reference)
    formal = reference[1]["panels"]
    panels, details, donor_folds = {}, {}, {}
    for name in receipt["panel_order"]:
        y, donors, outer, views = unpack_panel(bundle / f"{name}.npz", formal[name], receipt["fitting_donor_count"])
        if any(donor_folds.setdefault(donor, fold) != fold for donor, fold in zip(donors, outer, strict=True)):
            raise ValueError("A fitting donor switches outer folds between panels")
        inherited = receipt["packets"][name]["inherited_transform"]
        forecasts, details[name] = oof_from_kernels(y, donors, outer, inherited, views)
        panels[name] = common_predictions(y, donors, forecasts)
    if len(donor_folds) != receipt["fitting_donor_count"]:
        raise ValueError("Fitting donor codes do not cover the declared roster")
    design = {"task_by_panel": {name: formal[name]["task"] for name in panels},
              "study_by_panel": receipt["study_by_panel"], "selection_weights": receipt["selection_weights"]}
    return {"scope": "original fitting-only OOF from custodian-derived kernels", "scope_sha256": receipt["scope_sha256"],
            "bundle_receipt_sha256": receipt_sha256, "custodian_source_verification": receipt["custodian_source_verification"],
            "folds": details, **replay_scores(panels, design, nboot)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="mode", required=True)
    create = actions.add_parser("export")
    fit = actions.add_parser("replay")
    for name in ("release", "scope", "frozen", "out"):
        create.add_argument(f"--{name}", type=Path, required=True)
    create.add_argument("--legacy-packet", type=Path)
    fit.add_argument("--bundle", type=Path, required=True)
    fit.add_argument("--receipt-sha256", required=True)
    fit.add_argument("--out", type=Path, required=True)
    args = vars(parser.parse_args())
    mode = args.pop("mode")
    with threadpool_limits(4):
        if mode == "export":
            print(export(**args))
        else:
            out = args.pop("out")
            if out.exists():
                raise FileExistsError(out)
            result = replay(**args)
            with out.open("x") as handle:
                handle.write(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
