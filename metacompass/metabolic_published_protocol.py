"""The frozen v1.2 donor and scoring interface for published and biological baselines."""
from dataclasses import replace
import json

import numpy as np

from data_pipeline.download import file_digest
from metacompass.metabolic_formal_baselines import load_panels
from metacompass.metabolic_program_compare import (
    checked_prediction, donor_draws, grade_panel, interval, macro, study_groups,
)
from metacompass.metabolic_program_data import nested_partition
from metacompass.v8_optimization import internal_donor_mask


def protocol(release, scope):
    contract = json.loads((scope / "contract.json").read_text())
    strata = json.loads((scope / "target_strata.json").read_text())
    with np.load(release / "prepared/split.npz", allow_pickle=False) as f:
        donors, held = f["donor"], f["held"]
    source = ~(held | internal_donor_mask(donors, held))
    folds = [nested_partition(donors, source, i, 2, 0, 3019)[1] for i in range(3)]
    panels = list(load_panels(release, contract, strata, contract["evaluation_seed"], contract["evaluation_targets"]))
    if any(not source[p.fit_rows].all() for p, _ in panels):
        raise ValueError("An evaluation profile is outside the original fitting partition")
    return contract, [p for p, _ in panels], folds


def assessment(contract, panels, predictions, mapping, *, n_bootstrap=2000,
               endpoints=("all", "known", "canonical", "strict_known", "mapped", "original_mapped", "leave_skcm_out")):
    names = [p.name for p in panels]
    studies = study_groups(contract, names)
    draw, sizes = donor_draws({p.name: p.fit_donors for p in panels}, studies, n_bootstrap, 3019)
    methods = set.intersection(*(set(predictions[p.name]) for p in panels)) - {"ridge"}
    result = {}
    for method in sorted(methods):
        result[method] = {}
        for endpoint in endpoints:
            values, base, effects, reports = {}, {}, {}, {}
            for p in panels:
                pred = predictions[p.name][method]
                ridge = predictions[p.name]["ridge"]
                rows = mapping[p.name]
                # Any width mismatch or unregistered target order must fail before score.
                if list(p.targets) != [r["target"] for r in rows]:
                    raise ValueError(f"Mapping target order changed for {p.name}")
                known = np.asarray([r["annotation_tier"] == "reliable_compound_or_lipid_identity" for r in rows])
                masks = {
                    "all": np.ones(len(rows), bool), "known": known,
                    "canonical": np.asarray([r["parent"] is not None for r in rows]),
                    "strict_known": np.asarray([r["strict_endpoint"] for r in rows]),
                    "mapped": np.asarray([len(r["direct"]) >= 2 for r in rows]),
                    "original_mapped": np.asarray([r.get("original_mapped", False) for r in rows]),
                    "leave_skcm_out": np.repeat(studies[p.name] != "CPTAC-SKCM", len(rows)),
                }
                support = masks[endpoint] & np.isfinite(pred).all(0) & np.isfinite(ridge).all(0)
                support &= np.isfinite(p.y_fit).sum(0) >= 8
                common = checked_prediction(donor=p.fit_donors, profile_row=p.fit_rows, target=p.targets,
                            truth=p.y_fit, identity=p.identity, predicted=pred, supported=support)
                grade = grade_panel({3019: common}, {3019: replace(common, predicted=ridge)}, draw[p.name], True)
                if grade is None:
                    values[p.name] = base[p.name] = effects[p.name] = None
                    continue
                values[p.name] = float(grade["rho"]["left"].mean())
                base[p.name] = float(grade["rho"]["right"].mean())
                effects[p.name] = grade["delta_bootstrap"]
                detail = {"targets": int(support.sum()), "observations": grade["observations"],
                          "model": values[p.name], "ridge": base[p.name],
                          "paired_ci95": interval(effects[p.name])}
                if endpoint == "all" or endpoint == "mapped":
                    detail["targets_detail"] = [
                        {"index": int(p.targets[j]), "identity": r["annotation_tier"],
                         "imputation": r["imputation_status"],
                         "donors": len(set(p.fit_donors[np.isfinite(p.y_fit[:, j])])),
                         "model": float(grade["rho"]["left"][0, i]),
                         "ridge": float(grade["rho"]["right"][0, i])}
                        for i, j in enumerate(np.flatnonzero(support)) for r in [rows[j]]
                    ]
                reports[p.name] = detail
            groups = {study: [p for p in names if studies[p] == study] for study in sorted(sizes)}

            def summary(selected):
                a, b, delta = (macro(v, selected, contract["task_by_panel"], contract["selection_weights"])
                               for v in (values, base, effects))
                return {"model": a, "ridge": b, "paired_ci95": {k: interval(x) for k, x in delta.items()}}

            result[method][endpoint] = summary(names) | {
                "studies": {k: summary(v) for k, v in groups.items()}, "panels": reports,
            }
    return {"n_bootstrap": n_bootstrap, "score": "pooled OOF",
            "donors_by_study": sizes, "methods": result}


def read_mapping(path, scope):
    mapping = json.loads(path.read_text())
    if mapping["scope_sha256"] != file_digest(scope / "contract.json"):
        raise ValueError("The frozen map and evaluation scope differ")
    return mapping


def save_predictions(out, panel, predictions, folds):
    which = np.full(len(panel.fit_rows), -1, dtype=np.int8)
    for i, fold in enumerate(folds):
        which[fold[panel.fit_rows]] = i
    if (which < 0).any():
        raise ValueError("Unassigned prediction rows")
    np.savez_compressed(out / f"{panel.name}.npz", rows=panel.fit_rows, donors=panel.fit_donors,
                       targets=panel.targets, fold=which, truth=panel.y_fit, **predictions)
