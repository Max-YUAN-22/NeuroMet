"""Compare compatible private predictions, preserving an explicit transductive lane."""
import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from data_pipeline.download import file_digest
from metacompass.metabolic_program_compare import checked_prediction, donor_draws, grade_panel, interval, macro, study_groups
from metacompass.metabolic_published_protocol import assessment, protocol, read_mapping
from metacompass.v71_data import json_write


def aligned(path, panel, field):
    with np.load(path, allow_pickle=False) as f:
        donor_key = "donors" if "donors" in f else "donor"
        if not (np.array_equal(f[donor_key], panel.fit_donors)
                and np.array_equal(f["truth"], panel.y_fit, equal_nan=True)):
            raise ValueError(f"Truth or donor alignment differs for {path.name}")
        if "rows" in f and not np.array_equal(f["rows"], panel.fit_rows):
            raise ValueError(f"Profile alignment differs for {path.name}")
        if "targets" in f and not np.array_equal(f["targets"], panel.targets):
            raise ValueError(f"Target alignment differs for {path.name}")
        return f[field]


def direct(path, panel, folds, seeds):
    forecasts = {}
    for seed in seeds:
        values = np.full(panel.y_fit.shape, np.nan, np.float32)
        for i, fold in enumerate(folds):
            held = fold[panel.fit_rows]
            files = [path/f"{i}:2:{seed}:{seed}:met:metabolic-program-full"/str(a)/"residual"/f"{panel.name}.npz"
                     for a in range(2)]
            if not all(f.is_file() for f in files):
                continue
            subset = []
            for f in files:
                with np.load(f, allow_pickle=False) as data:
                    if "absolute" not in data:
                        continue
                    if not (np.array_equal(data["rows"], panel.fit_rows[held])
                            and np.array_equal(data["targets"], panel.targets)):
                        raise ValueError("Direct predictor uses a different outer fold or target axis")
                    subset.append(data["absolute"])
            if len(subset) == 2:
                values[held] = np.mean(subset, axis=0)
        forecasts[seed] = values
    return np.mean(list(forecasts.values()), axis=0)


def shared(predictions, names):
    result = {}
    for panel, values in predictions.items():
        retained = np.logical_and.reduce([np.isfinite(values[n]).all(0) for n in ("ridge", *names)])
        result[panel] = {name: np.where(retained, values[name], np.nan) for name in ("ridge", *names)}
    return result


def transductive(contract, panels, folds, mapping, root):
    names = [p.name for p in panels]
    studies = study_groups(contract, names)
    draws, _ = donor_draws({p.name: p.fit_donors for p in panels}, studies, 2000, 3019)
    results = {}
    for endpoint in ("all", "known", "canonical"):
        rates, bases, deltas, detail = {}, {}, {}, {}
        for p in panels:
            path = root/f"{p.name}.npz"
            if not path.is_file():
                rates[p.name] = bases[p.name] = deltas[p.name] = None
                continue
            method = aligned(path, p, "unitedmet")
            ridge = aligned(path, p, "ridge")
            selection = {
                "all": np.ones(len(p.targets), bool),
                "known": np.array([r["annotation_tier"] == "reliable_compound_or_lipid_identity"
                                   for r in mapping[p.name]]),
                "canonical": np.array([r["parent"] is not None for r in mapping[p.name]]),
            }[endpoint]
            panel_detail = []
            effects = []
            for i, fold in enumerate(folds):
                rows = fold[p.fit_rows]
                if not rows.any():
                    continue
                support = (selection & np.isfinite(method[rows]).all(0) & np.isfinite(ridge[rows]).all(0)
                           & (np.isfinite(p.y_fit[rows]).sum(0) >= 8))
                item = checked_prediction(donor=p.fit_donors[rows], profile_row=p.fit_rows[rows],
                        target=p.targets, identity=p.identity, truth=p.y_fit[rows],
                        predicted=method[rows], supported=support)
                grade = grade_panel({3019:item}, {3019:replace(item,predicted=ridge[rows])},
                                    draws[p.name][:, rows], True)
                if grade is not None:
                    panel_detail.append({"fold": i, "model": float(grade["rho"]["left"].mean()),
                                         "ridge": float(grade["rho"]["right"].mean()),
                                         "targets": int(support.sum()), "donors": len(set(p.fit_donors[rows])),
                                         "target_indices": p.targets[support].tolist(),
                                         "paired_ci95": interval(grade["delta_bootstrap"])})
                    effects.append(grade["delta_bootstrap"])
            rates[p.name] = np.mean([r["model"] for r in panel_detail]) if panel_detail else None
            bases[p.name] = np.mean([r["ridge"] for r in panel_detail]) if panel_detail else None
            deltas[p.name] = np.mean(effects, axis=0) if effects else None
            detail[p.name] = panel_detail
        f, b, d = (macro(z, names, contract["task_by_panel"], contract["selection_weights"])
                   for z in (rates, bases, deltas))
        results[endpoint] = {"model": f, "ridge": b, "paired_ci95": {k: interval(v) for k, v in d.items()},
                             "panel_by_fold": detail}
    return {"protocol": "within-outer-fold Spearman then equal-fold panel mean; transductive query RNA only",
            "scopes": results}


def run(release, scope, mapping, results, incumbent, out, include_omniple):
    manifest = read_mapping(mapping, scope)
    contract, panels, folds = protocol(release, scope)
    basic, chemical = {}, {}
    wide = all((results / "classic-wide" / f"{p.name}.npz").is_file() for p in panels)
    for p in panels:
        paths = {
            **{n: ("classic", n) for n in ("lasso", "elastic_net", "xgboost")},
            **{n: ("forests", n) for n in ("random_forest", "metab8d_rna_rf_adapted")},
            **{n: ("gpr-controlled", n) for n in ("ridge", "original", "direct", "reaction", "pathway")},
        }
        if wide:
            paths.update({f"{n}_wide": ("classic-wide", n) for n in ("lasso", "elastic_net")})
        values = {method: aligned(results / folder / f"{p.name}.npz", p, field)
                  for method, (folder, field) in paths.items()}
        values["metaridge_episodic_bulkformer"] = aligned(
            incumbent / "round2-frozen-bulkformer-global" / f"{p.name}.npz", p, "episodic_mixture")
        values["programhub_direct"] = direct(
            incumbent / "round2-followup-sicc/runs/target-heads", p, folds, (3019, 3027, 3041))
        if include_omniple:
            values["programhub_direct_seed3019"] = direct(
                incumbent / "round2-followup-sicc/runs/target-heads", p, folds, (3019,))
            values["omniple_direct_seed3019"] = direct(results / "omniple", p, folds, (3019,))
        basic[p.name] = values
        chemical[p.name] = {**values, "metasage_rna_xgb_adapted": aligned(
            results / "classic" / f"{p.name}.npz", p, "metasage_rna_xgb_adapted")}
    main = assessment(contract, panels, shared(basic, sorted(next(iter(basic.values())).keys()-{"ridge"})),
                      manifest["panels"], endpoints=("all",))
    subset = assessment(contract, panels, shared(chemical, sorted(next(iter(chemical.values())).keys()-{"ridge"})),
                        manifest["panels"], endpoints=("canonical",))
    external = None
    if all((results / "gaze" / f"{p.name}.npz").is_file() for p in panels):
        values = {p.name: {**chemical[p.name], "gaze_frozen_adapted": aligned(
                  results / "gaze" / f"{p.name}.npz", p, "gaze_frozen_adapted")} for p in panels}
        external = assessment(contract, panels, shared(values, sorted(next(iter(values.values())).keys()-{"ridge"})),
                              manifest["panels"], endpoints=("canonical",))
    report = {"held_donor_all": {k:v["all"] for k,v in main["methods"].items()},
              "chemical_common": {k:v["canonical"] for k,v in subset["methods"].items()},
              "gaze_fixed_external_chemical_common": None if external is None else
                  {k:v["canonical"] for k,v in external["methods"].items()},
              "unitedmet": transductive(contract, panels, folds, manifest["panels"], results / "unitedmet"),
              "scope_sha256": file_digest(scope/"contract.json"), "mapping_sha256": file_digest(mapping),
              "source_sha256": file_digest(Path(__file__))}
    json_write(out, report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("release", "scope", "mapping", "results", "incumbent", "out"):
        p.add_argument(f"--{arg}", type=Path, required=True)
    p.add_argument("--include-omniple", action="store_true")
    with threadpool_limits(2):
        run(**vars(p.parse_args()))


if __name__ == "__main__":
    main()
