"""Export training curves and measured-label coverage without reading external outcomes."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from metacompass.v5_data import V5Data
from metacompass.v5_experiment import _support
from metacompass.v6_experiment import aligned, cohorts, digest


RUN = Path("artifacts/metabolic-v6")
REPORT = Path("docs/metabolic-v6-results/training")


def main():
    REPORT.mkdir(exist_ok=True, parents=True)
    curves, runs, exposure = [], [], []
    for curve_path in sorted(RUN.glob("*/*.csv")):
        audit_path = curve_path.with_suffix(".json")
        if not audit_path.exists():
            continue
        audit = json.loads(audit_path.read_text())
        if "unique_per_epoch" not in audit:
            continue
        config = audit["configuration"]
        curve = pd.read_csv(curve_path)
        last = curve.iloc[-1]
        trial = curve_path.parent.name
        donors_by_source = audit["unique_per_epoch"]
        exposures = audit.get("instances_per_epoch", donors_by_source)
        if sum(exposures.values()) * int(last.epoch) != int(last.instances):
            raise ValueError(f"Unreconciled sample instances in {curve_path}")
        common = dict(trial=trial, mode=config["mode"], fold=last["fold"], seed=config["seed"],
                      view=config["view"], width=config["width"], balance=config.get("balance", False))
        curves.append(curve.assign(trial=trial, view=config["view"]))
        runs.append(dict(**common, device=audit["device"], epochs=int(last.epoch),
                         optimizer_updates=audit["updates"], batch_size=config["config"]["batch_size"],
                         unique_donors=int(last.unique_samples), sample_instances=int(last.instances),
                         features=int(last.feature_count), parameters=int(last.parameters), seconds=audit["seconds"],
                         peak_rss_raw=audit["peak_process_rss_bytes"], encoder_sha256=config["pretrained"],
                         checkpoint_sha256=audit["state_sha256"], forecast_sha256=audit["forecasts_sha256"],
                         input_sha256=config["inputs"], label_sha256=config["labels"], audit_sha256=digest(audit_path)))
        for name, donors in audit["unique_per_epoch"].items():
            instances = exposures[name]
            exposure.append(dict(**common, source=name, unique_donors=donors,
                                 instances_per_epoch=instances, extra_draws_per_epoch=instances-donors))
    all_curves = pd.concat(curves, ignore_index=True)
    all_curves.to_csv(REPORT / "learning_curves.csv.gz", index=False)
    pd.DataFrame(runs).to_csv(REPORT / "fits.csv", index=False)
    pd.DataFrame(exposure).to_csv(REPORT / "exposures.csv", index=False)
    dev = all_curves.dropna(subset=["spearman"])
    dev.groupby(["trial","mode","seed","view","epoch"]).spearman.agg(
        studies="count", mean_study_median="mean").reset_index().to_csv(REPORT / "development.csv", index=False)

    data = V5Data("data/v3")
    paired = cohorts(data, True)
    keys = sorted({key for c in paired for key in c.target_keys})
    mapping = data.graph_mapping()
    y = np.concatenate([aligned(c, keys) for c in paired])
    sources = np.concatenate([np.repeat(c.name, len(c.x)) for c in paired])
    supported, laboratories, counts = _support(y, sources)
    coverage = pd.DataFrame(dict(target_key=keys, fitting_sources=laboratories,
                                 fitting_observations=counts, supported=supported,
                                 graph_mapped=[k in mapping for k in keys]))
    for cohort in paired:
        coverage[cohort.name] = np.isfinite(y[sources==cohort.name]).sum(0)
    coverage.to_csv(REPORT / "paired_target_coverage.csv.gz", index=False)
    print(f"Exported {len(runs)} fits, {len(dev)} development observations, "
          f"{sum(supported)} supported targets, {sum(supported & coverage.graph_mapped)} mapped")


if __name__ == "__main__":
    main()
