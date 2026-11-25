"""Measure real donor, task and assay exposure without fitting a v8 model."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from metacompass.v71_data import json_write
from metacompass.v8_optimization import TrainingOptions, sample_batch, sample_targets
from metacompass.v8_train import Study


def audit(root, options, out, steps):
    study = Study(root / "prepared", None, 3019, 12, added=root / "assays", max_genes=3500,
                  split="inner", separate_assays=True, joint_donor_teacher=True)
    tasks = {}
    for panel in study.slices:
        tasks.setdefault(panel.task, []).append(panel)
    rng = np.random.default_rng(3019)
    queues, panels, task_counts, finite, repeats = {}, Counter(), Counter(), Counter(), 0
    for step in range(steps):
        panel, pos = sample_batch(study, tasks, queues, rng, options, step, 16)
        donor_ids = study.prepared.donors[panel.global_rows[pos]]
        repeats += len(donor_ids) - len(set(donor_ids))
        target = sample_targets(study.probes[panel.label][0], panel.y, pos, 128, rng, options.observed_targets_only)
        observed = np.isfinite(panel.y[np.ix_(pos, target)])
        if options.observed_targets_only and not np.all(observed.any(axis=0)):
            raise ValueError("A sampled target had no measured label for its batch")
        panels[panel.label] += 1
        task_counts[panel.task] += 1
        finite[panel.label] += int(observed.sum())
    if options.donor_balanced and repeats:
        raise ValueError("Repeated donor in a donor-balanced batch")
    joint = Counter(len(m) for (split, _), m in study.donor_membership.items() if split == "fitting")
    return json_write(out, {"seed": 3019, "sampled_batches": steps, "fitting_profiles_with_active_labels": len(study.rows),
                           "duplicate_donors_in_batch": repeats, "task_batches": dict(task_counts),
                           "panel_batches": dict(panels), "finite_label_draws": dict(finite),
                           "same_donor_fitting_panel_count_distribution": dict(joint),
                           "unsupported_panels": study.unavailable_panels})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "options", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1400)
    args = parser.parse_args()
    audit(args.root, TrainingOptions(**json.loads(args.options.read_text())), args.out, args.steps)


if __name__ == "__main__":
    main()
