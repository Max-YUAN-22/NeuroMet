# ProgramHub failure diagnosis

[Main diagnosis and recommendation](programhub_diagnosis.md) · [Unchanged course benchmark](../course_benchmark/README.md)

This directory adds diagnostic artifacts to PR #26 at the `8e3829e` course-benchmark base. The score files include aggregate target results and exposure counts. Sample IDs, individual outcomes, forecast arrays and checkpoint binaries stay in private storage.

## Reproduce

Use the Python 3.12 environment in [the course requirements](../course_benchmark/requirements.txt). Keep the frozen v1.2 release, evaluation scope, performance-first archive, and Human-GEM tree in their original formats. `PRIVATE` is a local private directory. For the optional full OOF lineage audit, retrieve the matching seed-3019 `pretrain/best.pt`, `posttrain/best.pt` and `posttrain/sampling.jsonl` from each of the two arms of the three folds in `performance-first/round2/runs/{residual,diagnostics,published-omniple}`. Use the original relative directories inside `PRIVATE`.

```sh
python -m unittest programhub_diagnosis.test_replay course_benchmark.test_metrics -v

OUT=/tmp/programhub-diagnosis-output
common=(--release "$V12_RELEASE" --scope "$V12_SCOPE" --archive "$ARCHIVE" --out "$OUT")
python -m programhub_diagnosis.archived "${common[@]}"
python -m programhub_diagnosis.replay "${common[@]}" --gem "$GEM" --private "$PRIVATE"
python -m programhub_diagnosis.replay "${common[@]}" --gem "$GEM" --private "$PRIVATE" --nested-audit
python -m programhub_diagnosis.matched "${common[@]}" --gem "$GEM" --private "$PRIVATE"
python -m programhub_diagnosis.summarize --results "$OUT" --figures "$OUT/figures"
```

The MLP command trains two compact comparators and saves the selected weights to the private directory. `--regrade` reuses an existing MLP checkpoint. The archived ProgramHub and OmniPLE models are replayed on CPU. Their model-specific checkpoint settings, input fingerprints and published score lanes remain distinct.

- `alignment.tsv`, `oof_checkpoints.tsv`, `fit_monitor_replay.tsv` and `offset_order_reproducer.tsv` document audit and repair.
- `oof_targets.tsv.gz`, `within_fold_targets.tsv.gz` and `matched_targets.tsv.gz` contain per-target predictions' summary statistics. Files named `*_by_panel.tsv`, `*_by_study.tsv` and `*_macro.tsv` aggregate the corresponding scores.
- `oof_sampling.tsv.gz` and `fit_monitor_sampling.tsv.gz` report fitted target exposure through the evaluated checkpoint. Fit-label counts, distinct exposed donors, repeated observed label exposures, and sampled updates are separate columns.
- Figure 1 uses archived training/monitor curves and the two new MLP curves. Figure 2 shows the distribution of pooled OOF target SD ratios. Figure 3 pairs the pooled and fold-local views on common targets and shows frozen inference removals on the original monitor.

Figures use the scientific visualization guidance in [Scientific Agent Skills](https://doi.org/10.48550/arXiv.2609.00065).
