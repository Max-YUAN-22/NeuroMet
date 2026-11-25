# MetaCOMPASS · HSCI4012 unified benchmark

Can deep learning, hybrid kernel prediction, or a biological prior improve transcriptome-to-metabolome prediction with limited paired data? The course centers on **ProgramHub Direct** for deep learning, **MetaRidge** for hybrid kernel prediction, and **Raw RNA Ridge** for the strong statistical baseline. MetaRidge-BulkFormer predicts v1.2 outcomes with raw RNA and frozen embeddings. MetaRidge-RNA uses only RNA-derived kernels for the historical renal and GAZE comparisons. GPR is the biological-prior extension.

- [Results and interpretation](RESULTS.md) · [Presentation and report outline](PRESENTATION_REPORT.md) · [Protocol and dataset accounting](PROTOCOL.md)
- [Prediction inventory and missing experiments](AUDIT.md) · [Model/checkpoint registry](model_registry.tsv) · [Prediction manifest](prediction_manifest.json)
- [MetaRidge paired comparison](results/metaridge_comparison.tsv) · [Macro scores](results/macro.tsv) · [Per-study scores](results/studies.tsv) · [Paired contrasts](results/pairs.tsv) · [Per-target scores](results/targets.tsv.gz)
- [Learning curve data](results/learning_curves.tsv) · [Assay/donor counts](results/accounting.json) · [GAZE chemical crosswalk](results/gaze_crosswalk.tsv)
- [ProgramHub architecture](figures/01_programhub_architecture.pdf) · [Learning curves](figures/02_learning_curves.pdf) · [Held-donor comparison](figures/03_matched_models.pdf) · [Renal studies and compound examples](figures/04_renal_study_and_targets.pdf) · [MetaRidge across protocols](figures/05_metaridge_cross_protocol.pdf). The same figure names have 300 DPI PNGs.

## Reproduce the tables and figures

Run from the MetaCOMPASS repository root at the PR #26 course package revision. Python 3.12 and the pinned libraries are listed in `requirements.txt`. Tests and figure rendering work without biomedical data. The aggregate tables supplied here are sufficient to regenerate all five figures and the MetaRidge table. The archived lookup key `MetaRidge` denotes MetaRidge-BulkFormer in `v12_oof` and MetaRidge-RNA in the renal and GAZE lanes.

```sh
python -m pip install -r course_benchmark/requirements.txt
python -m unittest course_benchmark.test_metrics -v
python -m course_benchmark.metaridge_summary --out /tmp/metaridge_comparison.tsv
python -m course_benchmark.figures --results course_benchmark/results --out /tmp/metacompass-course-figures
```

The full score rebuild needs the original project-approved v1.2 release, scope, prediction archive, UnitedMet author deposit and GAZE reproduction bundle. Use the paths recorded in `prediction_manifest.json` under the corresponding local roots. Clone the author UnitedMet repository at `a9a5a5c3d8980eab90843d47d3e7d32948e319fc` and expose it on `PYTHONPATH` for the existing project readers. Use the pinned Human-GEM v2.1.1 project network registry and the author GAZE v2026.11.11 release. Only aggregate metrics, curve coordinates and target-level chemistry are checked in. Individual predictions, outcomes and model binaries are in the original private artifacts.

```sh
export PYTHONPATH="$UNITEDMET_CHECKOUT${PYTHONPATH:+:$PYTHONPATH}"
python -m course_benchmark.renal_mlp \
  --inputs "$ARCHIVE/paper-native-final/renal-rna-final" \
  --assays "$UNITEDMET_ASSAYS" --author-map "$AUTHOR_MAPPING" \
  --out "$ARCHIVE/paper-native-final/course-mlp"

mkdir -p /tmp/metacompass-course-results
python -m course_benchmark.run \
  --release "$V12_RELEASE" --scope "$V12_SCOPE" --artifacts "$ARCHIVE" \
  --assays "$UNITEDMET_ASSAYS" --author-map "$AUTHOR_MAPPING" \
  --gaze-release "$GAZE_RELEASE" --gem "$HUMANGEM_REGISTRY" \
  --out /tmp/metacompass-course-results
python -m course_benchmark.learning --artifacts "$ARCHIVE" \
  --out /tmp/metacompass-course-results/learning_curves.tsv
python -m course_benchmark.figures --results /tmp/metacompass-course-results \
  --out /tmp/metacompass-course-figures
```

The MLP command takes only each rotation's reference assay files into training and writes out-of-study forecasts before scoring. Its original trainer exports predictions and fit receipts; the deterministic command reproduces the fit. The input archive may be a private copy. The scoring command reads those exports plus the previously stored fits. The original author-metric TSVs are bundled from the upstream paper-native readout. The default 2,000 bootstrap replicates are required to reproduce the intervals. `--bootstrap 0` gives a faster point-estimate check. See the [UnitedMet and GAZE original run commands](../docs/metabolic-performance-results/paper-native-final/reproduce.md) to recreate the existing author model artifacts. The [Round 2 training entry points](../docs/metabolic-performance-results/round2-followup/README.md) cover the archived ProgramHub and OmniPLE runs.

## Figure captions

1. **ProgramHub architecture.** The fit RNA transformation, program pool, target decoder, RNA skip and readout derive from [the implemented model](../models/metabolic_programhub.py) and [the trained configuration](../configs/metabolic-program-full.json). OOF denotes out-of-fold calibration.
2. **Training and validation.** SICC post-training histories show within-run training Huber and monitor Spearman. Each point is a saved validation checkpoint. The multitask arm has a different mix of observed training labels and a longer schedule. These monitor scores are separate from the held-donor comparison.
3. **Held-donor models.** The shaded rows highlight Raw RNA Ridge, MetaRidge-BulkFormer and ProgramHub Direct. Each point summarizes the identical target and observation support within its assay task. Error bars are paired donor-bootstrap differences added to the Ridge score, so they can be compared with the dotted Ridge line.
4. **Renal cohorts.** MetaRidge-RNA appears alongside Ridge, UnitedMet and the RNA MLP. The left panel gives per-study strict-donor means and query donor counts. The center panel shows the distribution of study-target Spearman values, and the right panel displays three chemistry-verified examples in RC18 and RC20. The cumulative distribution weights study-targets individually and uses a different weighting from the primary study macro.

5. **MetaRidge across protocols.** Raw Ridge and MetaRidge scores appear beside the paired differences. Open markers denote full-specimen point estimates. Intervals on resolved-subset rows use their own scores and donor-clustered support.

Figure preparation used the scientific visualization guidance in [Scientific Agent Skills (Kassis et al.)](https://doi.org/10.48550/arXiv.2609.00065).
