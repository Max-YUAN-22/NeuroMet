# HSCI4012 prediction audit

Starting revision `f1f0bcb29e088f09f7632c865d7eefe78474cf80`. This inventory precedes any new fitting. The v1.2 donor-grouped outer evaluation and renal publication rotations are distinct experiments.

| Asset | Verified inventory | Course use |
|---|---|---|
| v1.2 statistical predictions | Nine-panel archives for Raw RNA Ridge, 768-gene Elastic Net, nested Random Forest, frozen-BulkFormer MetaRidge, GPR v1 Pathway and GPR v2 Hierarchical. The GPR v2 archive also carries the original frozen v1 forecast. | Rescore existing outputs with the standard common-support mask, retaining recorded folds. |
| v1.2 ProgramHub direct | Three outer folds × two calibration arms for each of three seeds. Each target-head NPZ stores the absolute/direct output. | Use seed 3019 for the exact matched neural ablation, and retain the existing three-seed ensemble as sensitivity. |
| v1.2 ProgramHub multi-task | Three outer folds × two arms with seed 3019 under the diagnostic run. NPZ fields include `absolute`, fixed residuals and training-fold-selected shrinkage variants. | Use the absolute field as the multi-task direct model. Use the pre-existing fixed family residual from the paired metabolism-only run to isolate the residual comparison; distinguish its fold-selected counterpart. |
| v1.2 OmniPLE | Three outer folds × two arms with seed 3019 and the same metabolism-only study support. | Reuse direct forecasts under the matched neural protocol. |
| Training histories | Archived post-training series under `sicc/runs` contain actual training and monitor statistics. They use a distinct monitor scope. | Plot curves with their scope labeled. They do not enter the outer-fold leaderboard. |
| UnitedMet four rotations | Eight sealed prediction exports and final tables for original specimens and strict donor aggregation. | Reuse every model and preserve the author's censored-rank analysis. Add donor-clustered intervals on the identity-resolved specimen subset, with its own point estimates. |
| GAZE RC18/RC20 | Both checkpoints have 220 RNA-only predictions on author rows. Metabolite names, graph nodes, source identifiers and target flags are available. | Join source specimen IDs and chemical metadata to bilateral common observation support, then score the existing forecasts. Preserve the all-node and 20-node tasks separately. |
| Historical development, fit-monitor and v1.2 transductive runs | These use different support or prediction modes. | Retain as separately scoped context. |

## Genuinely missing work

1. Build the common coordinate ledger and rescore the saved forecasts. No new v1.2 model training is needed.
2. Join GAZE and existing renal forecasts on verified source specimens and compounds. This is a new comparison table from already saved predictions.
3. Fit one small renal deep-learning comparator with existing masked RNA MLP code and reference-only hyperparameters. ProgramHub and OmniPLE checkpoints use v1.2 panel coordinates and private assay offsets. Deploying them unchanged to the renal target axis has no valid interpretation. Full reference-only versions would require retraining the support-specific graph and descriptor readouts. The existing MLP is the minimal valid neural comparison for the renal rotations.
4. Render four course figures and export their source tables.

The paper-native DL addition is a historical comparison extension with an existing model family and predeclared fit-only selection. It cannot reclassify the already used renal studies as independent external validation. No new model architecture, target search or primary composite metric is planned.

## Completion

- Recovered all nine v1.2 panels and matched 12 archived prediction variants. The common score uses 1,124 panel-targets and 76,783 finite released observations. No new v1.2 fit was needed.
- Completed eight reference-only renal MLP fits and saved their fit receipts and query forecasts. The fitting code opened only reference assay files within each rotation.
- Matched all 220 GAZE specimens and 179 unique chemical identities, of which 15 pass the joint-holdout node filter. Scored the references and frozen checkpoints on the bilateral observed mask.
- Rendered four figures from implementation and aggregate records. Evaluation summaries, scripts and tests are included in this directory. [Results](RESULTS.md)
