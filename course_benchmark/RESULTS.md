# Course result summary

The HSCI4012 core comparison is **ProgramHub Direct** for deep learning, **MetaRidge** for hybrid kernel prediction, and **Raw RNA Ridge** for the strong statistical baseline. MetaRidge is a project-developed method that tests whether combining RNA-derived representations improves the ranking of measured outcomes. The best evidence for an incremental gain is confined to the donor-resolved GAZE cohort-only regrade. Ridge remains the most dependable predictor across the evaluated protocols. GPR is the biological-prior extension.

## MetaRidge implementations and paired results

| Course method | Inputs and fit |
|---|---|
| **MetaRidge-BulkFormer** | In v1.2, combine a linear expression kernel with a kernel on frozen BulkFormer RNA embeddings. Inner support/query episodes fit a nonnegative embedding coefficient and retain the raw Ridge penalty. Fit and evaluate the archived model within the original three donor-disjoint outer folds. [Implementation](../metacompass/metabolic_frozen_cv.py) |
| **MetaRidge-RNA** | In the UnitedMet rotations, select from RNA log-expression, rank-expression and RBF views using donor-grouped splits within the reference cohorts. The candidate grid includes the plain Ridge anchor. The model uses expression as its sole input. GAZE common-target scoring reuses these paper-specimen RNA forecasts. [Implementation](../metacompass/metabolic_unitedmet_native.py) |

Each row uses study-macro mean Spearman on the same observations for Ridge and the stated MetaRidge variant. The intervals estimate the paired difference within the corresponding row.

| Protocol and scoring support | Variant | Ridge ρ | MetaRidge ρ | Δρ | Paired 95% CI |
|---|---|---:|---:|---:|---|
| v1.2 OOF, metabolite | MetaRidge-BulkFormer | 0.02485 | 0.03018 | +0.00534 | [−0.00546, +0.01562] |
| v1.2 OOF, lipid | MetaRidge-BulkFormer | 0.25341 | 0.24397 | −0.00944 | [−0.02056, +0.00088] |
| UnitedMet, all author specimens | MetaRidge-RNA | 0.31017 | 0.31776 | +0.00759 | Unavailable |
| UnitedMet, donor-resolved specimens | MetaRidge-RNA | 0.31388 | 0.32009 | +0.00621 | [−0.00167, +0.01542] |
| UnitedMet, strict donor fits and scoring | MetaRidge-RNA | 0.26554 | 0.25824 | −0.00730 | [−0.01657, +0.00285] |
| GAZE cohort-only, all matched specimens | MetaRidge-RNA | 0.30717 | 0.33385 | +0.02668 | Unavailable |
| GAZE cohort-only, donor-resolved specimens | MetaRidge-RNA | 0.31328 | 0.33597 | +0.02269 | [+0.00451, +0.04746] |
| GAZE cohort-plus-targets, all matched specimens | MetaRidge-RNA | 0.19014 | 0.19047 | +0.00033 | Unavailable |
| GAZE cohort-plus-targets, donor-resolved specimens | MetaRidge-RNA | 0.21194 | 0.20630 | −0.00563 | [−0.03688, +0.03177] |

The all-specimen rows give point estimates. The separately rescored donor-resolved rows use donor-clustered bootstrap intervals on their own support. The UnitedMet strict-donor row also changes the reference fitting support and aggregates query predictions to donors. [MetaRidge figure](figures/05_metaridge_cross_protocol.pdf) · [Machine-readable comparison and support counts](results/metaridge_comparison.tsv)

### Results discussion

- **v1.2.** The frozen-embedding hybrid has a positive metabolite point estimate and a negative lipid point estimate. Both paired intervals include zero. Within the 75 verified SKCM metabolite coordinates, its Δρ is +0.00066 [−0.01718, +0.01733]. The representation is a competitive addition to Ridge on some outcomes, with limited evidence for a dependable gain.
- **UnitedMet.** MetaRidge-RNA leads by +0.00759 at the author-specimen level. The resolved-specimen estimate remains positive, with an interval spanning zero. The strict-donor estimate is −0.00730. Changes in training support and the scoring unit both matter when interpreting this reversal.
- **GAZE common targets.** The cohort-only comparison has the clearest positive result. On the donor-resolved subset, the paired interval excludes zero within the two historical cohorts. The study-level effects vary. RC20 has Δρ +0.05433 [+0.01921, +0.10264], while RC18 has Δρ −0.00895 [−0.01766, +0.00253]. The cohort-plus-targets result is approximately tied at the all-specimen level and slightly negative with an interval spanning zero on the resolved subset. The result supports a cohort- and task-specific benefit for MetaRidge-RNA. Its transfer to new cohorts remains to be established. [Per-study results](results/studies.tsv)

## A. Held-donor v1.2 comparison

All numbers are study-macro mean Spearman on pooled out-of-fold forecasts. Metabolites use 868 panel-targets from four studies, with 60,539 shared observations. Lipids use 256 panel-targets and 16,244 shared observations from 64 CPTAC-SKCM donors. The complete tables carry medians, BH fractions, and paired confidence intervals for every comparison.

| Method | Metabolites | Lipids |
|---|---:|---:|
| Raw RNA Ridge (core baseline) | 0.02485 | 0.25341 |
| MetaRidge-BulkFormer (core hybrid) | 0.03018 | 0.24397 |
| ProgramHub Direct (core deep learning) | −0.04076 | 0.10018 |
| Elastic Net | 0.03546 | 0.23005 |
| Random Forest | 0.02303 | 0.17843 |
| GPR v1 Pathway | 0.02496 | 0.25341 |
| GPR v2 Hierarchical | 0.02484 | 0.25341 |
| ProgramHub Multi-task | −0.03194 | 0.13061 |
| ProgramHub + fixed Ridge residual | 0.02088 | 0.25913 |
| ProgramHub + fold-selected residual | 0.02501 | 0.25505 |
| OmniPLE Direct | −0.03828 | 0.09722 |

- **Regularized regression.** Elastic Net leads the metabolite point estimates. Its paired Δρ is +0.01061 with a 95% interval [−0.01961, +0.03947], and the gain does not repeat on lipids or the verified metabolite endpoint. Study-level Ridge metabolite means range from −0.1004 to +0.1588.
- **Neural ablations.** Compared with ProgramHub Direct, auxiliary supervision improves the lipid point estimate by +0.03044 [0.00538, 0.05742] in the one-study, single-seed comparison. It also changes the total optimizer budget and supervision. Its lipid score is still −0.12279 below Ridge. The fixed residual raises the ProgramHub-based predictor to 0.25913, but the difference relative to its Ridge reference is +0.00573 [−0.00577, +0.01654]. Fold-selected shrinkage gives +0.00016 metabolite and +0.00164 lipid differences versus Ridge. Both intervals cross zero. OmniPLE and ProgramHub Direct have similar paired performance. The three-seed ProgramHub Direct ensemble reaches −0.04520 and 0.12948.
- **Biological prior.** GPR v1 improves the overall metabolite mean by +0.00011 [0.00003, 0.00019]. On the 75 strictly verified SKCM metabolite coordinates it gains +0.00297 [0.00084, 0.00509] over Ridge. This is an assay-local result on a historically analyzed dataset. GPR v2 does not improve on either A endpoint. The GPR variants are identical to Ridge on the evaluated lipids. Prior biological versus matched-random controls and the strict renal results do not establish a generalizable biological advantage. [Previously reported controls](../docs/metabolic-performance-results/external-paper-v2/README.md)

The neural architecture learns many target- and assay-dependent weights from a small number of donors with paired metabolism. Targets share donors, so 76,783 released measured-or-imputed values do not provide that many independent examples. Ridge can exploit reproducible linear RNA covariance with stronger regularization. Training Huber decreases while validation ranks fluctuate. The protocol also combines several assay modalities, label gaps and upstream imputation in FUSCC. Measurement noise is plausible but was not separately quantified. Mean performance depends on study weighting. The historical 70/30 Ridge M of **0.13360** stays in its original legacy results lane.

## B. Published renal benchmarks

| Method | Author-specimen mean ρ | Strict-donor mean ρ | Strict-donor paired Δρ vs Ridge (95% CI) |
|---|---:|---:|---:|
| Raw RNA Ridge | 0.31017 | 0.26554 | Reference |
| UnitedMet | 0.27614 | 0.21384 | −0.05171 [−0.06603, −0.03496] |
| MetaRidge-RNA | 0.31776 | 0.25824 | −0.00730 [−0.01657, +0.00285] |
| GPR v1 Pathway | 0.31034 | 0.26586 | +0.00031 [−0.00217, +0.00274] |
| GPR v2 Hierarchical | 0.31034 | 0.26704 | +0.00150 [−0.00157, +0.00433] |
| Reference-only RNA MLP | 0.27629 | 0.20459 | −0.06095 [−0.07761, −0.03757] |

The lightweight MLP is the single new model fit for this package. It underperforms Ridge in both views. MetaRidge-RNA has a higher point estimate on author specimens and a lower estimate after strict-donor fitting and scoring. Study-level scores and resolved-specimen intervals put both results in context. The author UnitedMet censored-rank metric is preserved separately, with the previous rerun within 0.009 median Spearman of each published value. The cohort-level results describe historical paper benchmark reuse.

**Chemically verified examples.** Glycine, kynurenine and lactate were selected by documented chemical identity, before plotting their performance. Ridge predicts kynurenine ranks at ρ = 0.874 in RC18 (17 donors) and −0.126 in RC20 (12 donors). Glycine changes from 0.069 to 0.753. These are instructive examples of between-cohort variation and do not establish a biochemical mechanism. The figures show all three compounds and both study results.

### GAZE exact shared-support regrade

| Author checkpoint | Shared chemicals | Shared observed values | Ridge | MetaRidge-RNA | UnitedMet | GAZE frozen |
|---|---:|---:|---:|---:|---:|---:|
| Cohort-only | 179 | 34,695 | 0.30717 | 0.33385 | 0.25962 | 0.01680 |
| Cohort-plus-targets | 15 | 3,087 | 0.19014 | 0.19047 | 0.17139 | −0.00152 |

Shared assay, target identity and specimen coordinates are fixed. These macro means use the original specimen views of RC18 and RC20 and UnitedMet outcomes for both methods on the bilateral observation mask. The named targets are held out from GAZE's training in the joint task and can be present in the other models' references. The regrade compares a frozen transfer model and reference-retrained methods with different exposure. The author GAZE scores and R² on its native scale are [separate](results/gaze_author_metrics.tsv). The resolved-specimen rows in the [paired results](results/pairs.tsv) include donor-clustered intervals with both models rescored on the resolved subset.

## Course presentation

Lead with **ProgramHub Direct + MetaRidge-BulkFormer + Raw RNA Ridge** on the v1.2 outer folds. Use the cross-protocol figure to introduce the RNA-only MetaRidge variant and show the positive and negative contrasts together. Follow with the ProgramHub ablations and the biological-prior extension. The course conclusion distinguishes a promising hybrid result in a specific comparison from the stronger overall case for Ridge as the dependable predictor. [Presentation and report outline](PRESENTATION_REPORT.md) · [ProgramHub failure diagnosis](../programhub_diagnosis/programhub_diagnosis.md)
