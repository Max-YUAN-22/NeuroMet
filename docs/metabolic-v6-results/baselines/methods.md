# Inductive statistical comparators and v5 replay

Each development fold holds out one of CAMP PRAD, ICC, DLBCL and BRCA1. The other three studies, non-Lung CCLE development donors and the available additional training cohorts supply fitting pairs. Every method uses the same study-specific ranked metabolite targets, donor ordering and target registry. A target requires at least eight measurements across at least two fitting sources. Held-study scoring requires eight observed outcomes and nonzero outcome variance. A constant finite forecast scores zero for a scorable target. The primary metric gives each of the four held studies equal weight.

**Pooled Ridge and RBF.** Each estimator standardizes complete native-unit or within-sample-ranked RNA using the fitting data. The 60% coverage filter and variance threshold operate on observed measurements. Absent query values take the fitting mean. Exact weighted ridge regression includes an unpenalized intercept and operates separately on the observed training donors for each metabolite. The RBF kernel uses the mean squared standardized expression distance over fitting genes, with bandwidth fixed before scoring. The penalty grid is 0.05, 1 and 8 on a width-normalized Gram matrix. Sources have equal total weight, with equal total weight per CCLE lineage within source.

**Source-specific Ridge.** A separate ridge estimator fits each source's gene statistics, assay coverage and coefficients for each target. Prediction averages the contributing source estimates equally. The restricted encoder vocabulary and an additional full-transcriptome comparator test the feature-space assumption. The latter uses the union of measured DepMap genes and the project vocabulary. Duplicate symbols and ambiguous Ensembl matches are excluded. Each source retains up to 19,193 variable genes in the first four development folds. The registered COMPASS annotation provides iPOP Ensembl-to-symbol identities. FUSCC uses the matching GENCODE v26 gene-name field from its recount3 annotation. The input transformations for a query depend only on its own RNA and fitting statistics.

**Lasso and Elastic Net.** Both sparse models screen the 192 genes with the largest absolute weighted covariance for each target using fitting donors. Lasso uses penalties 0.005 and 0.025. Elastic Net uses penalties 0.01 and 0.04 with an L1 ratio of 0.25. All candidates are evaluated in the same held-study folds. Li and Ritchie used LASSO and other predictors for cross-tissue transcriptome-to-metabolite imputation. Lasso is also an inductive comparator in the UnitedMet paper. Our models apply that method family with local training and study-level tuning. The published UnitedMet algorithm jointly fits target-cohort RNA. The project separately reproduced its RC18 author notebook with 4,000 SVI steps. Its reported median of 0.230 on the author's 709-metabolite evaluation used different target access and scoring eligibility. [Li and Ritchie](https://doi.org/10.1096/fj.202101921RR) · [UnitedMet](https://doi.org/10.1038/s43018-025-00943-0) · [Author-replication protocol](../../metabolic_v3_benchmark.md)

**Selection and reuse.** The selection record contains the winner for each method family, fitting matrix hashes, gene-identity order, and code hash. All candidate scores, including lower-scoring configurations, are retained. The forecast archive contains one model-by-study prediction matrix, ordered sample IDs, the common target axis and the training-only support mask. Dataset-dependent changes in support preclude attributing differences between the staged development runs exclusively to new samples.

Run after preparing the v6 datasets and GBM identity files from the repository root.

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python -m metacompass.v6_v5_audit
python -m metacompass.v6_baselines develop
python -m metacompass.v6_baselines lock
python -m scripts.v6_baseline_oof
python -m pytest -q tests/test_v6_baselines.py
```

The historical audit needs the saved v5 development confirmation checkpoints. Regenerate them with the matching eight-epoch v5 confirmation command when using a fresh checkout. The files immediately above this folder report donor sampling, observed gene coverage, realized residual amplitude, and the input-distribution shift. [V5 reproduction](../../metabolic_v5_research.md)
