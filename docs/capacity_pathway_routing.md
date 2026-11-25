# MetaCOMPASS capacity and pathway routing revision

This comparison starts at PR #14 commit `83976a4`. It separates trainable capacity, biological routing, protein supervision and clinical readout. The folds, archived checkpoints and retrospective interpretation of the clinical cohorts come from the previous benchmarks.

## Why the previous screen could not establish a capacity limit

The earlier Sparse winner registered 758,957 new parameters beside the roughly 10.78 million parameter frozen Foundation. Its 64-dimensional Compact candidate made 280 optimizer updates in the four-epoch screen. The 256-dimensional candidate made 168 updates, used a lower learning rate and changed weight decay, dropout and objective weights. It did not advance. That screen compared bundled recipes, with only short-budget evidence about the wide model.

Multi-GPU training in the reference literature also reflects pretraining scale. Geneformer and scGPT report pretraining on roughly 30 million transcriptomes and 33 million cells respectively. Later Geneformer experiments analyze model and compute scale alongside much larger corpora and input lengths of 2,048 and 4,096 genes. Here, 51 pathway and program tokens enter global attention. The paired CPTAC fitting populations have 1,132 and 1,206 patients in their respective held-cancer folds. Shorter token sequences, fewer patient examples and a reused frozen Foundation enable a different hardware budget. A held-out benchmark of single-cell foundation models also shows why scale alone cannot establish an advantage for a new prediction task. [Geneformer](https://www.nature.com/articles/s41586-023-06139-9) · [Geneformer scaling](https://www.nature.com/articles/s43588-026-00972-4) · [scGPT](https://www.nature.com/articles/s41592-024-02201-0) · [Independent zero-shot evaluation](https://doi.org/10.1186/s13059-025-03574-x)

## Implemented changes

The shared Foundation supplies 44 frozen contextual pathway tokens. The input adds RNA abundance and coverage summaries on all 51 slots, with zero-padded older contextual channels for the seven added programs. The new trainable encoder computes local gene evidence and runs two paths, one directly through reviewed gene–pathway edges and one through EC and reaction memberships. Four positive gene gates and pathway-specific head mixing allow different pathways to use different gene weight patterns. The adaptive arm conditions gates on each patient's observed RNA. The static arm learns weights from gene identity and uses the same present-gene mask. Both normalize by observed weight support. Off-registry weights cannot contribute. The factorization avoids multiplying the full patient, pathway and gene axes together.

The protein decoder retains separate abundance and residual heads and the frozen structured Teacher. The adaptive variant's seven protein program outputs consume their own contextual pathway slots. The static control uses the pooled program head. Both have the same number of weights. This contrast tests the combination of patient-adaptive routing and pathway-local supervision. It does not isolate their individual effects. The inspiration is Pathformer's biologically supported pathway embeddings and T2Pdecoder's separate cross-modal representation and decoder. MetaCOMPASS keeps the pathway axis throughout local distillation and uses predicted relative protein abundance as the supervision target. [Pathformer](https://doi.org/10.1093/bioinformatics/btae316) · [T2Pdecoder](https://www.nature.com/articles/s41467-026-74209-3)

| Arm | Trainable pathway width × depth | Registered Student parameters | Protein supervision |
| --- | ---: | ---: | --- |
| Compact static | 64 × 2 | 759,229 | True pairs |
| Wide static | 384 × 6 | 13,915,965 | True pairs |
| Wide adaptive | 384 × 6 | 13,915,965 | True pairs |
| Wide adaptive RNA-only | 384 × 6 | 13,915,965 | RNA reconstruction only |

Counts are for the actual 14-development-study panel and exclude the frozen Foundation and Teacher. Some task-head tensors are inactive in the RNA-only arm. Each wide Transformer stack alone registers 10,647,552 parameters. The experimental trainer runs all four arms for the same fixed 24-epoch budget, group-balanced batch size 64, and seed 3019 in each prespecified cancer fold. Paired arms share the original local-distillation loss weights, same initial learning rate, and same plateau scheduling rule. Each paired checkpoint is chosen by the original development-only composite. RNA-only is selected by development reconstruction. The development data include only fit and validation proteins after the fixed case QC. External scoring starts after the settings and selected hashes are written. The held-study audit also reports effective rank of patient-pooled tokens and mean channel standard deviation across patients.

```mermaid
flowchart LR
    R["Observed bulk RNA"] --> D["Gene-to-pathway routing"]
    R --> E["Gene-to-enzyme/reaction-to-pathway routing"]
    D --> M["Pathway Transformer"]
    E --> M
    F["Frozen bulk RNA Foundation context"] --> M
    M --> Q["Shared protein projection"]
    Q --> G["Protein abundance and cis residual"]
    Q --> P["Pathway-specific program outputs and Teacher alignment"]
    Q --> C["Native clinical projection"]
    I["Frozen COMPASS-PT offset"] --> L["Clinical logit"]
    C --> L
```

## Clinical information use

The matched-head replay compares the previous 16-channel fitting-only PCA with a learned low-rank projection directly from the native features. Both clinical heads take the same frozen COMPASS offset, normalize using the fit split, start at zero residual and select epochs using development BCE. The native projection retains every input channel and varies rank by the original budget of 2,144 parameters. On the width-384 raw and shared-projection routes, rank is four with 1,740 registered parameters. The PCA alternative has rank 32 after compression. This comparison tests the two end-to-end readout designs. Their effective ranks and parameter counts differ within the cap. Held labels enter scoring and paired bootstraps only. The project evaluates the PR #14 checkpoints and the new arms using the same cohort protocol.

As an initial readout replay, the identical archived PR #14 Sparse checkpoints give macro AUROC/AP of 0.617/0.488 with the original PCA shared-projection route and 0.628/0.498 with the native shared-projection route. The corresponding immune-only replay is 0.637/0.499.

## Measured development comparison

Each paired arm received 1,008 optimizer updates per fold. The results below use the checkpoint chosen by the shared development composite and the native program score at that checkpoint. Program scores summarize relative protein abundance.

| Arm | PDAC best epoch | PDAC composite / program ρ | GBM best epoch | GBM composite / program ρ |
| --- | ---: | ---: | ---: | ---: |
| Compact static | 24 | 0.220 / 0.403 | 24 | 0.210 / 0.379 |
| Wide static | 24 | 0.131 / 0.230 | 24 | 0.097 / 0.139 |
| Wide adaptive | 24 | 0.168 / 0.461 | 19 | 0.150 / 0.411 |

The wider static encoder learns more slowly and reaches its selected checkpoint at the training boundary in both folds. These runs establish its disadvantage under the locked update budget. The matched adaptive routing and local program bundle recovers part of the gap. It scores above the compact model on the development program head, while the compact model retains stronger gene-level prediction. The separate fit components are recorded in the curves. This is a controlled comparison at one seed, one optimizer recipe and one budget per outer fold. Further training and width-specific optimizer tuning remain distinct questions.

## MPS runtime and held-cancer protein results

The run completed 192 epochs and 8,064 optimizer updates across eight fold–arm fits on Apple M5 MPS with CPU fallback disabled. Summed epoch time was 1.51 process-hours with the two folds running in parallel. Median epoch times were 13.2 seconds for compact static, 42.3 seconds for wide static, 38.8 seconds for wide adaptive and 18.2 seconds for the wide RNA-only control. The peak sampled Metal driver allocation was 7.39 GiB per process.

| Paired model | PDAC direct gene ρ | GBM direct gene ρ | PDAC cis plus residual gene ρ | GBM cis plus residual gene ρ | PDAC / GBM native program ρ on rank target |
| --- | ---: | ---: | ---: | ---: | ---: |
| PR #14 Compact Sparse, two-seed mean | 0.197 | 0.205 | 0.384 | 0.433 | 0.349 / 0.358 |
| Compact static, matched budget | 0.168 | 0.172 | 0.378 | 0.433 | 0.324 / 0.320 |
| Wide static, matched budget | 0.073 | 0.060 | 0.344 | 0.419 | 0.151 / 0.087 |
| Wide adaptive, matched budget | 0.073 | 0.099 | 0.343 | 0.416 | 0.373 / 0.326 |

The two held-cancer evaluations use 287 PDAC and 194 GBM cases. The static width and depth increase brings no gene-level gain under this recipe and budget. By holding wide parameter counts fixed, we see that the new routing and local program head recover the targeted program readout, with external gains of +0.222 and +0.239 against wide static. They also slightly exceed the matched compact program head, particularly in PDAC. The broader archived Compact Sparse benchmark remains stronger on gene-level endpoints in both cancers and on the GBM program endpoint.

A better native program head does not imply a universally better frozen representation. For the GBM wide static model, the shared-projection nonlinear frozen program probe reaches 0.496 while its native program head yields 0.087. This indicates a sizable gap between encoded information and how the trained head uses it. In the wide adaptive arm, the nonlinear shared-projection probe reaches 0.386 PDAC and 0.372 GBM, against 0.132 and 0.319 for the matching RNA-only checkpoint. The matched compact model reaches 0.396 and 0.439. Protein supervision yields some recoverable program information, and its effect depends on cancer and readout.

The centered participation ratio of the patient-pooled shared-projection covariance is 2.21 PDAC and 1.71 GBM for the 384-channel adaptive representation, versus 3.47 and 4.34 for the 64-channel matched compact arm. This diagnostic quantifies patient variation in the pooled embedding. It does not measure the full pathway-specific representation rank. More registered channels in this run do not translate into a larger number of strong pooled patient directions.

[Locked checkpoints and settings](capacity-revision-results/selected.csv) · [Curves over equal optimizer updates](capacity-revision-results/paired_training.png) · [Study-level protein endpoints](capacity-revision-results/protein_by_study.csv) · [Native program and pathway scores](capacity-revision-results/protein_pathways.csv) · [Frozen probes](capacity-revision-results/protein_frozen_probes.csv) · [Latent participation ratios](capacity-revision-results/latent_capacity.csv)

## Clinical readout results

The five-cohort reanalysis evaluates 536 patients and produces 510 cohort/model/route estimates across the two heads. Each row below keeps the stated feature route fixed. Development-selected routes and additional fixed routes are available in the tables.

| Checkpoint and clinical feature | PCA AUROC/AP | Learned native AUROC/AP |
| --- | ---: | ---: |
| COMPASS-PT immune only | 0.637/0.499 | 0.637/0.499 |
| PR #14 Sparse paired, shared projection | 0.617/0.488 | 0.628/0.498 |
| Compact static paired, raw | 0.620/0.476 | 0.619/0.468 |
| Wide static paired, raw | 0.587/0.459 | 0.634/0.496 |
| Wide adaptive paired, shared projection | 0.588/0.458 | 0.622/0.483 |
| Wide adaptive RNA-only, shared projection | 0.622/0.477 | 0.614/0.467 |

For the wide adaptive projected route the native-minus-PCA delta is +0.034 AUROC and +0.026 AP. Paired 95% intervals are −0.010 to +0.075 and −0.018 to +0.070. The native shared projection improves over its native raw route by +0.021 AUROC in this seed, with paired 95% interval +0.001 to +0.043. The native shared projection's interval against matched RNA-only spans zero for both metrics. Its paired AUROC interval against COMPASS-PT alone is −0.031 to −0.001. Patient-level resampling conditions on the fitted checkpoint and these historical cohorts. Architectural robustness needs additional seeds and independent cohorts.

Dropping PCA is a defensible readout experiment. It avoids a fixed unsupervised input bottleneck and substantially changes the scores of some wide representations. The amount that transfers depends on checkpoint and route. This table provides no evidence of a reproducible clinical gain from the wider protein-supervised student. The compared native and PCA heads allocate rank differently within the parameter cap, so a positive contrast identifies the full readout design.

[Per-cohort results](capacity-revision-results/clinical_by_cohort.csv) · [Paired native-vs-PCA intervals](capacity-revision-results/native_vs_pca_macro.csv) · [Native route and RNA-only contrasts](capacity-revision-results/clinical_native_macro_intervals.csv) · [Data and weight provenance](capacity-revision-results/provenance.json)

## Implications for the next architecture decision

There is a specific benefit worth carrying forward in the research branch. Pathway-local prediction improves measured program endpoints at matched wide capacity. Its effect on pan-cancer gene prediction is much smaller. A future two-by-two test can separate the patient-dependent gene gates from local program supervision, potentially retaining the better program head at compact capacity. For the wider model the training curves justify testing width-specific optimization and longer development budgets before extrapolating a scaling limit.

If using additional GPU capacity, the strongest scientific use is to vary the size and diversity of the bulk tumor RNA and paired proteomics corpus alongside model capacity, and validate the resulting pretraining transfer on untouched cohorts. This experiment trains a wider Student with a reused Foundation. It does not reproduce a foundation model pretraining run. The native readout merits comparison on those new representations, with the immune-only and trained RNA-only controls fixed.

## Reproduction

Use the existing audited data, fold-specific Foundation and Teacher weights, original PR #14 Sparse checkpoints and the pinned project environment. The search and evaluation artifacts stay in Git-ignored directories. The clinical paired bootstrap reads the local predictions and publishes only cohort and macro contrasts.

```bash
export PYTORCH_ENABLE_MPS_FALLBACK=0
export OMP_NUM_THREADS=3
PYTHON=.venv/bin/python DEVICE=mps bash scripts/run_capacity_revision.sh all
.venv/bin/python -m scripts.summarize_capacity_revision \
  artifacts/capacity-pathway-routing docs/capacity-revision-results
.venv/bin/python -m pytest -q
```

The launcher also accepts `pdac`, `gbm`, `clinical-pca`, `clinical-native` and `archived-native`. A provisioned Linux setup can select `DEVICE=cuda` using the same configurations and model sizes.
