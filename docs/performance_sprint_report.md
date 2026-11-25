# MetaCOMPASS performance optimization sprint

This branch starts at PR #15 commit `0bddc66`. The two historical CPTAC cancer holdouts and the five historical ICI cohorts are fixed. The primary gene endpoint is the original study-macro gene-wise Spearman of the full cis plus residual forecast on the original measured support. The primary protein program endpoint is the study-macro Spearman of an explicitly predicted program against the fixed measured protein rank summary, evaluated separately in each cancer. The clinical endpoints are cohort-macro AUROC and average precision.

The gene targets are 0.420 PDAC and 0.460 GBM. The program target is 0.450. The clinical targets are 0.680 AUROC and 0.550 AP. The main paired protein reference is the two archived PR #14 Sparse seeds, about 0.384 and 0.433 on the gene endpoint. The matched PR #14 immune classifier and strongest historical AP configuration, the development-selected PR #12 fold-local Historical Student replayed in PR #14, are clinical references. Their published averages are 0.637/0.499 and 0.657/0.540 respectively. The fixed PR #14 Historical projected route is also replayed because its earlier macro AUROC was 0.662. Archived predictions are recomputed from weights on the same outer patients. Historical baseline tables and training artifacts remain available.

## Candidate hypotheses, search, and training

| Candidate | Hypothesis | Planned contrast |
| --- | --- | --- |
| Warm Wide, low LR | The existing 384-wide encoder contains useful pathway information and benefits from a small encoder update and new head | Lower LR, less dropout and less decay |
| Warm Wide, higher LR | Faster head adaptation can recover the slow fixed-budget PR #15 run | Higher head LR, lower encoder-to-head ratio and more regularization |
| 192-wide scratch | A smaller model might learn the new cis-anchored objective faster and transfer better | Same decoder with independently initialized four-layer encoder |
| Sparse Trans-Ridge | Reproducible RNA associations across studies carry signal beyond each protein's own RNA | Fit per-gene cross-RNA neighbors while excluding the identical cis gene |
| TCGA RNA factor transfer | A larger, tissue-balanced RNA corpus stabilizes trans-tissue associations and pathway features | Fit a shared RNA basis followed by supervised CPTAC residual transfer |

The neural decoder retains the pathway-local program head. It augments the gene-specific pooled pathway predictor with a learned low-rank global trans branch. The global effect initializes at zero to preserve warm-start predictions. Paired training combines measured abundance and residual Huber, masked per-protein correlation of the cis-plus-residual estimate, local Teacher alignment, separate program supervision, and a lightly weighted global contrastive objective. The cis anchor for this training loss comes from inner out-of-fold cis fits. RNA reconstruction is interleaved in one batch out of five. The matching RNA-only Student uses the same architecture, no paired protein objective and the RNA-only PR #15 initialization when warm-started.

The search uses deterministic successive halving with 8 and 16 epochs and a 44-epoch final budget. Within each paired trial, rank is selected from 75% development cis-plus-residual gene correlation and 25% measured program correlation. Warmup lasts three epochs, followed by cosine decay to the fixed horizon. Width, dropout, weight decay and head/encoder learning rates are recorded per candidate. Every fold sends its best 14M candidate through the full 44 epochs. A medium candidate that beats the Wide arm at the 16-epoch rung receives the same 44-epoch budget and can become the deployment finalist if its final development score is higher. The archived training performed before the selected warm start is recorded separately. [Transformer normalization and warmup](https://arxiv.org/abs/2002.04745) · [Study-paired protein representation transfer](https://www.nature.com/articles/s41467-026-74209-3)

The trans-Ridge branch estimates centered cross-gene RNA–protein residual associations in each fitting study and ranks neighbors using the average signed association. Each gene's predictor fits only its observed residual targets, with equal study-level fitting mass. The TCGA branch fits a label-free tissue-balanced RNA basis after excluding known CPTAC patient IDs, PAAD, GBM, LGG, UCEC and UCS. A regularized fit then maps CPTAC RNA scores into gene residuals and program values. The larger-neighborhood and rank refinement expands the original grid at boundaries where both fold winners landed. Both refinements use development data alone. The reference from the CPTAC DREAM Challenge motivates testing a complementary trans-tissue branch alongside the cis estimate. [CPTAC DREAM benchmark](https://pubmed.ncbi.nlm.nih.gov/32710834/) · [Joint trans-tissue protein prediction](https://pubmed.ncbi.nlm.nih.gov/31870366/)

## Development evidence

The original and refined CPU grids evaluated 60 trans-Ridge and 216 TCGA transfer settings per outer fold. Both fold-local trans-Ridge searches retained 96 neighbors at penalty 6 and residual scale 0.75. Both selected TCGA branches used 256 components from the refined 384-component basis, penalty 16 and residual scale 1. The basis used 7,864 TCGA primary tumors across 26 eligible cancer groups. Known CPTAC case IDs and the specified excluded groups were removed before fitting.

The PDAC run uses 1,132 training and 290 development cases, and the GBM run uses 1,206 training and 309 development cases. Each has 14 development studies. A development-only diagnostic checked whether the gains persisted when each query study was excluded from the cis anchor. It applied the separately selected statistical models with fixed equal coefficients. These comparisons use supervised development studies with held patients.

| Fixed input | PDAC protocol dev gene ρ | PDAC protocol dev program ρ | GBM protocol dev gene ρ | GBM protocol dev program ρ |
| --- | ---: | ---: | ---: | ---: |
| Cross-study cis | 0.38138 | 0.41908 | 0.37598 | 0.44048 |
| Cis and sparse trans | 0.51305 | 0.57908 | 0.49841 | 0.56411 |
| Cis and TCGA transfer | 0.51687 | 0.56406 | 0.50306 | 0.55248 |
| Cis and equal-weight sparse/TCGA | 0.52880 | 0.57948 | 0.51565 | 0.56941 |

## Locked external evaluation

For the final CPTAC blend, each development study uses a cis anchor sourced only from the other development studies. All prediction ingredients remain fitted on the declared training patient subsets. The final residual scale and mixture of neural, sparse and TCGA components are chosen on the development gene and program composite. Standalone and archived predictors are scored as fixed controls. The fully trained Wide is evaluated even when the other width wins development selection. The original PR #15 Wide checkpoint is replayed to measure the combined training and decoder change. The PR #14 immediate Foundation-unfreeze configuration is included because it previously reached about 0.439 GBM gene Spearman. The program score combines a prospective pathway average of predicted protein with an optional learned program head. The measured target uses fixed within-study ranks and coverage. The outer proteins enter scoring after the lock file is written. Patient-level resampling pairs every method with the archived reference, estimating equal-study macro uncertainty conditional on trained weights and the retained studies.

The clinical task compares a nested cohort-calibrated frozen COMPASS-PT reference, symmetric paired/RNA-only Student alternatives, and an extended protein route pool. The latter adds decoded residuals, programs and a TCGA/sparse transfer fusion to the native raw, projected, distilled, additive and immune-conditioned pathway kernels. Pairwise similarity uses per-patient native token normalization. The supervised fit centers the kernel on training patients. The residual target is calculated from cohort-cross-fitted immune predictions, and the residual strength, regularization, and route are chosen on nested development-cohort predictions. Cohort-macro mean of AUROC and AP selects candidates using training cohorts only. The selected head refits within the complete outer development pool. Outer labels first enter score computation after the clinical settings are written. Archived PR #14 clinical odds and selected routes are replayed using their original fit policy as a separate strong control. The same architecture RNA-only Student uses the same declared clinical route grid as the primary paired Student. The raw, native-projected and fusion route families also receive matched head searches. Decoded programs and residuals are evaluated within their own prespecified route family.

The two cancer holdouts and five ICI cohorts have informed earlier research decisions. This sprint is a retrospective benchmark. A genuinely unused clinical or protein cohort is required for prospective confirmation of any point improvement.

## MPS training and held-cancer results

Apple M5 MPS ran 320 total neural epochs and 13,440 optimizer updates with CPU fallback disabled. The combined epoch time across processes was 3.54 hours, with a peak sampled Metal driver allocation of 6.26 GiB per process. The median paired epoch took 45.42 seconds for the low-LR Wide and 25.32 seconds for the 192-wide finalist. These measurements include shared-device contention. The CPU branches used the same patient splits.

Each 14,181,357-parameter Wide completed 44 additional paired epochs and 32 RNA-only epochs. The paired Wide checkpoints selected by development were epoch 15 in PDAC and epoch 22 in GBM, with composite scores of 0.43277 and 0.42882. The high-LR Wide was screened for eight epochs and did not advance. The 3,615,597-parameter finalist completed 44 paired epochs in both folds. Its best checkpoints were epoch 40 in PDAC and epoch 43 in GBM, with composite scores of 0.45944 and 0.45438. Both folds independently selected it as the neural finalist.

Both folds evaluated 161 blend settings on development and locked the same composition. The full gene prediction uses the inductive cis anchor plus an equal combination of the sparse and TCGA residual forecasts. The program prediction averages the gene-derived program summary with the TCGA program decoder. The locked development composite was 0.54331 in PDAC and 0.53049 in GBM. The independent neural checkpoint remained eligible for fusion and was retained for clinical transfer and held-cancer ablations.

| Fixed forecast | PDAC gene ρ | PDAC program ρ | GBM gene ρ | GBM program ρ |
| --- | ---: | ---: | ---: | ---: |
| Cis-Ridge | 0.2960 | 0.3435 | 0.3938 | 0.4980 |
| PR #14 Sparse, two-seed mean | 0.3840 | 0.3490 | 0.4329 | 0.3584 |
| PR #14 Sparse, immediate partial unfreeze | 0.3713 | 0.2721 | 0.4386 | 0.2776 |
| PR #15 Wide, original 24-epoch budget | 0.3433 | 0.3729 | 0.4159 | 0.3258 |
| Wide, 44 additional epochs | 0.3650 | 0.4067 | 0.4013 | 0.4118 |
| Selected neural Student | 0.3746 | 0.4420 | 0.3849 | 0.4201 |
| Sparse trans-Ridge | 0.4502 | 0.5208 | 0.5135 | 0.6320 |
| TCGA RNA transfer | 0.4016 | 0.4464 | 0.5234 | 0.6384 |
| Development-locked blend | **0.4423** | **0.4934** | **0.5381** | **0.6651** |

Across 287 PDAC and 194 GBM patients, the locked blend met both gene targets and both cancer-specific program targets. The paired gene improvement over the PR #14 Sparse two-seed mean was +0.0583 [0.0525, 0.0640] for PDAC and +0.1052 [0.0957, 0.1125] for GBM. It also exceeded the strongest individually replayed gene checkpoints, the 0.3926 PR #14 Sparse seed in PDAC and the 0.4386 immediate-unfreeze control in GBM. The cancer-level native program scores exceeded the best archived frozen probes on the same rank target, 0.4327 in PDAC and 0.4964 in GBM. Those probe references are descriptive. Historical program aggregates that use held-protein observation masks in constructing the predictions estimate a different endpoint.

The locked PDAC gene result averages 0.4814 and 0.4032 across its two studies, so the macro challenge pass coexists with a lower result in one study. All seven protein programs were scoreable in each study. Sparse trans-Ridge alone scores higher than the locked blend in PDAC on both endpoints. This ablation remains a retrospective observation. The GBM blend leads both statistical components on both endpoints.

The longer Wide recipe improved the native program readout relative to the original Wide by +0.0338 [0.0075, 0.0597] in PDAC and +0.0860 [0.0376, 0.1323] in GBM. Its gene score improved by +0.0217 [0.0145, 0.0300] in PDAC and declined by −0.0146 [−0.0252, −0.0037] in GBM. The recipe changed the loss, decoder and optimization schedule together. Separating the contribution of training duration would require a factorial comparison.

[Training curves](performance-sprint-results/neural_curves.png) · [Full loss and runtime traces](performance-sprint-results/neural_curves.csv) · [CPTAC search](performance-sprint-results/statistical_hpo.csv) · [Study-level protein results](performance-sprint-results/protein.csv) · [Program-level results and measured support](performance-sprint-results/protein_programs.csv) · [Patient-paired bootstrap contrasts](performance-sprint-results/protein_paired.csv)

## Clinical results

The five retrospective LOCO folds contain 536 patients. The prespecified extended protein-route selector reached 0.6445 AUROC and 0.4995 AP. Both challenge targets were missed. Compared with the nested COMPASS-PT immune-only calibrator, paired patient-bootstrap differences were −0.0129 AUROC [−0.0269, −0.0011] and −0.0145 AP [−0.0295, −0.0017]. The points also fell below both strong archived clinical settings. The expanded route set selected no residual correction on Hugo and Rose. Relative to nested immune alone, it worsened both metrics on Gide and Riaz and modestly improved both on IMvigor210.

| Fixed benchmark or development-selected route family | Macro AUROC | Macro AP | Macro Brier |
| --- | ---: | ---: | ---: |
| PR #14 matched COMPASS-PT immune only | 0.6374 | 0.4989 | 0.2442 |
| Nested COMPASS-PT immune only | 0.6574 | 0.5139 | 0.2393 |
| Matched RNA-only Student | 0.6478 | 0.5025 | 0.2608 |
| Matched paired Student | 0.6483 | 0.5055 | 0.2420 |
| Protein-projected paired Student | 0.6575 | 0.5138 | 0.2416 |
| Decoded protein residual or program | 0.6494 | 0.5024 | 0.2418 |
| Extended protein routes | 0.6445 | 0.4995 | 0.2480 |
| Archived Historical, fixed projected route | 0.6624 | 0.5249 | 0.2467 |
| Archived Historical, development-selected route | 0.6572 | 0.5402 | 0.2489 |

Under the identical clinical route grid and architecture, paired versus RNA-only changed AUROC by +0.0005 [−0.0061, +0.0066] and AP by +0.0031 [−0.0029, +0.0118]. The paired branch also fell below nested immune alone. The narrower native projection selected only one nonzero correction and effectively reproduced immune-only scores. The two archival configurations replayed both seeds successfully on every cohort. The best individually observed archive seed attained 0.6685 AUROC on the fixed projected route and 0.5443 AP on the development-selected route. Those named archives contextualize the retrospective benchmark.

[Per-cohort results](performance-sprint-results/clinical_by_cohort.csv) · [Macro scores and paired intervals](performance-sprint-results/clinical_macro.csv) · [Locked development routes](performance-sprint-results/clinical_locked_choices.csv)

## Research conclusion and provenance

The strongest gain on the declared protein benchmark comes from combining gene-local transfer and RNA factors learned on tumor RNA. The trained neural Students provided weaker gene forecasts in both held cancers. The better protein prediction did not carry over to a detectable clinical ranking increment in the matched paired-versus-RNA Student comparison. Both clinical targets were unmet. The current evidence supports research use of the protein forecasts under the tested protocol and calls for a fresh clinical cohort before claiming clinical benefit.

The new neural training used one seed, 3019. The archived neural comparators retained both of their documented seeds where available. The paired confidence intervals quantify patient resampling within each fixed study or cohort conditional on fitted models. Additional studies and seeds are needed to estimate those sources of uncertainty. Program predictions estimate measured protein abundance patterns.

[Challenge outcomes](performance-sprint-results/challenge.csv) · [Selected model configurations and weight hashes](performance-sprint-results/neural_selected.csv) · [Source-data, configuration and checkpoint SHA-256 values](performance-sprint-results/provenance.json)

## Reproduction

Use the existing audited local matrices, original PR #14 reference checkpoints and PR #15 warm-start weights. Checkpoints and patient-level assets stay under Git-ignored local paths.

```bash
export PYTORCH_ENABLE_MPS_FALLBACK=0
export OMP_NUM_THREADS=3
export OPENBLAS_NUM_THREADS=2
export VECLIB_MAXIMUM_THREADS=2
PYTHON=.venv/bin/python DEVICE=mps bash scripts/run_performance_sprint.sh all
.venv/bin/python -m scripts.summarize_performance_sprint \
    artifacts/performance-sprint docs/performance-sprint-results
.venv/bin/python -m pytest -q
```

On the tested M5 and PyTorch 2.10 environment, the full suite passed 80 tests with the MPS CPU fallback disabled. The launcher accepts `neural-pdac`, `neural-gbm`, `trans`, `protein-pdac`, `protein-gbm` and `clinical`. Neural checkpoints record optimizer state every four epochs and at rung boundaries. Preserve a partially completed evaluation directory separately before retrying it.
