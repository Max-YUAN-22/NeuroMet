# MetaCOMPASS architecture optimization and information routing

This benchmark starts at PR #12 commit `673732d`. The PR #10–#12 checkpoints, commands and results remain available as baselines. This branch evaluates new fitting recipes and transfer routes on the same audited local matrices.

## Source audit

For each patient, the Sparse and Dynamic encoders return raw pathway features `H = net.tokens(...)`. The historical Structured Student takes the Foundation pathway features as `H`. The Adapter and shared Projection produce `Q = project(adapt(H))`. The extra branch `P = align(Q)` in the reference students, or `local_distill(Q)` in the Structured Student, is trained as the local protein representation. The gene decoders pool `Q` over annotated pathways and add a study offset. The Program and global Contrastive heads pool `Q` over the pathway axis. External inference uses the mean training-study offset. This mean is algebraically equivalent to averaging the affine predictions from all fitted studies.

| Stage B objective | Raw encoder | Adapter | Shared projection Q | Aligner P | Terminal parameters |
| --- | --- | --- | --- | --- | --- |
| Measured abundance | ✓ | ✓ | ✓ | | Abundance loadings, bias, study embedding |
| RNA-unexplained residual | ✓ | ✓ | ✓ | | Residual loadings, bias, study embedding |
| Program | ✓ | ✓ | ✓ | | Program head |
| Global paired contrastive | ✓ | ✓ | ✓ | | Global head |
| Local distillation | ✓ | ✓ | ✓ | ✓ | Local adapter to the Teacher width when needed |
| PR #12 masked RNA, Sparse or Dynamic | ✓ | | | | RNA reconstruction decoder |

Here the raw encoder is the trainable Sparse or Dynamic reference encoder. The Frozen Foundation has no gradient. For newly trained partial and staged arms, only its final Transformer block and output normalization receive gradient. The historical Structured Student has no trainable raw encoder under complete Foundation freezing. Tensor tracing uses real PDAC development batches and the exact PR #12 checkpoints. Synthetic CPU/MPS unit tests verify the branch-specific parameter gradients, the independent abundance and residual loading slices, and numerical equivalence of the two study-offset calculations.

The PR #12 clinical route for the new encoders reads H directly. Protein objectives influence H through upstream gradients. Clinical inference bypasses Q, P and decoded protein measurements. The historical comparison instead reads P, creating a readout difference between encoder families. P is a separate supervision target and need not preserve all information in Q. We evaluate H, Q, P, concatenated H+Q, decoded abundance, decoded residual and program outputs directly. Gene prediction routes include the pathway means and fixed, zero-sum within-pathway contrasts of the predicted gene values. Actual test proteins are required only for scoring, and the outputs represent relative protein abundance programs.

We also found an input masking inconsistency in the earlier cis-residual target fit. The original fit used zero-filled normalized RNA even for unobserved input coordinates. The external anchored cis prediction uses an explicit missingness mask. The new trials retain missingness in the train cross-fit and dev cis estimators. Prior training and published metrics remain reproducible through their existing entry points.

## Locked development search

Each cancer uses the original PR #12 split, exclusion hashes, frozen Foundation and pretrained fold-local protein Teacher. Search reuses the original data normalization and gene panel. The shared inventory reads source RNA and protein to reproduce the previously fixed case eligibility and coverage QC. After eligibility, candidate datasets load development protein values only. Held-cancer RNA reproduces the de-duplication and exposure checks. No held-study protein outcome enters candidate training, ranking or stopping. A separate command scores held studies after the family-specific selection manifest is written.

This is deterministic multi-fidelity search with a designed candidate panel and successive promotion. Twenty candidates per cancer cover the historical Structured Student, Sparse Encoder and Dynamic Encoder. Candidate settings vary Student learning rate (0.00035–0.002), batch size (32 or 64), model width (64, 128, 256), trainable reference Transformer depth (2, 4, 6), dropout, weight decay, relative protein losses, and Foundation policy. The historical Student has no standalone Transformer depth or dropout factor. Each candidate starts with four epochs. At least two per family advance to 14 epochs. All three Sparse Foundation-policy controls advance to the same budget using the same width, losses, batch, dropout and optimizer recipe. The highest-ranked candidate in each family advances to a 72-epoch ceiling. AdamW and ReduceLROnPlateau continue across rungs. The allowed stopping criterion is eight unimproved epochs after at least 20 epochs. The second seed retrains each selected family recipe. The matched RNA-only models use the same architecture and Foundation policy, with independent RNA-only checkpoint selection and a 44-epoch ceiling. Their shared and locally projected features both receive masked RNA reconstruction supervision.

The fixed ranking objective uses 55% macro study direct gene Spearman, 25% macro study gain over cis-Ridge, and 20% macro study program Spearman. Development cis predictions fit the corresponding training study, and protein scaling uses only its fit partition. Several factors move together in some screen candidates. The search tests configurations. The matched Foundation-policy comparison isolates its scheduling factor at the 14-epoch budget. Foundation adaptation averages no external data and updates the final block at 15% of the Student learning rate. Staged adaptation starts at epoch 3. The same learned block is transferred with its associated Student checkpoint. We also replay all three equal-budget Sparse control checkpoints on their held cancer and transfer the three PDAC controls to clinical LOCO.

## Frozen probes and clinical comparison

Each fixed route is evaluated with linear and nonlinear frozen probes. All input routes use the same 16-channel budget and fit-only randomized PCA when their native width is higher, with deterministic row subsampling. Routes with fewer channels are zero-padded. The linear probe fits per-pathway masked Ridge. The nonlinear probe uses a shared hidden layer and pathway-specific outputs at a fixed training budget. Outer outcomes use measured relative-abundance gene ranks within each study and a fixed pathway support rule. Direct and residual gene endpoints use the original PR #12 scoring. Original T2Pdecoder and other reference results remain in the PR #12 report.

In five-cohort ICI LOCO the protein training source is fixed to PDAC. A single additive clinical architecture of the same input and hidden widths evaluates each route, including the exact PR #10 Structured checkpoint and matched RNA-only controls. Each clinical outer fold builds the calibration and preprocessing from the fitting subset of the four development cohorts. Inner development labels select calibration regularization, checkpoint epoch and the explicitly reported development-selected route. The held cohort contributes labels only to final AUROC, AP, Brier, paired stratified patient bootstrap, and rank comparisons. The correction starts at zero, and epoch zero is eligible. This design tests information routing under one controlled fusion family. The five held cohorts and both CPTAC cancer sets are retrospective benchmarks that already informed development.

## Measured routing audit on the original checkpoints

The real transfer tensors have 536 rows across the five cohorts and 51 pathway/program slots. For PR #12 Sparse, H, Q and P each have 128 channels and H+Q has 256. For PR #10 Structured, H has 386 channels, Q and P have 128 each, and H+Q has 514. The abundance and residual routes each have 16 within-pathway features. The program route has one channel in each of seven program slots. The common fitting transform yields 16 input channels and the same 2,144 registered clinical parameters for all routes.

In real paired PDAC audit batches, median norms on the shared projection were 0.039 for abundance, 0.035 for residual, 0.087 for program, 0.874 for the unweighted global contrastive loss, and 0.048 for local distillation. Only the local objective reached P, with median norm 0.041. These are unweighted loss gradients, so their sizes should be interpreted alongside the configured loss weights. For the Sparse checkpoint, the macro development nonlinear probe across all pathways favored H over Q (0.367 versus 0.351). In the curated subset, decoded abundance reached 0.411, compared with 0.376 for H. Clinical effects also vary by original family. The historical fold-local Student raised AUROC from 0.627 on H to 0.662 on Q, with AP 0.522 and 0.525. The Sparse Student had the same rounded AUROC of 0.621 and AP 0.485 versus 0.493. The Dynamic Student changed from 0.615/0.476 to 0.626/0.487. The macro paired AUROC intervals for projected versus raw included zero in both seeds of each family. These are matched-head replays, with the original results retained in the reference report.

The compressed routes answer a capacity-matched transfer question. PCA can discard task-relevant dimensions. The published PR #10 and #12 results use their original feature widths and fusion heads. We retain and label them separately. The original PR #12 RNA-only checkpoint updates its raw reconstruction path. Its shared and locally projected routes serve as untrained-projection controls. The optimized paired-versus-RNA comparison uses matched recipes with explicitly trained RNA-only projection routes.

## Measured hyperparameter search

All three families in both cancer folds selected the Compact recipe through the development-only promotion rule. This recipe uses width 64, a Student learning rate of 0.002, batch size 32, weight decay 0.003 and a frozen Foundation. Sparse and Dynamic use two Transformer layers and dropout 0.05. The historical family has no separate Transformer and uses dropout 0. Across the recipe, the relative weights for abundance, residual, program, global and local distillation are 1.00, 0.60, 0.45, 0.03 and 0.50. Sparse and Dynamic also use masked RNA weight 0.30. The same recipe was retrained with seeds 3019 and 7133.

| Family | Registered Student parameters¹ | PDAC selected epochs | PDAC mean development score | GBM selected epochs | GBM mean development score |
| --- | ---: | --- | ---: | --- | ---: |
| Historical Structured | 460,119 | 53, 49 | 0.166 | 53, 64 | 0.165 |
| Sparse | 758,957 | 33, 36 | 0.264 | 38, 38 | 0.245 |
| Dynamic | 628,193 | 34, 45 | 0.258 | 28, 45 | 0.243 |

¹ Excludes the frozen Foundation and includes registered RNA-control and width-matching projections. Some parameters are inactive under the paired objective. The widest and deepest configurations were evaluated on MPS alongside Compact.

Every selected paired checkpoint comes after epoch 25. On the matched PDAC development scoring replay, the original historical, Sparse and Dynamic models score 0.143, 0.223 and 0.207. The final recipes raise those means to 0.166, 0.264 and 0.258 respectively. This establishes a Stage B development benefit under the new recipe and search. The winner changes learning rate, capacity, batch, loss weights and training horizon together. Variable batch sizes also change optimizer steps per epoch. The results cannot assign the whole gain to one hyperparameter.

| Matched Sparse Foundation policy | PDAC best development score through epoch 14 | GBM best development score through epoch 14 |
| --- | ---: | ---: |
| Frozen | 0.1844 | 0.1926 |
| Final block trainable from epoch 1 | 0.1863 | 0.1904 |
| Final block trainable from epoch 3 | 0.1814 | 0.1865 |

The immediately trainable block receives nonzero real proteomic gradients in both folds from epoch 1. The staged block has zero gradient at epoch 1 and nonzero gradient at epoch 3. The benefit of the immediately trainable policy is small and changes direction across cancer folds. This controlled comparison covers the final block at one seed and a 14-epoch budget.

## Held-cancer protein prediction and frozen transfer

The M5 run completed 40 screening trials, 16 promotions and 24 final paired or RNA-only training schedules across seeds 3019 and 7133. Across unique training trajectories it recorded 1,290 epochs and 84,812 optimizer updates. Summed epoch time was 2.17 process-hours with overlap between the two folds. Peak sampled process RSS was 2.21 GiB and Metal driver allocation was 4.37 GiB. Native MPS ran with CPU fallback disabled. The matched development replay in GBM gives 0.140, 0.212 and 0.206 for the original Historical, Sparse and Dynamic checkpoints. The optimized development means for those families are 0.165, 0.245 and 0.243.

The two external cancers retain 287 PDAC and 194 GBM cases. Values are equal-study means over both training seeds, with the fixed PR #12 gene and pathway panels and within-study rank endpoints.

| Family | PDAC direct gene ρ old → optimized | GBM direct gene ρ old → optimized | PDAC cis plus residual gene ρ old → optimized | GBM cis plus residual gene ρ old → optimized |
| --- | ---: | ---: | ---: | ---: |
| Historical Structured | 0.097 → 0.114 | 0.100 → 0.127 | 0.360 → 0.361 | 0.422 → 0.423 |
| Sparse | 0.154 → 0.197 | 0.175 → 0.205 | 0.371 → 0.384 | 0.431 → 0.433 |
| Dynamic | 0.140 → 0.177 | 0.170 → 0.184 | 0.359 → 0.370 | 0.418 → 0.416 |
| Cis-Ridge reference | 0.296 | 0.394 | — | — |

The selected Sparse recipe improves cis plus residual pathway ρ from 0.266 to 0.337 in PDAC and from 0.352 to 0.423 in GBM. Gene-level residual gains are smaller and depend on cancer and family. Direct native prediction remains below cis-Ridge. Original official T2Pdecoder and all other prior baselines are still available with their archived settings and results. [Original reference benchmark](reference_architecture_review.md)

The frozen program probes separate representation effects from gains in fitted heads. For the optimized Sparse paired model, these are the two-seed mean results on identical measured protein support.

| Sparse feature route | PDAC linear / nonlinear program ρ | GBM linear / nonlinear program ρ |
| --- | ---: | ---: |
| Raw H | 0.417 / 0.392 | 0.400 / 0.369 |
| Shared projection Q | 0.403 / 0.387 | 0.379 / 0.386 |
| Local distillation P | 0.411 / 0.402 | 0.364 / 0.343 |
| H+Q fusion | 0.411 / 0.399 | 0.394 / 0.409 |
| Decoded abundance | 0.406 / 0.393 | 0.417 / 0.422 |
| Decoded residual | 0.357 / 0.337 | 0.391 / 0.385 |
| Matched RNA-only H | 0.366 / 0.361 | 0.358 / 0.367 |
| Matched RNA-only Q | 0.348 / 0.362 | 0.342 / 0.345 |

The Sparse raw nonlinear program scores improve from 0.264 to 0.392 in PDAC and from 0.261 to 0.369 in GBM relative to PR #12. GBM benefits more from abundance or fusion than from P. At the same time the Dynamic shared projection is stronger than matched RNA-only for PDAC and weaker for GBM. H, Q and P each preserve different information under this study-relative probe.

The equal-budget Sparse Foundation experiment gives PDAC cis plus residual gene ρ of 0.370 frozen, 0.371 immediate, and 0.364 staged. The GBM values are 0.438, 0.439 and 0.431. The final-layer policy has little gene-rank effect relative to HPO improvements on the PDAC split. The external comparison uses each policy's own development-selected checkpoint.

[Screening](architecture-optimization-results/screening.csv) · [Promotions](architecture-optimization-results/promotion.csv) · [Final configurations and SHA-256](architecture-optimization-results/selected.csv) · [Training curves](architecture-optimization-results/development_training.png) · [Real gradient traces](architecture-optimization-results/legacy_gradient_routes.csv) · [External protein](architecture-optimization-results/external_native_by_study.csv) · [Frozen probes by study and seed](architecture-optimization-results/external_probes_by_study.csv)

## Measured ICI feature ablations

The full matched-head benchmark completed 920 cohort/model/route estimates for 536 patients across five outer cohorts. All 410 corresponding PR #10, PR #12 and immune rows matched the initial baseline replay exactly. The baseline's first run misread the historical study-count field as a collection. That integration error was corrected and the five-fold replay reran from the unchanged checkpoints.

Values are macro AUROC/AP across the same five cohorts. The fixed route rows are prespecified ablations. Each development-selected route is picked by BCE within its clinical outer fold. Earlier published head results remain separate because the matched head and PCA differ.

| Checkpoint and training | Raw H | Shared Q | Local P | H+Q | Abundance | Residual | Program | Development-selected |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen COMPASS-PT only | 0.637/0.499 | — | — | — | — | — | — | — |
| PR #10 Structured paired | 0.633/0.499 | 0.634/0.497 | 0.604/0.496 | 0.634/0.496 | 0.628/0.496 | 0.627/0.511 | 0.638/0.499 | 0.603/0.495 |
| PR #12 fold-local Historical paired | 0.627/0.522 | 0.662/0.525 | 0.652/0.529 | 0.662/0.521 | 0.656/0.510 | 0.651/0.494 | 0.626/0.497 | 0.657/0.540 |
| Optimized Historical paired | 0.627/0.522 | 0.632/0.496 | 0.642/0.505 | 0.639/0.495 | 0.632/0.497 | 0.644/0.509 | 0.637/0.499 | 0.630/0.490 |
| Optimized Historical RNA-only | 0.627/0.522 | 0.656/0.501 | 0.661/0.518 | 0.653/0.504 | — | — | — | 0.652/0.510 |
| Optimized Sparse paired | 0.602/0.473 | 0.617/0.488 | 0.619/0.499 | 0.616/0.483 | 0.623/0.489 | 0.629/0.490 | 0.630/0.493 | 0.601/0.486 |
| Optimized Sparse RNA-only | 0.638/0.492 | 0.626/0.483 | 0.621/0.486 | 0.619/0.478 | — | — | — | 0.634/0.484 |
| Optimized Dynamic paired | 0.613/0.486 | 0.633/0.494 | 0.630/0.495 | 0.633/0.494 | 0.631/0.495 | 0.624/0.497 | 0.631/0.491 | 0.609/0.487 |
| Optimized Dynamic RNA-only | 0.623/0.480 | 0.622/0.480 | 0.622/0.478 | 0.619/0.466 | — | — | — | 0.612/0.466 |

For the optimized Sparse model, Q raises macro AUROC and AP by about 0.016 and 0.015 over H. For Dynamic the increases are about 0.020 and 0.008. The paired Q-vs-H AUROC interval excludes zero in the first seed of each family and includes zero in the second. For neither family does Q provide a reproducible advantage over immune-only or the same-route trained RNA-only control. The optimized Historical P route also trails its RNA-only counterpart. The original fold-local Historical replay remains informative. Its best route cannot identify a paired-protein effect without its own matched RNA-only checkpoint. The new matched comparison supplies that control under the optimized recipe.

| Held cohort | Immune-only AUROC/AP | Optimized Historical AUROC/AP | Optimized Sparse AUROC/AP | Optimized Dynamic AUROC/AP |
| --- | ---: | ---: | ---: | ---: |
| Gide | 0.781/0.830 | 0.772/0.824 | 0.654/0.709 | 0.691/0.761 |
| Rose | 0.706/0.352 | 0.671/0.335 | 0.678/0.410 | 0.682/0.376 |
| Hugo | 0.474/0.583 | 0.414/0.559 | 0.446/0.584 | 0.433/0.567 |
| Riaz | 0.558/0.310 | 0.629/0.320 | 0.560/0.304 | 0.567/0.307 |
| IMvigor210 | 0.668/0.420 | 0.666/0.414 | 0.670/0.423 | 0.672/0.422 |

The table uses the prespecified development-selection rule for the optimized paired arms. Sparse gains AP in Rose and loses more AP in Gide. Historical gains AUROC in Riaz with worse Brier than immune-only there. The matched frozen/immediate/staged Foundation routes give macro AUROC of 0.606/0.621/0.605 when selecting the route on development BCE. The immediate-versus-frozen paired macro AUROC interval is −0.015 to +0.052. These comparisons support a cohort-dependent result, with no consistent benefit from last-block adaptation.

[Per-cohort scores and ranking diagnostics](architecture-optimization-results/clinical_metrics.csv) · [Across-cohort spread and seed means](architecture-optimization-results/clinical_macro_by_seed.csv) · [Paired intervals](architecture-optimization-results/clinical_macro_intervals.csv) · [Fold-specific development choices](architecture-optimization-results/clinical_selection.csv)

## Conclusion

The original clinical route bypasses a directly protein-optimized representation, and controlled routing changes do affect discrimination. Stage B training was also under-optimized on the tested protocols. The longer development-selected recipes improve direct protein prediction on both cancers and recover transferable protein information in several frozen readouts. Both effects are measurable.

Neither effect explains the missing clinical increment by itself. The optimized Sparse and Dynamic projections recover some of the loss from using H, and still lack a stable gain over the immune and matched RNA-only controls. The equal-budget last-block comparison gives the weakest support for a dominant bottleneck in Foundation freezing. It evaluates one layer, one seed and a fixed training recipe. The present result supports unstable conditional clinical signal in these cohorts under the tested training and matched additive head. It leaves the existence of a transferable protein-specific benefit in an independent clinical population unresolved.

[Full data, configuration, checkpoint and route-shape manifest](architecture-optimization-results/provenance.json)

## Reproduction

Use the pinned project environment, audited study archives, the original PR #10 weights and the PR #12 fold-local preprocessors, Teachers and Foundations. Experimental checkpoints, optimizer state and patient-level data stay under Git-ignored directories.

```bash
export PYTORCH_ENABLE_MPS_FALLBACK=0
export OMP_NUM_THREADS=3
PYTHON=.venv/bin/python DEVICE=mps bash scripts/run_architecture_optimization.sh all
.venv/bin/python -m scripts.summarize_architecture_optimization \
    artifacts/architecture-optimization docs/architecture-optimization-results
.venv/bin/python -m pytest -q
```

The launcher accepts `audit`, `pdac`, `gbm` or `clinical` as independent stages. Completed search rungs can be resumed in the original working directory. Preserve an incomplete evaluation directory under a separate path before retrying it. `DEVICE=cuda` selects the corresponding CUDA route in a provisioned environment.
