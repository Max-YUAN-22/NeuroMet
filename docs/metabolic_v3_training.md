# MetaCOMPASS v3 training and topology benchmark

This implementation starts at PR #17 commit `3e11dfa`. The endpoint is prediction of measured metabolite ranks in a previously held study. PR #17's frozen v2 score of 0.073 remains a historical transfer baseline.

## RNA corpus and held-study policy

All four UnitedMet studies are excluded from RNA pretraining. The corpus construction also excludes TCGA KIRC, KICH, KIRP, GBM and LGG, kidney and brain CPTAC studies, the previously reserved PDC000439 study, known held CPTAC case aliases and CAMP GBM specimen aliases. Phase 2 uses CAMP GBM RNA only for exact profile overlap checks. The masked RNA development partition is the complete TCGA LUSC and CPTAC PDC000120 split. Identity, assay-member and expression-profile checks remove duplicates before fitting the RNA normalization. The resulting corpus has 8,234 fitting and 619 development rows on 3,793 gene identifiers. Undocumented cross-release aliases remain unresolved. The main result uses the same 246 UnitedMet tumor samples, raw relative measurements, reference-support criterion and four outer studies as PR #17.

## Architecture and controls

The Human-GEM compiler retains the reviewed Ensembl and chemical axes. GPR trees use a normalized soft minimum for AND and soft maximum for OR. Unobserved required subunits set observed-clause support to zero. A missing alternative leaves observed OR evidence available. Substrate and product edges retain coefficients, signs, reaction bounds and compartment-specific species. Forward and reverse updates share the reaction representation and have distinct role gates. A coefficient-dependent sparse gather and accumulation operates over edges. The 96-wide pilot uses two exchange blocks. The primary encoder uses width 128 and four blocks. Reaction and species channels are stored in a rank-12 factorization and can be lifted to the patient representation width. The measured-assay head combines a global readout with a local readout where an analyte has a unique graph link. It predicts a relative abundance rank.

The full 12,748-reaction graph was exercised in CPU and MPS forward and backward diagnostics. The trained config uses 1,194 reactions, 1,423 compartment-specific species and 4,697 directed ports selected before supervision. Selection keeps up to four incident reactions per mapped species, prioritizing recorded GPRs and smaller reaction membership. It retains every annotated shared chemical identity through a graph-linked readout where a linked species is present. The graph control rewires species ports within compartment, reaction direction class and substrate or product role. Per-reaction role degrees, per-species role degrees and coefficients attached to reaction ports are preserved. GPR genes are permuted within equal occurrence-degree strata. The generic model uses the same learned width, slot counts, parameter count and decoder availability, with no biochemical routing in its generic exchange or slot assignments.

RNA pretraining masks 30% of measured positions and minimizes an observed-only Huber loss. AdamW uses warmup and cosine scheduling, gradient clipping and development checkpoint selection. A 96-wide real graph receives three pilot epochs. Each 128-wide mode has a ten-epoch common budget and repeats at seeds 3019, 7133 and 9419. Registered model size and device memory are measured in each run. The original MPS downstream attempt exposed incorrect gradients from a native LayerNorm with a zero upstream adjoint. The supervised path uses equivalent explicit normalization and a target-sized decoder. Partially adapted models cache the frozen graph prefix. Frozen, partially trainable, fully trainable and pure supervised heads passed real-data update diagnostics on Metal with CPU fallback disabled.

## Development-only optimization

All 12 inner reference/validation combinations use study-isolated fits. The selection objective is the equal-validation-study mean of median measured-analyte Spearman. Per-analyte outcomes use fitting-study empirical percentiles and mask missing observations. The two frozen head dropouts, partial/full updates, a direct supervised head and three frozen graph-kernel weights share the same input data and scoring panels. The residual head fits study-cross-fitted RNA Ridge residuals with a Huber and within-study correlation objective. Early stopping uses only inner validation outcomes. After selecting a regime, the median selected epoch determines final refitting on all three outer reference studies. No held measured outcomes enter these fits.

The first development validation found stronger generic RNA performance than the corresponding real-graph candidate. Three targeted refinements test the causes. The first removes fitting-study RNA/latent location shifts and balances measurement support across training studies. The second preserves individual annotated enzyme RNA features from each analyte's immediate reaction neighborhood. The third rescales local assay channels using fitting-study means and standard deviations with a 0.0003 floor. In the first outer fold's development data their median standard deviation is about 0.0004–0.0007 in the real graph, while global channels vary by about 0.10–0.59. Separate anchored and direct heads test whether the local signal was suppressed by this scale mismatch. All refinements compare real, randomized and generic alternatives on the same development panels. The generic neighborhood control samples the same number of genes without using compound-gene connectivity. A study-centered RNA-only Ridge control measures changes from domain handling alone. The final choice for each topology is made from development scores. A second matched ablation fixes the real-graph strategy, epochs, anchor and coefficient for all topologies.

All four fold forecasts and checksum manifests are written before opening outer outcomes. The primary comparison replays PR #17's inductive Ridge and pathway controls with matched supports and scoring. Its fully masked target-RNA UnitedMet estimates share the held outcome panel and remain a distinct transductive reference. Scores are Spearman against measured held outcome ranks, with percentile-scale MAE/RMSE in per-analyte results. Native abundance error and flux require independently calibrated measurements.

## Measured results

The primary endpoint is the mean of the four held-study median metabolite Spearman scores. Ridge and the pathway model replay the PR #17 inductive protocol. The selected real graph is the v3 pipeline picked by nested study validation. It is also the real member of the fixed topology comparison.

| Model | CPTAC | CPTAC_val | RC18 | RC20 | Mean |
|---|---:|---:|---:|---:|---:|
| Inductive Ridge | 0.186 | 0.251 | 0.190 | 0.248 | **0.219** |
| Inductive pathway model | 0.131 | 0.269 | 0.158 | 0.180 | 0.184 |
| Selected v3 real graph | 0.178 | 0.230 | 0.173 | 0.263 | 0.211 |
| Matched randomized graph | 0.177 | 0.234 | 0.172 | 0.263 | 0.212 |
| Matched generic RNA | 0.180 | 0.236 | 0.175 | 0.261 | 0.213 |
| Direct v3 real graph head | 0.136 | 0.186 | 0.169 | 0.212 | 0.176 |

The scored panel has 120, 100, 114 and 117 metabolites, respectively. Within the 63, 56, 59 and 63 scored graph-mapped assays, the macro median is 0.209 for the selected real graph and 0.223 for Ridge. Across all scored assays, the real graph improves on Ridge for a mean of 43.5% of assays per study. The separately tabulated UnitedMet model observes target RNA with fully masked target metabolite labels and scores 0.164 on the same outcome support.

The selected real graph misses the primary Ridge target by 0.0077 Spearman. The four-study mean paired difference has a 95% interval of [−0.0260, +0.0039]. Real versus randomized is −0.0004 [−0.0056, +0.0085]. Real versus generic is −0.0020 [−0.0092, +0.0093]. These are percentile intervals from 160 matched patient resamples within each of the four fixed studies. They describe uncertainty on this panel. With four studies, uncertainty about performance in a new study remains substantial.

The predeclared low-dropout frozen regime scores 0.2202, a difference of +0.0014 from Ridge with interval [−0.0137, +0.0093]. This regime diagnostic remains separate from the deployment rule selected in development. Partial and full adaptation score 0.2183 and 0.2131. Across the three single-seed evaluations, the matched real graph scores 0.2138, 0.2109 and 0.2105. The final pipeline aggregates seed forecasts before scoring.

The development-only iterations identified a feature-scale bottleneck and evaluated centered inputs, enzyme-local priors and normalized local decoder channels before scoring the holdouts. The enzyme-local kernel was selected for CPTAC_val. The initial direct-residual, frozen-high and frozen-low strategies remained selected for CPTAC, RC18 and RC20, respectively. Validation improvements therefore did not translate into a stable held-study gain. The directly trained real graph head improves on the archived v2 frozen transfer result of 0.073, while the matched real topology does not show incremental value over either structural control. Shared support is limited and the RNA masking losses were nearly identical across topologies. These experiments leave open whether stronger metabolite supervision and broader chemical coverage can improve transfer. They provide no independent test of biochemical mechanism or flux.

The 96-wide pilot ran 258 optimizer updates. Each of the nine 128-wide runs had 593,642 pretraining parameters and 860 updates. Best held RNA Huber losses were 0.1874–0.1879 for the real graph. All nine runs selected epoch 10, the end of the matched budget, so longer RNA pretraining remains unevaluated. The maximum Metal driver allocation recorded in pretraining was 1.08 GiB and host peak RSS was 1.27 GiB. All 100 tests passed after final evaluation.

[Training curves and held-study plot](metabolic-v3-training-results/training_and_transfer.png) · [Per-metabolite results](metabolic-v3-training-results/per_metabolite.csv) · [Paired uncertainty](metabolic-v3-training-results/paired.csv) · [Seed results](metabolic-v3-training-results/seeds.csv) · [Pretraining checkpoint hashes](metabolic-v3-training-results/pretraining_models.csv) · [Data, split, configuration and fitted-head hashes](metabolic-v3-training-results/provenance.json)

## Reserved extension partitions

The candidate CAMP extension reserves 80 GBM tumor samples. The split excludes 220 known UnitedMet overlaps and 147 non-tumor rows and leaves 541 candidate development samples. CAMP donor alias coverage is incomplete and independent donor linkage must be verified before treating GBM as a confirmed independent validation. The CCLE extension reserves 168 lung donors with a donor-group split and leaves 743 candidate development rows. Neither reserved outcome set was evaluated for this PR. The extension hashes and counts are included in the run provenance.

## Reproduction

Start with the data and Phase 1 benchmark prepared according to [the v3 benchmark](metabolic_v3_benchmark.md). The evaluator checks the exact PR #17 Ridge replay and reads its archived, fully masked UnitedMet forecast as a separate reference. The run needs the local TCGA RNA and phenotype files and the audited CPGTA CPTAC archives. Keep the original inputs and local outputs in Git-ignored paths.

```bash
export PYTORCH_ENABLE_MPS_FALLBACK=0
export OMP_NUM_THREADS=3
export OPENBLAS_NUM_THREADS=2
export VECLIB_MAXIMUM_THREADS=2
PYTHON=.venv/bin/python DEVICE=mps bash scripts/run_v3_training.sh all
.venv/bin/python -m scripts/summarize_v3_training --output docs/metabolic-v3-training-results
.venv/bin/python -m pytest -q
```

The runner accepts `prepare`, `diagnose`, `pretrain`, `develop` and `evaluate` separately. Optional CUDA execution uses `DEVICE=cuda`. This PR's numerical device validation ran on CPU and Apple MPS.
