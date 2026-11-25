# MetaCOMPASS v4 metabolic representation experiments

The CCLE-supervised latent adapter reached 0.2279 on the four-study UnitedMet retrospective benchmark, compared with 0.2188 for RNA Ridge and 0.2227 for its shuffled-pair control. On 168 reserved CCLE Lung donors the v4 real graph readout scored 0.2449 compared with 0.2393 for Ridge. Paired intervals for these gains span zero. Matched random graph, generic RNA and RNA-only controls leave the incremental contribution of the true biochemical topology unresolved. The clearest positive result came from pairing RNA and measured metabolites. The CCLE direct readout fell from 0.2119 to 0.0368 when the training sample correspondence was shuffled within lineage.

## Why change v3

PR #17 at `3e11dfa` established the measured, study-separated rank benchmark and pinned the Human-GEM registry. PR #18 at `c93ecc7` tested an encoder whose graph-informed assay channels operated alongside a global RNA representation. Review of its training curves, prediction summaries, and the feature-scale and topology ablations yielded several competing explanations.

| Explanation | v3 evidence | v4 experiment |
|---|---|---|
| Global features dominate weak local signals | The real graph's local channels varied by about 0.0004-0.0007 compared with 0.10-0.59 for global channels in the documented development probe. Local normalization gave mixed transfer results. | Fit a separately normalized assay-local reaction kernel and a separate assay-local neural branch. |
| Candidate selection and covariance shift limit transfer | Direct v3 scored 0.1757, while fixed frozen residual transfer reached 0.2202 and the development-selected real graph reached 0.2111. | Test within-study training centering, equal study mass, sample-relative RNA ranks, and linear versus RBF global kernels. Retain the matched Ridge anchor in the neural trial. |
| RNA reconstruction is weakly aligned with predictive transfer | All nine topology runs selected epoch 10 and their masked RNA losses were close. | Train a compact RNA autoencoder for 24 epochs. Compare its frozen features with the same untrained encoder, and adapt using masked cohort-relative Huber with or without a correlation term. |
| The annotated reaction neighborhood carries incomplete evidence | The trainable graph used 1,194 of 12,748 reactions, and many measured assays lacked a unique chemical mapping. | Read uncapped Human-GEM neighborhoods and tabulate graph-mapped and unmapped assays separately. Compare rewired ports and GPR leaves, generic gene slots, and zero local input. |

UnitedMet supplies the within-study rank formulation and an author transductive comparator whose target RNA is available during fitting. The v4 benchmark uses inductive prediction. Human-GEM supplies curated GPR logic, compartments, and directional bounds. The reconstruction provides a prior on connectivity and allowed directions. Observed RNA supplies an imperfect enzyme proxy, and measured steady-state relative intensities cannot identify reaction fluxes. The kernel experiment uses the regularization view of additive kernels to assign a distinct shrinkage strength to local evidence. The study-separated model selection follows the principle that the observed external targets must stay out of model choice. [UnitedMet](https://doi.org/10.1038/s43018-025-00943-0) · [Human1](https://doi.org/10.1126/scisignal.aaz1482) · [Human-GEM v2.1.1](https://github.com/SysBioChalmers/Human-GEM/releases/tag/v2.1.1) · [Kernel regularization](https://www.jmlr.org/papers/v6/evgeniou05a.html) · [Domain generalization protocols](https://openreview.net/forum?id=lQdXeXDoWtI)

## Experiments and selection

1. **Assay-local kernels.** For every uniquely mapped compound, trace the uncapped compartment-specific substrate and product ports. Represent a permitted reverse reaction by switching port roles. Use normalized soft AND/OR over sample-relative ranks of unambiguously mapped GPR genes, suppressing unobserved required clauses. Standardize each usable reaction on the fitting study panel and weight ports by the square root of log-transformed stoichiometry. Combine separate role kernels with a global RNA kernel. The inner folds compare study balance, feature view, nonlinearity and Ridge strength, then select the common graph coefficient by averaging the three graph-mode scores.
2. **Frozen RNA representation and local neural readout.** Train a 48-wide denoising residual autoencoder with 552,481 parameters on the inherited 8,234 TCGA/CPTAC fitting profiles and 619 study-separated RNA validation profiles. Mask 30% of measured positions and fit observed-only Huber loss with a fixed validation mask. The frozen representation is common to the graph comparisons. A small assay head uses a global linear readout and a separate port readout over the weighted activity and magnitude for substrate and product roles. Train against study-cross-fitted Ridge residuals or against a constant 0.5 for direct predictions. For the anchored comparisons, use the same regularization, epochs, loss and residual scale across topology and initialization controls in each fold. Huber plus masked Pearson on percentile targets adds a differentiable within-study ranking surrogate.
3. **Reserved CCLE Lung.** Fit the same readout design on development lineages, select Ridge regularization and the common residual setting on Lymphoid, Esophagus/Stomach and Bowel, and refit before scoring Lung. The direct supervision control permutes entire target/missingness rows within each training lineage under the same optimization, architecture and seed. The true and shuffled runs measure the value of within-lineage pairing in the direct readout.
4. **Paired source representation.** Train a 16-wide residual adapter on the frozen 48-dimensional RNA representation using 727 non-Lung CCLE donors and 225 supported outcomes. True and shuffled pairing share the same adapter architecture and fixed 30-epoch source budget. The source head is discarded for transfer. Freeze the adapter and train UnitedMet heads using the preceding RNA-only readout settings, with all retrospective predictions locked before scoring this experiment. This test varies the representation and keeps the target adaptation fixed. CCLE Lung outcomes were unused.

The real graph and rewired controls preserve the full reaction set. Rewiring preserves substrate/product degree within compartment and direction class, preserves reaction port coefficients, and permutes GPR genes within occurrence-degree strata. The generic control uses anonymous RNA gene slots with the real port layout's dimensions and no biochemical assignment of genes to reactions. Reliability filtering changes the number of informative slots between modes, and the generic control inherits port-role layout. Real versus rewired provides the degree-matched test of connectivity plus GPR identity. The kernel's real branch is deterministic and appears at each of the three matched control seeds. The neural heads independently train at all three seeds.

The UnitedMet configuration was selected inside each historical outer fold. All four forecast files were locked before the scoring command. This controls label access within each fold. Prior exposure to the four outcomes at the project level makes the benchmark retrospective. In the first development round every fold selected the smallest nonzero local kernel coefficient (0.1) and the strongest candidate Ridge shrinkage (64). The second selected 20 epochs, Huber plus correlation, and residual weights of 0.15 or 0.35, using only inner scores. CCLE used the wider Ridge grid with 1024 selected, 40 epochs and 0.15 residual weight. CCLE used the single locked candidate set for all models, with no Lung-based selection.

## Results

Spearman is computed per measured metabolite and summarized by the median within each study. The UnitedMet macro gives the four medians equal weight. Seed ensembles average forecasts before scoring. CCLE is a held-lineage evaluation from the same cell-line assay resource as its development lineages. The two columns address different transfer problems.

| Model | UnitedMet retrospective | CCLE Lung |
|---|---:|---:|
| RNA Ridge | 0.2188 | 0.2393 |
| Study RNA kernel | 0.2217 | |
| Assay-local kernel, real | 0.2131 | |
| Assay-local kernel, rewired | 0.2248 | |
| Assay-local kernel, generic | 0.2165 | |
| v4 neural readout, real | 0.2200 | 0.2449 |
| v4 neural readout, rewired | 0.2184 | 0.2411 |
| v4 neural readout, generic | 0.2183 | 0.2378 |
| v4 neural readout, RNA-only | 0.2203 | 0.2424 |
| v4 neural readout, untrained RNA | 0.2180 | 0.2388 |
| v4 CCLE-supervised latent adapter | 0.2279 | |
| v4 shuffled-pair latent adapter | 0.2227 | |
| v4 direct real, paired | 0.2089 | 0.2119 |
| v4 direct real, shuffled | | 0.0368 |
| PR #18 selected real | 0.2111 | |
| PR #18 direct real | 0.1757 | |
| PR #17/18 pathway | 0.1845 | |
| UnitedMet, target RNA transductive | 0.1635 | |

The real kernel trailed the study RNA kernel by 0.0086 [−0.0303, +0.0039] and the rewired kernel by 0.0117 [−0.0285, +0.0065]. Increasing graph coverage and removing the global/local amplitude mismatch did not produce consistent gains. This weakens both explanations as sole causes of v3's topology result. The study RNA kernel gained 0.0029 over Ridge [−0.0223, +0.0135]. Ridge's near-boundary choices are compatible with high variance in weaker-regularized fits. The experiment cannot distinguish sample scarcity from study-specific RNA-metabolite relationships by itself.

The real neural readout gained 0.0012 over Ridge [−0.0066, +0.0211] on retrospective UnitedMet and 0.0056 [−0.0043, +0.0178] on CCLE Lung. The real versus rewired deltas were +0.0016 [−0.0070, +0.0102] and +0.0038 [−0.0049, +0.0057]. The real versus RNA-only deltas were −0.0003 [−0.0082, +0.0096] and +0.0025 [−0.0047, +0.0069]. On the exploratory mapped-only Lung panel (73 of 225 metabolites), the real, RNA-only and Ridge medians were 0.2665, 0.2642 and 0.2510. Assay mapping, coverage, and measurement quality can differ between strata. That result warrants a predefined mapped-panel comparison on a new cohort.

Paired and shuffled direct training on CCLE differed by 0.1751 [0.1273, 0.2184]. Pairing transferred measurable signal from other lineages, while the direct head still trailed the Ridge baseline. RNA-only pretraining versus matched untrained features gave +0.0023 [−0.0030, +0.0217] on UnitedMet and +0.0035 [−0.0066, +0.0165] on CCLE. All three RNA pretraining runs selected epoch 24 with validation Huber 0.14639-0.14727. Different architectures and fixed masks limit interpretation of absolute loss against the v3 curves. Whether extending the budget would improve metabolite transfer remains open.

The separate paired adapter improved retrospective Spearman by 0.0091 over Ridge [−0.0052, +0.0203], 0.0075 over RNA-only [−0.0053, +0.0087], and 0.0052 over shuffled pairing [−0.0045, +0.0083]. The shuffled adapter also improved on the original RNA-only point estimate, which makes shuffling an important control for learning an additional transformation. These are exploratory transfer scores. The adapter was introduced after the original UnitedMet and CCLE evaluations and has no independent target cohort result.

Intervals reflect 300 paired donor/patient resamples on the fixed panels. They do not quantify variation across new studies. CCLE originally had 911 paired rows. Canonicalizing one model per donor and excluding aligned RNA-profile duplicates yielded 895 rows, with 727 development and 168 Lung donors. No cross-lineage Lung donor collision remained in the observable metadata. This is evidence of donor isolation within the published DepMap identity system. Cell-line transfer uses a different distribution from tumor-tissue transfer. In CAMP, the reserved GBM cache has 80 paired rows, including 74 labeled tumor. The audit found zero exact overlaps in the available RNA, metabolite, and shared specimen namespaces checked against the other cohorts and zero exact aliases against the pretraining cohort. A cross-release donor linkage is still missing, so GBM outcomes stayed unopened. CAMP microarrays and RNA-seq TPM remain distinct, and no CAMP outcomes were pooled with CCLE or UnitedMet. [CAMP primary study](https://doi.org/10.1038/s42255-023-00817-8) · [CCLE metabolomics primary study](https://doi.org/10.1038/s41591-019-0404-8)

## Reproduction and artifacts

Prepare the v3 measured data, CCLE extension, and RNA corpus using the [v3 benchmark](metabolic_v3_benchmark.md) and [v3 training](metabolic_v3_training.md) steps. This run used PyTorch 2.10.0, Apple MPS with fallback disabled for pretraining, and CPU for the kernel and frozen head experiments. Set `--device cuda` for CUDA pretraining if available. CUDA was not run. Use empty output directories for a fresh lock.

```bash
export PYTORCH_ENABLE_MPS_FALLBACK=0
export OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 OMP_NUM_THREADS=3
python -m metacompass.v4_experiment lock --output artifacts/metabolic-v4/kernels-locked
python -m metacompass.v4_pretraining --device mps
python -m metacompass.v4_adaptation lock --device cpu
python -m metacompass.v4_ccle lock --device cpu
python -m metacompass.v4_paired_transfer lock --device cpu

python -m metacompass.v4_experiment score --output artifacts/metabolic-v4/kernels-locked
python -m metacompass.v4_adaptation score
python -m metacompass.v4_ccle score
python -m metacompass.v4_paired_transfer score
python -m scripts.summarize_v4
python -m pytest -q
```

The [result directory](metabolic-v4-results/) includes all candidate development scores, per-metabolite Spearman and percentile error, study and seed summaries, paired contrasts, and local checkpoint and forecast SHA-256 manifests. [Training and paired effects](metabolic-v4-results/training_and_transfer.png) · [RNA checkpoints](metabolic-v4-results/rna_pretraining.json) · [UnitedMet readout lock](metabolic-v4-results/readout_lock.json) · [CCLE lock](metabolic-v4-results/ccle_lock.json) · [Mapped and unmapped results](metabolic-v4-results/mapping_strata.csv)

Weights and specimen-level forecasts are under the ignored `artifacts/metabolic-v4/` tree. The published files contain aggregated scores and hashes. Seed-specific weights, graph compilation and fitted normalization are reproducible from the local source artifacts and configurations.

## Research decision

The true-pair adapter has the strongest retrospective point estimate of the approaches evaluated here. Its gain over the shuffled adapter is uncertain. The direct-label permutation result supports expanding paired supervision and the anchor results support retaining strong shrinkage. The next test would use paired non-renal, non-GBM CAMP studies and CCLE development lineages with separate domain heads and shared uniquely mapped chemical targets. Stronger evidence of biological transfer requires separate controls for port rewiring and GPR permutation, a fresh cohort with adjudicated donor identities, and validation on a second metabolic task. UnitedMet and the scored CCLE Lung panel remain retrospective for future model choices.
