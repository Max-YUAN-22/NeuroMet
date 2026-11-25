# MetaCOMPASS cross-cancer and cross-cohort validation

This follow-up starts from PR #8 at `69209eb`. The four stages retain their existing architecture and version. The experiments below use new output paths. The previously observed PDC000439 UCEC transfer remains a historical reference.

## Protein generalization protocol

Two outer cancers were selected before evaluating held-out protein outcomes. The choice considered the audited RNA–protein case join, sample size, assay coverage, and availability of two separate studies per cancer. PDAC holds out PDC000248 and PDC000270. GBM holds out PDC000204 and PDC000446. PDC000125 and PDC000439 are reserved from both new experiments. The RNA and protein source digests for every included study are recorded in each run manifest. PDC000514 had no qualified RNA pairing in the candidate audit.

- Each outer fold independently trains the same 6-layer, 10,778,569-parameter Stage A tower from scratch on eligible CPTAC RNA. The fold excludes the entire held-out cancer, both reserved UCEC studies, and all TCGA RNA. This intentionally trades the size of the historical pretraining pool for an unambiguous disease-level exposure gate. Stage B checks the Stage A source manifest, exposed case IDs, and exact RNA duplicates. Stage B claims patients once across studies by case identifier, PDC case UUID, and exact registry RNA fingerprint, assigning outer studies priority. Transitive aliases can be conservatively removed. These checks cannot discover every undisclosed alias.
- Both methods and seeds within an outer fold use the same 80%/20% development patient split within each eligible study. Stage B fits study-specific RNA scale, protein scale, cis predictor and eligible protein masks on fit patients of that study. Its Student checkpoints are selected by equal-study development abundance loss. A fold has 14 development studies. Seeds 3019 and 7133 repeat Stage B from the same fold-specific Stage A checkpoint.
- The zero-shot cis prediction independently averages eligible development-study cis outputs in standardized protein units. Held-out Student inference averages the learned development study codes. We compare cis-Ridge with that same cis prediction plus the residual from each paired variant. The negative control deranges RNA–protein pairing within a training study and keeps the same adapter capacity.
- CDAP protein reference pools and study platforms differ. The external outcomes are scored independently within each study. Gene-level Spearman is the mean over shared scoreable endpoints with at least 10 measured patients, using eligibility supported by at least four development fit studies. Constant predictions receive zero rank skill where the outcome varies. Pathway-level Spearman scores a mean of the within-study empirical gene percentiles on the same measured support for observations and predictions. Each specimen needs at least half of the training-eligible pathway panel and three measured proteins. External percentiles and missing protein masks enter endpoint scoring only. This measures relative measured protein abundance. Absolute-scale RMSE and metabolic flux are outside this comparison.
- The cancer estimate is the equal-weight mean of its two study estimates. Each of 500 replicates samples patients with replacement independently within each outer study while keeping the method and seed predictions paired. Pathway bootstrap conditions on the study-specific empirical gene percentile endpoint. Seed means are taken within replicate. The intervals describe patient sampling in these measured studies and condition on the selected training runs. There is no estimate of between-study or between-cancer sampling variability.

## Protein transfer results

Each cell contains mean gene Spearman followed by mean pathway Spearman. Study and seed summaries include patient bootstrap intervals.

| Model | PDAC, 287 patients | GBM, 194 patients |
| --- | ---: | ---: |
| cis-Ridge | 0.296 / 0.086 | 0.394 / 0.202 |
| cis-Ridge plus paired Head-only residual | 0.368 / 0.258 | 0.425 / 0.318 |
| cis-Ridge plus paired Adapter residual | 0.365 / 0.266 | 0.423 / 0.314 |
| cis-Ridge plus paired Partial Unfreeze residual | 0.364 / 0.256 | 0.423 / 0.321 |
| cis-Ridge plus Shuffled Pairs residual | 0.293 / 0.088 | 0.390 / 0.192 |

| Cancer | Adapter minus Ridge, gene ρ (95% CI) | Adapter minus Ridge, pathway ρ (95% CI) | Adapter minus shuffled, gene ρ (95% CI) |
| --- | ---: | ---: | ---: |
| PDAC | +0.069 [0.052, 0.086] | +0.180 [0.136, 0.225] | +0.072 [0.055, 0.088] |
| GBM | +0.029 [0.016, 0.045] | +0.112 [0.048, 0.175] | +0.033 [0.020, 0.047] |

The paired Adapter gained +0.082 and +0.056 in the two PDAC studies, and +0.014 and +0.044 in the two GBM studies. All 44 pathways and 1,770–1,848 genes per study were scoreable. The +0.042 UCEC reference therefore generalizes in direction in these two cancers, with heterogeneous magnitudes. UCEC used a shared-reference assay protocol and a different pretraining pool, so the historical +0.042 is not an exact numerical replication target here. Head-only has the highest descriptive average gene rank in both new folds, while the strongest pathway setting differs by cancer. Two cancers and two repeated Stage B seeds leave architecture ranking uncertain.

Stage A completed 25 epochs in each fold. PDAC used 1,279 fit and 143 validation RNA profiles, selected epoch 23, and recorded a median 3.00 seconds per epoch. GBM used 1,363 fit and 152 validation profiles, selected epoch 22, and recorded 3.29 seconds per epoch. Peak process RSS was 1.00–1.01 GiB, and the maximum sampled Metal driver allocation was 1.15 GiB. Stage B kept 1,132 fit and 290 validation pairs in PDAC and 1,206 fit and 309 validation pairs in GBM. The duplicate gates excluded zero cases in each fold. Across 16 fitted Stage B variants, Student epochs took a median 1.37–1.45 seconds per cancer. Peak process RSS was 1.51 GiB, and the highest Metal driver allocation sampled at checkpoint export was 1.26 GiB. This includes allocations shared with other Metal work and is not a peak training-memory estimate.

See [protein metrics](generalization-results/protein_summary.csv), [paired bootstrap differences](generalization-results/protein_paired_deltas.csv), [pathway metrics](generalization-results/protein_pathways.csv), and [optimization traces at selection](generalization-results/protein_optimization.csv). Per-gene results and coverage remain in each local `protein/gene_metrics.csv`.

## Clinical cohort eligibility

| Source | Verified release and decision |
| --- | --- |
| Gide, Rose, Hugo, Riaz | Reused the four audited pretreatment cohorts and historical response definitions. Some inputs use whole-table FPKM-to-TPM conversion, and earlier clinical benefit labels differ from the objective response endpoint in the added studies. |
| IMvigor210 | The original author R release has 348 measured baseline specimens. Excluded 50 with a non-evaluable best confirmed response, including both samples from the only duplicate `ANONPT_ID`. All 298 selected cases are unique. There are 68 CR/PR and 230 SD/PD. TPM uses the released gene lengths and a per-specimen whole-table denominator. The 202 ambiguous or missing source symbols are discarded after computing that denominator. |
| Braun broad workbook | The 311 exact matches in the public normalized RNA sheet include 181 nivolumab cases and 130 everolimus cases. The authors' upper-quartile, log and cross-batch ComBat normalization cannot be recovered as comparable per-patient TPM from this sheet. |
| CheckMate 009 | A separate author supplement makes a Braun trial-family subset eligible. Joined expression, patient outcome and explicit sampling context via Bi et al. Table S2E–G. Excluded 19 on-treatment specimens and six RNA columns without reviewed metadata. The 19 selected baseline nivolumab cases have two PR, seven SD and ten PD. Reported through a separate six-cohort sensitivity protocol, with no CheckMate 010 or 025 samples. |
| Kim | The IRnet release supplies 45 RNA count columns and 45 binary outcomes. Removing the explicit `_RNA` suffix yields 45 exact matches to ENA RNA patient titles and to the IRnet binary table. The COMPASS clinical table uses a different namespace, with zero exact matches to those ID fields. A verified effective-length or matched TPM release was absent. Kim remains outside the compatible expression benchmark. |
| Snyder and other candidates | Snyder samples were not added to the primary protocol because an auditable independence crosswalk against IMvigor210 was unavailable. |

The combined loader requires unique cohort-qualified patient IDs and rejects identical registry RNA profiles across studies. The treatments and the original trials are established in the sources. Anonymized IDs cannot independently establish that no patient ever contributed to a CPTAC/TCGA cohort. The official COMPASS-PT checkpoint is TCGA-pretrained, and the historical metabolic foundation and the paired/RNA-only/shuffled adapters reuse the same verified foundation and training-study inputs. The two new clinical cohorts may have cancer types seen in foundation pretraining. Clinical LOCO concerns absence of the held-out trial's supervised outcomes.

## Clinical comparison protocol

The primary LOCO includes Gide, Rose, Hugo, Riaz and IMvigor210. The six-cohort sensitivity adds the CheckMate 009 subset in a separate run. Each fold uses whole-cohort test holdout and identical stratified patient partitions inside each remaining development cohort. Fit-only statistics are used for transform, token scaling and fixed references. Linear model C is selected by macro development BCE over 0.03, 0.1 and 0.3, with Elastic Net mixing fixed at 0.5. The residual heads also select via macro development BCE. No model is refit after selection. The historical official COMPASS LOCO weights are scored on the same audit inputs where available and shown separately because their supervised training and normalization provenance differ.

The immune-only model is a matched logistic head on frozen COMPASS-PT scores. Conditional cross-attention is an opt-in patient gate on the existing prior-guided bidirectional interaction. It preserves the exact zero initialization of the final residual. The paired Student, RNA-reconstruction-only Student, and shuffled-pair Student have matched adapter capacity and Stage A initialization. Separately tested ablations include raw RNA-only metabolic tokens, paired protein-informed tokens, no interaction, no prior, constant/shuffled clinical tokens and protein residual fusion. Residual fusion adds a standardized pathway channel. This adds parameters. The same-capacity paired-versus-RNA Student contrast isolates the value of the supervision protocol more directly.

TIDE uses the authors' published signature scoring code with a fit-only mean of log2(TPM + 1), balanced across development cohorts, as the centering reference. Its stock signatures are frozen, `Other` for bladder/renal and `Melanoma` for melanoma. The `pretreat` argument stayed at its published default of false, including for Riaz with mixed prior ICI history. This is a fixed reference under an explicit normalization and flag choice, rather than a fold-retrained TIDE. The official IRnet release requires gene counts with exact model inputs. Compatible counts covering these same patients and development folds were unavailable, and its stock anti-PD-L1 weights were trained on IMvigor210. IRnet is therefore missing from the like-for-like benchmark. Cohort overlap, older endpoint definitions, original signature exposure and inference for non-melanoma cases limit comparisons among fixed published systems.

## Primary ICI findings

The primary five-cohort analysis has 536 pretreatment patients. Cohort-macro scores weight each study equally.

| Model | AUROC | AUPRC |
| --- | ---: | ---: |
| Matched COMPASS-PT, immune only | 0.637 | 0.499 |
| Elastic Net | 0.532 | 0.389 |
| RNA-only metabolic tokens | 0.634 | 0.509 |
| Stage B RNA reconstruction adapter | 0.628 | 0.504 |
| Stage B shuffled RNA–protein pairs | 0.623 | 0.491 |
| Paired protein-informed tokens | 0.633 | 0.504 |
| Paired tokens with protein residual fusion | 0.622 | 0.494 |
| Conditional cross-attention | 0.624 | 0.486 |
| Shuffled clinical tokens | 0.647 | 0.504 |
| Constant clinical tokens | 0.633 | 0.498 |

On IMvigor210, the paired model scored AUROC 0.668 and AUPRC 0.425, versus 0.668 and 0.420 for matched COMPASS-PT. The AUROC difference had a 95% paired interval of −0.0016 to +0.0019. The paired-Adapter vs capacity-matched RNA-reconstruction Adapter AUROC intervals contained zero in every fold. Conditional attention, residual fusion and the paired tokens did not provide a consistent rank or discrimination advantage over the chosen controls. The fixed TIDE signature reference scored macro AUROC 0.547 and AUPRC 0.373 over all five cohorts. The published COMPASS LOCO checkpoints cover the four earlier cohorts only and appear in a separate table.

The paired model selected 9–60 updates. Across outer folds, selected held-out metabolic input gradients were nonzero and median absolute metabolic and interaction logit contributions were 0.019–0.286 and 0.022–0.339 respectively. Patient ranking remained close to immune-only, with Spearman 0.981–1.000 and a median absolute shift of at most two ranks per fold. The evidence establishes that the head uses the features, while the capacity controls and outcome metrics leave the clinical value of protein supervision unresolved. Stage D therefore remains a hypothesis-generating model exercise.

See [five-cohort benchmark](generalization-results/clinical_benchmark.csv), [published reference systems](generalization-results/clinical_published_references.csv), [rank and paired supervision checks](generalization-results/clinical_feature_utilization.csv), and [selected updates and gradients](generalization-results/clinical_selected_updates.csv).

### Six-cohort sensitivity

Including CheckMate 009 adds 19 cases for 555 total. Macro AUROC/AUPRC is 0.614/0.464 with paired tokens and 0.604/0.464 with matched COMPASS-PT. Most of the macro AUROC difference comes from the 19-case CheckMate 009 fold. On that fold, paired tokens score 0.324/0.112 and matched COMPASS-PT scores 0.265/0.104. Elastic Net scores 0.794/0.310 and the published TIDE reference under this protocol scores 0.735/0.350. With two responders, these estimates are highly sensitive to the ranks of individual cases. The paired versus matched RNA-reconstruction adapter interval includes zero for all six folds. This supports the same clinical interpretation as the primary analysis. See the [six-cohort benchmark](generalization-results/clinical_six_benchmark.csv), [published references](generalization-results/clinical_six_published_references.csv) and [clinical supervision comparison](generalization-results/clinical_six_feature_utilization.csv).

The native test suite passed 50 tests, including prespecified outer-exposure gates, patient grouping, shared protein scoring support, CPU/MPS comparisons, exact zero initialization and clinical selection invariance to outer labels. The first clinical attempts stopped during optional TIDE initialization due to a missing `pkg_resources` interface and then a path type error. The completed comparisons use the separate pinned dependency and the corrected path check. The [provenance manifest](generalization-results/provenance.json) records exact local input, config and checkpoint hashes.

## Reproduction

Use the pinned Python environment documented in [Mac training](mac_training_report.md). Native Mac experiments used an M5 MacBook Air with 24 GiB unified memory, Python 3.12.14, PyTorch 2.10.0, and MPS with CPU fallback disabled. Frozen COMPASS features are extracted through the pinned official CPU API.

```bash
# Prepare the IMvigor210 release and the independent CheckMate 009 source.
git clone https://github.com/SiYangming/IMvigor210CoreBiologies.git /tmp/mc-imvigor-release
git -C /tmp/mc-imvigor-release checkout 26b8d2b9e6e91f7412646db111c9e567172ed87f
cp /tmp/mc-imvigor-release/data/cds.RData data/raw/imvigor210_cds.RData
Rscript scripts/export_imvigor210.R data/raw/imvigor210_cds.RData data/raw
curl -fL https://ars.els-cdn.com/content/image/1-s2.0-S1535610821001173-mmc3.xlsx \
  -o data/raw/checkmate009_bi_tpm.xlsx

# Install optional published TIDE code outside the project environment.
git clone https://github.com/liulab-dfci/TIDEpy.git /tmp/mc-tide-src
git -C /tmp/mc-tide-src checkout 898f609af1f5130e8491173bce3a21cfbdd882d1
python -m pip install --no-deps --target /tmp/mc-tide-deps setuptools==80.9.0
export PYTHONPATH=/tmp/mc-tide-src:/tmp/mc-tide-deps
export MPLCONFIGDIR=/tmp/mc-mpl-cache

# Run from the repository with a fresh output root.
export DEVICE=mps
export GENERALIZATION_OUTPUT=artifacts/generalization-replay
bash scripts/run_generalization.sh protein
bash scripts/run_generalization.sh clinical
bash scripts/run_generalization.sh clinical_six
python scripts/collect_generalization.py --runs "$GENERALIZATION_OUTPUT" --output /tmp/mc-report
python -m pytest -q
```

For Linux use a fresh output root with `DEVICE=cuda CUBLAS_WORKSPACE_CONFIG=:4096:8` and the compatible pinned CUDA wheels. No Linux run was performed. The reproduction script expects the historical wide Stage A and three Stage B checkpoints locally under `artifacts/mac-training`, or in `MAC_TRAINING_ARTIFACTS`. See the historical report for building them. Raw matrices, patient lists, cached frozen features, individual scores, and weights remain ignored. MPS native and CUDA can be reproduced under the same protocol, with device-dependent floating-point differences.

## Sources

- The [Stage 1 pairing audit](phase1/candidate_qc.csv) and local manifest record the source and measured coverage for every PDC study.
- Mariathasan et al., [Nature 2018](https://doi.org/10.1038/nature25501), [author release archive](https://github.com/SiYangming/IMvigor210CoreBiologies/tree/26b8d2b9e6e91f7412646db111c9e567172ed87f). The independent `easierData` package describes its [count-to-TPM calculation](https://rdrr.io/github/olapuentesantana/easierData/src/inst/scripts/make-data-Mariathasan2018_PDL1_treatment.R).
- Braun et al., [Nature Medicine 2020](https://doi.org/10.1038/s41591-020-0839-y), and Bi et al., [Cancer Cell 2021](https://doi.org/10.1016/j.ccell.2021.02.015), for the CheckMate trials and TPM supplement.
- Kim et al., [Nature Medicine 2018](https://pubmed.ncbi.nlm.nih.gov/30013197/) and [ENA PRJEB25780](https://www.ebi.ac.uk/ena/browser/view/PRJEB25780).
- [Official COMPASS paper](https://doi.org/10.1038/s41591-026-04502-7), [TIDEpy pinned code](https://github.com/liulab-dfci/TIDEpy/tree/898f609af1f5130e8491173bce3a21cfbdd882d1), and [IRnet paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC12147637/) and [pinned release](https://github.com/yuexujiang/IRnet/tree/02c28ee5951b96a4a40265261483dff0e94bef10).
- Experimental blocking, the analysis unit and the reporting structure follow the [Scientific Agent Skills](https://arxiv.org/abs/2609.00065) experimental-design workflow.
