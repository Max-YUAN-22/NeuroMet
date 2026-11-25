# External paper benchmark and GPR v2

2026-11-23 · PR #26, start point `7395b03897fa0ad2e33542184b484b33fba57c2f`.

GPR v2 was tested on three donor-disjoint outer folds drawn from the original v1.2 fitting partition. All three variants were close to Raw RNA Ridge on the full panel. On 13 strictly mapped SKCM endpoints, hierarchical GPR improved the point estimate by 0.01646 over Ridge. Its donor-paired interval crossed zero, and local controls reached similar or higher scores. Raw RNA Ridge remains the recommended course predictor. The GPR experiment contributes a chemistry audit and an explicit test of what the prior adds.

## Dataset exposure and feasibility

[Machine-readable feasibility matrix](feasibility.tsv) · [Metadata evidence and hashes](exposure.json) · [Earlier GAZE study and donor crosswalk](../published-benchmark/overlap.json)

| Paper target | Author query rows | Rows with resolved donor / unique donors | Shared author target headers with three references | v1.2 shared RNA genes | Candidate v1.2 chemistry by name |
|---|---:|---:|---:|---:|---:|
| UnitedMet CPTAC | 50 | 50 / 50 | 156 | 16,801 | 6 |
| UnitedMet CPTAC_val | 71 | 71 / 56 | 129 | 16,801 | 6 |
| UnitedMet RC18 | 144 | 112 / 17 | 709 | 16,624 | 10 |
| UnitedMet RC20 | 76 | 60 / 12 | 718 | 16,635 | 10 |

The four panels share 21,022 RNA header names. The released paired metabolite headers contain 182, 130, 783 and 1,012 columns respectively. The 156/129/709/718 counts agree with the paper’s reference-overlap axis. These counts do not establish chemically confirmed transfer coverage. Each of the 6/6/10/10 candidates needs linked chemistry evidence, a compatible endpoint, and a prediction from each compared model. The four-way metadata cross-check found zero shared resolved donor keys and zero exact historical fit/pretraining registry hits. There are 47 specimen-only rows and one ambiguous crosswalk row across RC18 and RC20. The paired subset has documented provenance, and full cohort disjointness remains unproven for those 48 rows. All four cohorts are in the historical protection ledger. [UnitedMet paper](https://doi.org/10.1038/s43018-025-00943-0) · [Author data archive](https://doi.org/10.5281/zenodo.11286535)

GAZE v2026.11.11 maps **144/144 RC18 and 76/76 RC20** to UnitedMet by both original RNA and metabolomics identifiers. The author phase-one checkpoint uses 413 training and 202 validation profiles. Phase two uses 615 training profiles. Both leave out RC18, RC20, and 32 additional renal profiles. Author partitions have zero intersecting donor IDs in the published manifests. The author graph RNA axis includes 2,184 genes, of which 2,021 match v1.2; the two systems share 11 KEGG identifiers across their published metadata axes. Eligible common train-seen targets still need per-checkpoint filtering. The earlier source crosswalk links the author’s 62 DLBCL training donors to v1.2, including all 38 fitting donors in this CV; published GAZE also trained on 80 GBM specimens in MetaCOMPASS’s protected study. Treat CAMP aggregate, the authors’ five-fold CV, cohort transfer, and joint cohort-and-target transfer as distinct evaluations. [GAZE author release](https://github.com/nrclaudio/gaze-reproducibility/releases/tag/v2026.11.11)

The Mathe NCI-60 metadata release contains 58 cell-line IDs and 280 metabolite annotation rows. All 58 IDs join uniquely to the project’s same-source assay aliases; RRID-backed exposure categorization finds 25 prior-fitting, 17 protected, 6 absent from the frozen RNA registry, and 10 unresolved/problematic. The corto paper reports 57 lines. Exact author analysis membership for the dropped line and reliable chemistry/feature support remain outstanding. This crosswalk cannot be transferred to Metab8D's CellMiner feature matrices as a paper-specific split proof. The NCI Metabolon export lacks an auditable measured-value mask. CCLE’s original audit recorded 189,615 measured and 19,185 missing values across 928 lines × 225 targets. The original matrix permission remains unconfirmed, the panel was excluded from v1.2 fitting, and the project retains 168 protected lung lines. CCLE cell-line RNA and auxiliary tasks had prior exposure. Neither line panel presently qualifies as a disjoint frozen transfer benchmark. [NCI Mathe source metadata](https://github.com/Mathelab/NCI60_GeneMetabolite_Data) · [CCLE metabolomics source](https://doi.org/10.1038/s41591-019-0404-8)

## Author replay

| Method | Author result and task | Actual work this round | Status |
|---|---|---|---|
| UnitedMet Fig. 2 | 48–67% of reference-covered targets had positive Spearman and FDR-adjusted P < 0.1 across the four RNA-visible query cohorts | Ran original TIC, unweighted Plackett–Luce likelihood, Pyro SVI and posterior in four rotations over nonprotected SKCM fit partitions. Each used 48 reference and 16 query profiles, and generated 16 targets with a zero query-metabolite likelihood. | Official code ran. Renal scoring remains gated. The author selected a separate latent dimension per rotation by a 10-fold elbow curve. The 30-dimensional, 2,000-step CLI defaults require confirmation against the published run settings. |
| GAZE v2026.11.11 | Authors report RC18 and RC20 median Spearman −0.0004 and 0.033 for the released main model. LOMO median Spearman 0.571 and median R² 0.491 are a different task. | Verified two phase-two checkpoint/config hashes, strictly loaded the `cohort` and `cohort_plus_targets` checkpoints, then ran official inference on three author training RNA profiles per checkpoint with every outcome masked. Each run emitted 1,438 finite graph-node values. | Official checkpoint inference ran. External scoring and checkpoint retraining remain gated. |
| Metab8D | CCLE multimodal Random Forest. NCI-60 uses refitted RF feature importance to test associations for features selected on CCLE. | Checked official source and regression task. Located the public author CCLE omics archive and trained RF models. Identified separate NCI CellMiner modalities and the unresolved paper-specific line join. | Association reproduction is separate from abundance prediction. An RNA-only abundance model is an adaptation. |
| 2022 corto | CCLE → NCI-60, 11/21 positive P < 0.05. NCI-60 → CCLE, 22/34. Pearson on RNA-derived normalized enrichment score, at least 10 shared neighbors. | Checked original directions, source metadata and publisher-supplied network references. Ran official R network building and enrichment on a synthetic compatibility fixture. | Outcome replay remains gated on cell-line exposure, original analysis rows and valid source measurements. |

Author results are from the papers or release notes. No new renal or cell-line outcome score was produced. [UnitedMet paper](https://doi.org/10.1038/s43018-025-00943-0) · [GAZE release](https://github.com/nrclaudio/gaze-reproducibility/releases/tag/v2026.11.11) · [Metab8D paper](https://doi.org/10.1038/s42003-026-10409-3) · [Metab8D author models and data](https://zenodo.org/records/20100481) · [Corto paper and supplementary networks](https://doi.org/10.3390/ijms23073867)

[UnitedMet execution receipt](unitedmet-rehearsal.json) · [GAZE execution receipt](gaze-rehearsal.json) · [Corto R execution receipt](corto-rehearsal.json)

## GPR v2 fitting-only results

The chemistry axis was inherited from the frozen prior mapping and the matching Human-GEM reaction registry. All controls shared the full RNA Ridge anchor. A uses a shared shrinkage grid over direct enzymes, reaction neighbors and pathway genes. B uses the GPR syntax tree to form reaction expression proxies with minimum for AND and maximum for OR. C learns restricted target-level weights with partial pooling toward a shared choice. Its degree-matched graph and same-size other-gene controls receive the same candidate mixture grid. The B controls preserve GPR trees under degree-matched reassignments or use fold-fit RNA screening with the same proxy feature count. Per-target weight selection and RNA screening were performed inside each outer training set.

Three predefined inner seeds (3019, 3027, 3041) share the same outer donor folds. They vary inner partition and shuffled-prior selection. Reported point forecasts ensemble the seeds; 2,000 paired bootstrap draws resample donors within each study and share the sample draws across its assay panels. This interval captures uncertainty over donors in these studies. All targets comprise 1,124 assay coordinates and 76,783 donor-level finite observations across four study strata; 75 strict known targets have 4,800 observations and 13 strict mapped targets have 832. The strict targets are SKCM assay coordinates, with 12 distinct Human-GEM parents for the mapped subset. There is no mapped endpoint in the current lipid selection. M applies 70% metabolite and 30% lipid weighting.

| Method | Full M | Strict known mean Spearman | Strict mapped mean Spearman | Mapped Δ vs Ridge (paired 95% CI) |
|---|---:|---:|---:|---:|
| Raw RNA Ridge | 0.13361 | 0.14574 | 0.25159 | reference |
| Frozen GPR v1 pathway | 0.13378 | 0.14848 | 0.26620 | +0.01461 [−0.00383, +0.03411] |
| MetaRidge | 0.13466 | 0.15247 | 0.25889 | +0.00730 [−0.01988, +0.03300] |
| A Hierarchical GPR | 0.13359 | 0.14768 | 0.26805 | +0.01646 [−0.01826, +0.05163] |
| B GPR reaction proxies | 0.13363 | 0.14705 | 0.25394 | +0.00234 [−0.02616, +0.02935] |
| C Adaptive GPR | 0.13364 | 0.14740 | 0.26507 | +0.01348 [−0.01719, +0.04625] |
| Degree-matched adaptive control | 0.13367 | 0.14740 | 0.27077 | +0.01918 [−0.00984, +0.05306] |
| Same-size generic gene-set control | 0.13353 | 0.14524 | 0.24973 | −0.00187 [−0.02370, +0.02402] |
| Degree-matched reaction-tree control | 0.13368 | 0.14662 | 0.26579 | +0.01420 [−0.02087, +0.05112] |
| Ordinary local RNA, adaptive feature budget | 0.13403 | 0.15057 | 0.28117 | +0.02958 [−0.01071, +0.06698] |
| Ordinary local RNA, reaction-proxy feature budget | 0.13392 | 0.15165 | 0.29244 | +0.04085 [−0.00819, +0.08945] |

C vs degree-matched graph on the 13 mapped coordinates was −0.00570 [−0.04979, +0.03721]. B vs the RNA-only control at its proxy feature count was −0.03850 [−0.09418, +0.01445]. All three v2 variants reverted to the anchor for the non-SKCM panels under the given annotation treatment. Metabolite Spearman outside SKCM was −0.01981 for all three and Ridge. The full-panel lipid score was 0.25341 for Ridge and the three v2 variants. The results support measuring more independent, reliably mapped metabolites before attributing gains to the graph.

[Full aggregate results, fold decisions and prediction hashes](internal-gpr-v2.json) · [Per-target scores](targets.tsv.gz) · [Direct paired controls](mapped-contrasts.json)

## Execution and final evaluation gate

`configs/metabolic-paper-external-v2.json` names both lanes and starts in locked preflight. The `metabolic_paper_evaluate` entry point accepts separate RNA-only prediction and outcome scoring steps. The final approved plan and an authorization receipt must bind the lane, study, and each exact input hash. Predict writes a sealed forecast. Score checks the seal, exact sample/donor/target axes, and shared finite support before computing per-target Spearman, mean/median Spearman, paired donor intervals and compatible-unit R². Donor duplicates are collapsed by target using the same observed specimen rows. Authors’ exact specimen-level output and significance tests remain a separate paper-native scoring step.

- **D1 True External Transfer.** Freeze RNA preprocessing, common chemistry, target eligibility and model coefficients from the training scope. D1 inference implements Ridge, v1 pathway, v2 hierarchical and v2 adaptive. The frozen checkpoint path ran internally on 41 fitting donors and 23 disjoint query donors over 128 endpoints. Direct and frozen Ridge differed by at most 0.000023 in assay units. Strict transfer also requires completed RNA and chemistry harmonization and paper-specific exposure clearance. The internal test checkpoint contains assay-coordinate names and is ineligible for external use. The reaction-proxy variant currently has a D2 fitting path.
- **D2 Paper-native Retraining.** The comparison adapter supports the UnitedMet four reference rotations and fold-fit Raw RNA Ridge and GPR variants. It treats query RNA-visible UnitedMet as transductive, while Ridge and GPR are inductive. Exact author ranks, censoring, study-specific settings and positive FDR results must be recorded through the pinned official benchmark scripts. MetaRidge requires an author-train-only compatible view bank and can be added as a sealed forecast. For GAZE, the pinned official `reproducibility/new_run.py --experiment multihop_main --output RUN` prepares the run and `RUN/worker.py --task 5` is the author's external job. The cohort-only and leave-target-out evaluations stay separate. Author-case output can be sealed independently and joined by the comparison runner. Leave-target-out scores will remain separate from shared seen-target coverage.

[Internal frozen serializer receipt](frozen-witness.json) · [Reproduction entry points](reproduce.md)

Zero protected assay values were opened. The external results batch requires explicit authorization for the protected query labels and, for UnitedMet, the three protected reference label blocks in each published rotation. The remaining eligibility gates are the unresolved donor/specimen aliases, the exact chemistry and comparable assay units, and a verified CCLE/NCI authorization and observation mask for any new line-panel comparison.
