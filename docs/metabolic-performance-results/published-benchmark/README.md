# Published baselines and GPR-guided abundance prediction

This benchmark uses the frozen v1.2 fitting partition and the same three donor-disjoint outer folds as Round 2. The main endpoint pools out-of-fold predictions on the same target and observation axes. Each assay keeps its source units and observed label mask. The reported M weights abundance at 70% and lipids at 30%. Bootstrap intervals draw donors within studies, with the same draw shared across their panels. Protected test datasets were not used for selection or scoring.

**Course model.** Use Raw RNA Ridge for primary prediction. Include the pathway prior as the biological comparison with size- and degree-matched random controls. It improves rank prediction slightly on the strict SKCM endpoint; the effect is small at full-panel scale and has no independently held study confirmation.

## Official sources and use in this benchmark

| Source | Author implementation and original task | Reproduction on v1.2 |
|---|---|---|
| [UnitedMet](https://doi.org/10.1038/s43018-025-00943-0) | MIT code at [a9a5a5c](https://github.com/reznik-lab/UnitedMet/tree/a9a5a5c3d8980eab90843d47d3e7d32948e319fc), Bayesian rank likelihood. Reference RNA and metabolite pairs, with query RNA visible during inference. Original cohorts retain their original data terms. | Official likelihood and posterior, adapted panel ingestion and fit-variance RNA budget of 256 genes. All query metabolite labels masked. Separate transductive within-fold table. |
| [GAZE preprint](https://doi.org/10.64898/2026.06.29.735073) | MIT at [f8e6ecf](https://github.com/nrclaudio/gaze-reproducibility/tree/f8e6ecfd2f220a22890ed2a7769e6f50db12a905). Multi-hop graph, molecular descriptors and RNA. CAMP input derivatives from [a CC BY 4.0 deposit](https://doi.org/10.5281/zenodo.7874228). Supports training-seen and separately assayed leave-metabolite-out tasks. | Frozen author checkpoint and graph, adapting log2(TPM+1) back to TPM on CPTAC-SKCM. External training, no project label adaptation. Only unambiguous train-seen metabolite nodes. |
| [Metab8D](https://doi.org/10.1038/s42003-026-10409-3) | [Author notebook at 5cf3ebe](https://github.com/sriram-lab/Metab8D/tree/5cf3ebe19cd6f1f640da6e29ec66b3a55aba1a0a). One RF per CCLE target with published 100-tree, depth-10 settings; the multiomics workflow evaluates each feature class separately. [Author data archive](https://doi.org/10.5281/zenodo.20100480). | Independently adapted RNA-only RF, donor-grouped folds and measured-label masks. Uses no CCLE model weights or original feature-importance network. A separate generic RF tunes depth with 64 trees. |
| [MetaSage preprint](https://doi.org/10.1101/2025.07.09.663994) | [Author scripts at d547a43](https://github.com/bzhanglab/metasage/tree/d547a43950b561839624c8d3d57794640199838b), XGBoost on target-specific human metabolic graph neighborhoods in 15 cohorts, including related metabolite features where available. | Independently adapted 100-tree RNA-only XGBoost on mapped direct enzyme genes. It uses no query metabolite features, and appears on the chemical support table. |
| Traditional models | [scikit-learn](https://scikit-learn.org/stable/) and [XGBoost](https://xgboost.readthedocs.io/) estimators. | Lasso, Elastic Net, RF and XGBoost, nested hyperparameter selection and a fixed 96-gene fit-variance screen. Lasso and Elastic Net include separate 768-gene sensitivity runs. |

Metab8D and MetaSage repositories showed no top-level code license at the inspected commits. Implementations here use their disclosed estimator settings in independent code and the v1.2 data only. External papers’ outcome numbers are kept out of the v1.2 score table.

### GAZE exposure and observed score

The downloaded release matches SHA256 `740d425a4dabb1792d3e1515259d275719fda6570543b7fdbb487624056b6632`. The phase-two manifest has 615 training profiles, including 62 CAMP DLBCL and 80 GBM. Phase-one validation comprised 202 profiles. The raw alias join missed the pseudonymized CAMP profiles. Joining through the frozen same-study source crosswalk then identified **all 62 DLBCL donors** as exposed, including all **38** v1.2 fitting donors used in our outer CV. The evaluation uses only SKCM, which has no author training cohort and no exact alias matches. The author breast inputs are GSE37751 and PMC4187326, distinct published sources from FUSCC TNBC. No FUSCC aliases matched and the frozen mapping had no eligible FUSCC targets. CPTAC GBM appears in the author training manifest and stays protected in MetaCOMPASS. No published renal test outcomes were scored. [Exposure and source audit](overlap.json)

With 2,021 of 2,184 author genes present and 11 exact chemical target coordinates across 64 SKCM profiles, the frozen author GAZE checkpoint obtained metabolite Spearman **−0.10250** against **0.24874** for Ridge on the same measured targets. Paired Δ 95% interval **[−0.52106, −0.16889]**. This estimates transfer with the released non-SKCM weights and an input-scale adapter. It gives no estimate for retraining GAZE on v1.2 or for label-held-out metabolite prediction. [Checkpoint and target-level evidence](gaze-frozen-skcm.json)

## Frozen chemical mapping

Each of the 1,152 coordinates was audited before model scoring. The previous loader relied on a stored gene-anchor array. The newly added SKCM assay files supplied assay-specific feature IDs and metadata with sentinel-only gene-anchor arrays. No chemical-name or formula crosswalk was applied by the previous loader. Reliable identities may enter through a unique exact source cross-reference or an exact stereochemistry-preserving name plus formula in pinned Human-GEM. Resolved xrefs include HMDB, KEGG, ChEBI, BiGG, MetaNetX and InChI where supplied by the registry. Formula-only and ambiguous-name matches remain unmapped. Compartment is unresolved in the assay, so copies are kept only for the resolved parent compound. Gene and reaction associations do not quantify flux. The prior table records raw assay identifier, evidence, eligible compartment copies, reactions, fold RNA axis and failure reason.

Cutoffs were frozen before scoring. An intervention requires at least two direct enzyme genes. Reaction expansion traverses one metabolite–reaction step, skipping bridging parents of degree over 32. Pathway expansion uses pinned Human-GEM subsystems. Both expansions cap at 128 genes using graph incidence. The historical mapping supplies 79 DLBCL/FUSCC coordinates in its separate replay. The new stricter source evidence recovered 13 SKCM coordinates from the 75 known and un-imputed endpoint. [Full target audit](mapping.tsv) · [Frozen mapping and version fingerprints](mapping.json)

## Reproduction

1. Generate the previous audit and private reference predictions with `python -m metacompass.metabolic_target_audit`.
2. Freeze new chemistry with `python -m metacompass.metabolic_gpr_mapping --help`.
3. Fit GPR variants and controls using `python -m metacompass.metabolic_gpr_benchmark --help`. The `--legacy-control-gem` flag reproduces the matched random test of the historical map.
4. Fit classical models with `python -m metacompass.metabolic_classic_benchmark --help`. The default runs both statistical and adapted benchmark models. Verified estimators used XGBoost 3.1.3.
5. Run official UnitedMet with `python -m metacompass.metabolic_published_unitedmet --help` and the pinned upstream repo on Python's import path. It uses latent dimension 30, 4,000 updates maximum and 1,000 posterior draws. Logs record actual convergence, elapsed time and source file SHA.
6. The GAZE adapter uses the checksum-verified, extracted release and `python -m metacompass.metabolic_published_gaze --help`. Use the author's Python 3.12 pins for AnnData, pandas, PyG and MuData.
7. Merge validated private predictions with `python -m metacompass.metabolic_published_compare --help`. This keeps the transductive lane separate and recalculates Ridge on each model coverage.

The repository contains aggregate results, code and chemistry metadata. Donor-wise predictions, H5MU query inputs and model weights stay in private storage.

## Biological prior versus matched random prior

| Method | All-panel M | 13 mapped SKCM coordinates, Spearman | All 75 strict known SKCM coordinates, Spearman |
|---|---:|---:|---:|
| Raw RNA Ridge | 0.13361 | 0.25159 | 0.14573 |
| Historical GPR local kernel | 0.13452 | 0.25159 | 0.14573 |
| Direct enzymes | 0.13363 | 0.25600 | 0.14801 |
| Target-conditioned direct shrinkage | 0.13367 | 0.25763 | 0.14840 |
| One reaction neighborhood expansion | 0.13354 | 0.24852 | 0.14522 |
| Pathway neighborhood | 0.13378 | 0.26620 | 0.14848 |
| Matched random pathway neighborhood, average of three predictions | 0.13354 | 0.24738 | 0.14467 |

The pathway kernel yielded a nominal paired all-panel ΔM of +0.00017 versus Ridge, interval [+0.00005, +0.00030]. On the 13 eligible known coordinates its ΔSpearman was +0.01461, interval [−0.00383, +0.03411]. On the full strict endpoint it gave +0.00275, interval [+0.00033, +0.00532]. The pathway contrast versus matched random on the full strict endpoint was +0.00381, interval [+0.00100, +0.00698]. This interval concerns SKCM donors and the predefined endpoint, with no multiplicity adjustment across candidate neighborhoods. Outside SKCM all new mapped variants reduce to the same Ridge. The prior historical gain on 79 targets, including FUSCC with unresolved original observation masks, remains separate.

Each of the three variance controls draws other RNA-visible GEM genes, with the same local cardinality and nearest reaction degree within each fold. Control kernel nonnegative weights and true kernel weights are selected inside the training fold. The 13 recovered coordinates represent 12 distinct Human-GEM parents. The mapped pathway ΔSpearman remained positive in leave-one-parent-out sensitivity at +0.00285 to +0.02637. Three of four mapped SKCM panels had a positive point change. Direct enzyme and one-hop reaction variants were less consistent. [All modes, identities and study scores](gpr-benchmark.json) · [Biological vs random paired intervals](matched_random_contrasts.json) · [Compound influence](compound_influence.json)

## Previously submitted ProgramHub work

SICC jobs 29424 and 29426 completed. The 18.78M full comparison used all three outer folds. It peaked at 5.02 GiB and ended at 1,500–2,100 updates across arms. Its Pairwise fold-selected M was 0.13404 against same-support Ridge 0.13361, with paired interval [−0.00278,+0.00379]. Removing private target embeddings gave 0.13211, paired interval [−0.00358,+0.00041]. The no-descriptors first-fold run gave 0.19553 and the parameter-matched Raw RNA predictor gave 0.19362 with fold selection, against Ridge 0.19397. Both intervals cross zero. Stage fits/endpoints, validation curves and target exposures are in the receipts. [Large capacity](metabolic-program-round2-large.json) · [No private embeddings](metabolic-program-round2-no-identity.json) · [No descriptors](metabolic-program-no-descriptors.json) · [Raw RNA capacity control](metabolic-program-raw-only.json)

### Degree audit and legacy targets

The preserved target counts were exact after the fold-only expression screen. Degree matched exactly in 81.7% of direct, 90.6% of reaction and 69.2% of pathway gene instances. For pathway controls, the average absolute degree difference was 2.26. Thus these controls match neighborhood size and approximate degree and leave room for other differences between true and random contexts. [Degree diagnostics](degree_match_audit.json)

The original DLBCL/FUSCC kernel was also paired against its own three matched random priors, using the same selection rule and anchor as the original run. Across its 79 mapped coordinates, Spearman was 0.02931 for the biological neighborhood and 0.01650 for the randomized mean prediction. The paired Δ was +0.01280, 95% interval [+0.00087,+0.02661]. DLBCL stayed negative in absolute correlation (−0.08068 versus −0.09475); FUSCC improved from 0.12775 to 0.13930 and still lacks its original observation mask. These are study-conditional findings. [Legacy matched random results](legacy-random-controls.json)

<!-- published-benchmark-score-tables -->
## Common-support score tables

### RNA-only held-donor abundance

All rows share **1,124 eligible assay target coordinates** on the same donor observations.

| Method | Metabolite Spearman | Lipid Spearman | M | Paired Δ 95% interval |
|---|---:|---:|---:|---:|
| Raw RNA Ridge | 0.08226 | 0.25341 | 0.13361 | — |
| Lasso | 0.05165 | 0.16168 | 0.08466 | [-0.07066, -0.02757] |
| Elastic Net | 0.05128 | 0.15994 | 0.08387 | [-0.07176, -0.02882] |
| Random Forest | 0.05321 | 0.17843 | 0.09078 | [-0.06288, -0.02218] |
| XGBoost | 0.05642 | 0.16212 | 0.08813 | [-0.06745, -0.02472] |
| Lasso, 768 genes | 0.07402 | 0.18961 | 0.10870 | [-0.04228, -0.00668] |
| Elastic Net, 768 genes | 0.08023 | 0.23005 | 0.12517 | [-0.02521, +0.00806] |
| Metab8D-style RNA RF | 0.05306 | 0.17060 | 0.08832 | [-0.06543, -0.02470] |
| MetaRidge, nested episodic BulkFormer kernel | 0.08782 | 0.24397 | 0.13466 | [-0.00554, +0.00736] |
| ProgramHub, three-seed ensemble | -0.00457 | 0.12948 | 0.03564 | [-0.11904, -0.07353] |
| ProgramHub, seed 3019 | -0.01021 | 0.10018 | 0.02291 | [-0.13515, -0.08282] |
| OmniPLE, seed 3019 | -0.00544 | 0.09722 | 0.02536 | [-0.13260, -0.08054] |
| Historical GPR local | 0.08357 | 0.25341 | 0.13452 | [-0.00013, +0.00202] |
| Direct enzyme kernel | 0.08229 | 0.25341 | 0.13363 | [-0.00015, +0.00021] |
| Reaction neighborhood | 0.08217 | 0.25341 | 0.13354 | [-0.00023, +0.00010] |
| Pathway neighborhood | 0.08251 | 0.25341 | 0.13378 | [+0.00005, +0.00030] |

### Chemically resolved targets

All rows share **13 eligible assay target coordinates** on the same donor observations.

| Method | Spearman | Paired Δ 95% interval |
|---|---:|---:|
| Raw RNA Ridge | 0.25159 | — |
| Lasso | 0.16668 | [-0.18064, +0.01434] |
| Elastic Net | 0.12567 | [-0.22292, -0.02627] |
| Random Forest | 0.13513 | [-0.20601, -0.02564] |
| XGBoost | 0.09250 | [-0.26905, -0.04587] |
| Lasso, 768 genes | 0.13704 | [-0.20993, -0.01315] |
| Elastic Net, 768 genes | 0.17909 | [-0.16130, +0.01888] |
| Metab8D-style RNA RF | 0.13767 | [-0.21254, -0.01408] |
| MetaSage-style RNA XGBoost | 0.03407 | [-0.32101, -0.09760] |
| MetaRidge, nested episodic BulkFormer kernel | 0.25889 | [-0.01988, +0.03300] |
| ProgramHub, three-seed ensemble | 0.05282 | [-0.30189, -0.09692] |
| ProgramHub, seed 3019 | 0.04506 | [-0.32285, -0.09710] |
| OmniPLE, seed 3019 | -0.01084 | [-0.37735, -0.15270] |
| Historical GPR local | 0.25159 | [+0.00000, +0.00000] |
| Direct enzyme kernel | 0.25600 | [-0.02997, +0.03776] |
| Reaction neighborhood | 0.24852 | [-0.03004, +0.02539] |
| Pathway neighborhood | 0.26620 | [-0.00383, +0.03411] |

### Frozen GAZE comparison

GAZE has external training. For this table all predictors are rescored only where the author checkpoint has an unambiguous, train-seen target and every compared predictor has a forecast.

All rows share **11 eligible assay target coordinates** on the same donor observations.

| Method | Spearman | Paired Δ 95% interval |
|---|---:|---:|
| Raw RNA Ridge | 0.24874 | — |
| Lasso | 0.16159 | [-0.17910, +0.01386] |
| Elastic Net | 0.12423 | [-0.22165, -0.02394] |
| Random Forest | 0.13511 | [-0.20554, -0.01903] |
| XGBoost | 0.09502 | [-0.26427, -0.03950] |
| Lasso, 768 genes | 0.13235 | [-0.21261, -0.01322] |
| Elastic Net, 768 genes | 0.17442 | [-0.16615, +0.02035] |
| Metab8D-style RNA RF | 0.13574 | [-0.21471, -0.01068] |
| MetaSage-style RNA XGBoost | 0.03080 | [-0.32070, -0.09749] |
| MetaRidge, nested episodic BulkFormer kernel | 0.25826 | [-0.01942, +0.03727] |
| ProgramHub, three-seed ensemble | 0.03834 | [-0.31446, -0.10663] |
| ProgramHub, seed 3019 | 0.03246 | [-0.33158, -0.10681] |
| OmniPLE, seed 3019 | -0.02171 | [-0.38619, -0.15968] |
| Historical GPR local | 0.24874 | [+0.00000, +0.00000] |
| Direct enzyme kernel | 0.25208 | [-0.03100, +0.03710] |
| Reaction neighborhood | 0.24469 | [-0.03184, +0.02476] |
| Pathway neighborhood | 0.26267 | [-0.00445, +0.03316] |
| GAZE, frozen external checkpoint | -0.10250 | [-0.52106, -0.16889] |

### UnitedMet transductive comparison

This score averages within-fold Spearman. The Ridge comparator uses the same measured targets and held-out donors in each fold. This score has its own Ridge reference.

| Endpoint | Official-likelihood UnitedMet | Same-support Ridge | Paired Δ 95% interval |
|---|---:|---:|---:|
| All abundance and lipid M | 0.15075 | 0.19159 | [-0.06400, -0.01606] |
| Canonical metabolite Spearman | 0.17568 | 0.30576 | [-0.23044, -0.01256] |

[Integrated private-prediction scoring summary](integrated.json)

OmniPLE and the single-seed ProgramHub row use seed 3019 and the same two-arm, three-outer-fold support protocol. The three-seed ProgramHub ensemble has a separate row. [Six verified OmniPLE GPU training receipts and Slurm status](sicc-omniple-receipts.json) · [Scope, version and parameter fingerprints](run-protocol.json)
