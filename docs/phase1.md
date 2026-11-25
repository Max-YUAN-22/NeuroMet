# Phase 1 | Proteome-calibrated metabolic side network

## UCEC source and split audit

The 2020 discovery and 2023 confirmatory STAR Methods describe a shared physical TMT pool made from discovery tumor and normal tissue. The underlying protocols differ (TMT10 and TMT11). The publications describe gene-wise centering in their own analysis matrices. We tested the provenance of the actual CPGTA inputs separately. In PDC CDAP global proteome reports, Unshared Log Ratio is a gene-level log₂ ratio to the reference, adjusted by the median across genes within each individual sample. This transform uses no across-patient parameters. [Discovery STAR Methods](https://doi.org/10.1016/j.cell.2020.01.026) · [Confirmatory STAR Methods](https://doi.org/10.1016/j.ccell.2023.07.007) · [PDC CDAP technical report, pp. 8–9](https://pdc.cancer.gov/data-dictionary/CDAP_ProteinReports_description_20180914.pdf)

| QC | Discovery PDC000125 | Confirmatory PDC000439 |
|---|---:|---:|
| Case IDs paired by RNA and protein matrix | 95 | 138 |
| Unique primary tumor protein aliquot with complete PDC identifiers | 94 | 136 |
| Case pairs excluded for ambiguous primary tumor aliquot | 1 | 2 |
| CPGTA protein genes in tumor matrix | 10,768 | 10,934 |
| CDAP sample-design plexes with shared POOL as denominator | 17 (126) | 16 (126C) |
| Nonmissing CDAP and CPGTA values matched by gene and aliquot | 937,734 | 1,388,514 |
| Matching missingness | 100% | 100% |
| Measured values within 0.0051 log₂ units of CDAP | 100% | 100% |
| Mean raw registry protein coverage per paired case | 81.3% | 81.7% |
| Mean registry RNA symbol coverage per paired case | 100% | 100% |

See [CDAP verification checksums and study versions](phase1/ucec_quantitation.json). To reproduce the cross-check, download the two `sample.txt` and two TMT TSV Protein Assembly files listed in that JSON from the [PDC API](https://pdc.cancer.gov/pdc/publicapi-documentation). Save them outside Git. Extract each `cdap_manifest` array to `PDC000125-manifest.json` or `PDC000439-manifest.json`, then run the following from the repository root.

~~~bash
python -m data_pipeline.ucec_quantitation --cache data/raw \
  --reports artifacts/phase1/public-source-audit --manifests artifacts/phase1/public-source-audit
~~~

No eligible cases share an exact case submitter ID, PDC case UUID, sample UUID or aliquot UUID across the two studies. The confirmatory study also reports independent prospective recruitment. The RNA and protein join is at case level. The CPGTA RNA archive supplies gene symbols and case-level TPM (from GDC for these two studies). Both RNA matrices passed finite, nonnegative and positive-library checks. The archived columns sum to about 0.59 and 0.60 million at the median, respectively. The artifact records those totals, and Stage B preserves the published TPM values without reclosing the subset to one million. RNA-to-protein same-aliquot identity and exact RNA aliquot selection remain unverified. [CPGTA STAR Methods and Zenodo release](https://doi.org/10.1016/j.isci.2025.114500) · [Source archive record](https://doi.org/10.5281/zenodo.17366523)

**Primary split.** PDC000125 has 75 training and 19 development validation cases. PDC000439 supplies all 136 external test cases. The test study contributed no material to the reference pool. **Reverse sensitivity.** PDC000439 supplies 108 training and 28 validation cases. PDC000125 supplies 94 test cases. The reverse test study contributed material to the preexisting assay reference, so the CLI requires the supplementary scope explicitly. Both splits compare protein-derived pathway proxies on one shared relative quantitation scale. TMT plex designs, acquisition epochs and measurement error can still differ. No external cohort statistics were used for transforming features or targets, checkpoint selection, or calibration.

## Stage B experiments

The fixed [Reactome 98 registry](../configs/metabolic_pathways.json) contains 20 curated pathways and 624 distinct symbols intersected with the frozen COMPASS panel. Its gene sets, upstream resource, release number, stable IDs, gene map and GMT digests are recorded. Input RNA is log₂(TPM+1), standardized per gene on training cases. The protein target averages observed standardized gene-level log₂ ratios within each fixed pathway, then standardizes that average on the training set. Eligible targets require at least five measured proteins and at least half of their registry genes measured after the train-derived gene filter. There is no target imputation. The measurement is a **relative protein abundance proxy**. [Reactome downloads](https://reactome.org/download-data/)

Masked pathway attention feeds a two-layer concept Transformer and protein head (38,466 trainable parameters per model). The Gaussian model learns a bounded log-variance, and Huber is the point-prediction comparison. Ridge and Elastic Net use the same RNA panel and pathway targets, with penalties selected on development validation. The unsupervised control averages pathway RNA scores and calibrates their own mean and variance on training RNA only. Local software, hashes, configuration, partition sizes and checkpoints are recorded in the aggregate run manifests.

Exact numeric results by pathway, including Spearman, RMSE, MAE, target/scored coverage and NLL interval coverage, are in the [forward metrics](phase1/forward/pathway_metrics.csv) and [reverse sensitivity metrics](phase1/reverse/pathway_metrics.csv). RMSE/MAE are in training pathway standard-deviation units. Method-level values are unweighted pathway means. Valid coverage was 100% of pathway targets in both holdouts. Raw measured-gene coverage and target eligibility are separate statistics.

### Primary external results

| Method | Spearman | RMSE | MAE | Coverage |
|---|---:|---:|---:|---:|
| Ridge | 0.480 | 0.882 | 0.696 | 100% |
| Elastic Net | 0.435 | 0.913 | 0.719 | 100% |
| Heteroscedastic NLL | 0.351 | 0.934 | 0.730 | 100% |
| Huber | 0.351 | 0.945 | 0.743 | 100% |
| RNA-only unsupervised pathway control | 0.230 | 1.363 | 1.015 | 100% |

Ridge had the highest mean Spearman and lowest mean RMSE and MAE in both directions. The NLL model's nominal 90% intervals covered 86.9% of the forward targets on average across pathways and 84.8% in the reverse analysis. This first round used one fixed split seed and one training seed. These point estimates do not support neural superiority or uncertainty gating.

- [Forward training curves](phase1/forward/training_curves.png) and [run manifest](phase1/forward/run.json)
- [Reverse training curves](phase1/reverse/training_curves.png) and [run manifest](phase1/reverse/run.json)
- [Discovery-only pilot](phase1/within-discovery/summary.csv) with a 60/15/19 split. It uses a preexisting assay reference that includes discovery study tissue. Use the forward run for the independent study-held-out estimate.

## Additional CPTAC studies

The [23-study candidate QC table](phase1/candidate_qc.csv) links official labeling platforms and matrix-level eligibility. [Study-level coverage, checksums and exclusion counts](phase1/study_qc.json) retain a row for each registered pathway and study. [PDC study catalog](phase1/pdc_study_catalog.json) supplies official assay type and version metadata.

Nineteen registrations had paired archives containing 1,985 exact case-ID pairs. After matching a single primary tumor protein aliquot with full PDC identifiers and applying RNA/target coverage criteria, 1,939 cases in 18 studies pass case-level QC. PDC000214 had 23 header-level pairs and no verified unique primary tumor protein aliquot. Four registrations lacked an RNA matrix mapping. The other 16 case-QC-pass studies outside the UCEC pair include TMT10, TMT11 and iTRAQ4. None yet has verified quantitation-scale continuity with the UCEC reference or with another reviewed comparison group. The evaluation planner supports study- and cancer-held-out scopes and rejects unmatched reference/normalization evidence. This round has no approved cancer-held-out fit. The 198 TCGA barcode cases are explicitly tracked and individual overlap with the COMPASS PT training roster remains unresolved.

## Official COMPASS follow-up

- The pinned native `extract()` applies `log2(TPM+1)` and the checkpoint scaler before constructing GeneData. Native `project()` constructs GeneData from the original TPM tensor. The test intercepts the upstream dataset input for both calls. The adapter uses native input behavior and exports 44 scalar columns including the cancer token and 43 × 32 biological concept vectors.
- Rose had 89 real baseline profiles matching clinical and GEO RECIST. The checkpoint panel had 15,651 exact matches. The reviewed 21-symbol allowlist is zero-filled only at the COMPASS input boundary and is recorded as unmeasured. Other missing sets and duplicate identifiers fail. [Rose verification](phase1/rose_verification.json)
- Gide's 48 distinct numeric patient IDs expand to 73 unique arm-qualified IDs and 73 unique RNA accessions when the two COMPASS releases are joined. The therapy groups contain 41 PD1 monotherapy and 32 combination patients. The main benchmark retains the official response labels (40/73). The Gide paper includes stable disease longer than six months. The separate sensitivity uses PFS days as a duration proxy, marks six official nonresponders as responders and compares unchanged checkpoint probabilities. [Gide et al.](https://pubmed.ncbi.nlm.nih.gov/30753825/) · [Gide verification](phase1/gide_verification.json)

| Gide label definition | AUROC | AUPRC (average precision) |
|---|---:|---:|
| Official COMPASS | 0.7977 | 0.8066 |
| Gide durable SD sensitivity using PFS proxy | 0.7729 | 0.8371 |

All probabilities came from the real official leave-Gide checkpoint. The adapter and the upstream local predictor had maximum absolute difference 0. Browser server parity was not exercised. This benchmark measures an existing COMPASS model with two label definitions and does not train an ICI model.

## Verification and scope

Both external checkpoint reloads reproduced the pathway metrics and summary CSVs byte-for-byte on CPU. RNA-only export of both means, heteroscedastic variance and concept tensors matched the paired evaluation for two real confirmatory RNA profiles within floating-point tolerance. The published Git tree contains aggregate QC, results and figures. Local artifacts contain the private case lists, outputs and checkpoints. [Test results](phase1/test-results.txt)

Linux CUDA is selectable and remains to be exercised on a GPU. The UCEC split does not establish performance across cancers or evidence of a clinical ICI improvement. Stage C has not been started.
