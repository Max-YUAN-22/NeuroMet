# MetaRidge kernel complementarity

Does a frozen BulkFormer view improve prediction for unseen donors beyond a linear RNA kernel and equally tuned RNA-only mixtures? The original fitting-only archive estimates a same-penalty metabolic gain of +0.00027, with a 95% paired donor interval of [−0.00139, +0.00182]. The controlled replay adds centered-trace matching to distinguish changes in representation from changes in overall kernel scale. [Three-fold archive](../round2/nested-bulkformer.json)

## Development protocol

- Reuse the original three donor-disjoint v1.2 fitting folds. Standardize features and apply the assay-specific outcome transforms inside each training partition.
- Select the Raw RNA Ridge penalty on three inner donor folds using mean target Spearman. Lock it for every comparison. Select each mixture weight on the same folds from `{0, 0.25, 0.5, 1, 2}` by observed standardized MSE plus `0.02 × weight²`. Select the strongest RNA-only control using the same inner-fold objective.
- For `t(K) = trace(H K H)` and training centering matrix `H`, use `(K_RNA + weight × t(K_RNA)/t(K_aux) × K_aux) / (1 + weight)`. Apply the training trace ratio to the corresponding query kernel. Include frozen-only, rank-linear RNA, log-RNA RBF and a fixed Gaussian projection of fold-standardized log RNA at the frozen embedding width. Record centered kernel alignment as a descriptive measure. [Centered kernel alignment](https://www.jmlr.org/papers/v13/cortes12a.html)
- Pool held-fold profiles. Require eight observed donors and a nonconstant outcome for each target. Score every model on the same targets and observed profiles. Average target Spearman within panels, panels within studies and studies within endpoints. Use the scope contract's weights for the composite M. The primary contrast is frozen mixture versus Raw RNA Ridge. The strongest matched RNA control provides the next contrast.
- Use 2,000 paired donor bootstrap draws by study, with shared draw weights for every panel measuring a donor. Report metabolite and lipid effects, coverage and bootstrap sparsity. Repeat after averaging the shared observed profiles within each donor and target. Bootstrap intervals condition on the cohorts and fitted predictions.

## Reproduce locally

Install `course_benchmark/requirements.txt` and pytest in Python 3.12. Run from the repository root.

```bash
python -m metacompass.metabolic_kernel_complementarity --out /tmp/archive.json archive \
  docs/metabolic-performance-results/round2/nested-bulkformer.json
python -m metacompass.metabolic_kernel_complementarity --out /tmp/synthetic.json synthetic
python -m pytest -q tests/test_metabolic_kernel_complementarity.py
```

The synthetic pilot uses a planted nonlinear RNA signal, a duplicate raw view and an unrelated view. Five seeds use 72 donors each, with two profiles per donor, six targets and approximately 20% missing labels. The tests check scale invariance, exclusion of held-fold labels and observation-matched donor scoring.

Run the original replay where the v1.2 open-core release, scope contract and frozen fitting-view cache are accessible. The preflight checks the published fingerprints for the scope, target strata, prepared RNA, donor split, protected registry and all nine assay files before decoding assay values. It reports missing and different assets individually. The replay decodes original fitting labels only. It verifies each fitting panel's sampled target order and profile and donor counts against the original formal baseline receipt before running the new comparisons. The output contains aggregate scores, donor intervals, fold selections and the input checks. [Original baseline receipt](../results/legacy-statistical-and-external.json) · [Protected registry fingerprint](../results/program-curves/omniple-metabolic-program-pilot-3019-1.json)

```bash
python -m metacompass.metabolic_kernel_complementarity --out "$OUT/v12-input-audit.json" preflight \
  --release "$V12_RELEASE" --scope "$V12_SCOPE" --frozen "$BULKFORMER_CACHE"
python -m metacompass.metabolic_kernel_complementarity --out "$OUT/kernel-complementarity.json" replay \
  --release "$V12_RELEASE" --scope "$V12_SCOPE" --frozen "$BULKFORMER_CACHE"
```

With the historical CUDA cache, pass `--legacy-packet "$BULKFORMER_INPUT_PACKET"` to each command. The archived packet hash pins the embedding row order. With the regenerated fitting-only cache, the command checks the saved RNA, row-order and feature hashes. An end-to-end exercise using 48 simulated fitting donors and 128 simulated targets verified the input checks and three-fold replay. Reproducing the official v1.2 scores still requires the original data and scope.

The 28 GitHub branch heads match the cloned tracking refs. A content audit of the 1,353 reachable Git blobs and any Git LFS pointers found zero matches for 17 published fingerprints covering the scope, frozen inputs, nine assays and legacy embedding files. This audit checks bytes and Git pointers without decoding any assay arrays. The current clone therefore lacks the original replay inputs even under alternate filenames. GitHub Releases and visible Actions records were also checked. The release writeup places the original matrices in the private SICC workspace. [Original release writeup](../../expanded-corpus-v12/README.md)

```bash
python -m scripts.metabolic_v12_git_asset_audit --repo . --out "$OUT/v12-git-assets.json"
```

### Replay with custody of the original inputs

The data custodian can run the original `replay` in its current environment and return the aggregate JSON. Where the fitting data can be transferred, the custodian can instead derive a fitting kernel bundle on the same environment. It verifies the published scope, split and protected-registry fingerprints and the original assays before loading fitting labels. It writes nested-fold Gram and cross-kernel matrices, selected fitting targets, fitting labels, grouped fold assignments and ordered integer donor codes. The bundle contains no RNA profiles, individual frozen embedding vectors, original row or donor identifiers, or project development or test outcomes. The kernels and labels still carry participant-level information and should travel only through the approved data-access channel. The exported receipt records the custodian's source verification.

```bash
python -m metacompass.metabolic_v12_kernel_bundle export \
  --release "$V12_RELEASE" --scope "$V12_SCOPE" --frozen "$BULKFORMER_CACHE" \
  --out "$OUT/v12-fitting-kernels"
# Receive the completed.json SHA-256 separately from the bundle.
python -m metacompass.metabolic_v12_kernel_bundle replay \
  --bundle "$V12_FITTING_KERNELS" --receipt-sha256 "$CUSTODIAN_RECEIPT_SHA256" \
  --out "$OUT/v12-fitting-kernel-replay.json"
```

Pass `--legacy-packet "$BULKFORMER_INPUT_PACKET"` when exporting the historical CUDA cache. The receiver checks every package fingerprint before decoding numeric values. It verifies the documented panel identities and target orders, checks donor grouping within and across panels and repeats selection, fitting, scoring and the paired donor bootstrap. Inner assignments are saved before replacing donor identifiers, so the same identity-derived folds and bootstrap draw order are preserved. Local verification relies on the custodian to attest how the kernels were derived from the original sources. Access to the original inputs is needed to independently verify that link.

A simulated v1.2 transfer with 48 fitting donors and 128 targets reproduced the prior tuning, scores and paired intervals exactly. The exported files repeated byte for byte, and a changed panel failed before numeric arrays opened. On all four measured Washington heart panels, the derived-kernel path reproduced each of the seven methods' forecasts and selected settings elementwise. This check verifies that the refactored readout preserves the public-data computation. The original custodian bundle remains outstanding. [Washington RNA](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE334029) · [Washington assays](https://www.metabolomicsworkbench.org/rest/study/study_id/ST005210/summary)

### Public SKCM source trace

The PDC RP, HILIC and lipidome study versions each list 158 aliquots and 316 runs. The existing specimen rules give 105 unambiguous case and sample submitter ID pairs per study. Querying open STAR file metadata and checking each file's associated GDC entity recovers the same 104 unique primary tumor RNA file joins across all three studies. The additional PDC case lookup reproduces all 158 aliquots and supplies zero GDC sample UUIDs. The join therefore uses the archived specification's case and sample submitter IDs. Applying the code's default rule for newly added donors to the 104 candidates gives 64 fitting, 16 inner validation and 24 outer development donors. All three totals match the six v1 panel receipts, and the fitting total matches the v1.2 reference. The historical assignments and protected registry are needed to verify membership before decoding fitting outcomes. [RP metabolome](https://pdc.cancer.gov/pdc/study/PDC000739) · [HILIC metabolome](https://pdc.cancer.gov/pdc/study/PDC000740) · [Lipidome](https://pdc.cancer.gov/pdc/study/PDC000741) · [GDC metadata API](https://docs.gdc.cancer.gov/API/Users_Guide/Search_and_Retrieval/) · [v1 split receipt](../../expanded-corpus-v1/release_summary.json)

The official supplement directory identifies the two baseline log2 workbooks and their separate run-order-corrected variants. Two feature-only ontology files were extracted with exact archive ranges and checked by CRC and SHA-256. The 768 public evaluation coordinates reproduce the original target-order fingerprints. All 512 metabolite names occur in the corresponding acquisition mode, with 10 names shared by multiple source features within that mode. The lipid ontology gives literal name or feature-ID matches for 19 of 128 negative-panel coordinates and 108 of 128 positive-panel coordinates. It encodes positive adducts for 862 of 919 features and omits an adduct sign on the other 57. The negative-panel matches provide name-level evidence. The author validation folder contains two expression matrices. Metabolite and lipid workbooks occur in the discovery folder. This trace accessed no RNA arrays or quantitative assay arrays. [Author SKCM study](https://doi.org/10.1158/2159-8290.CD-26-0302) · [Public target mapping](../published-benchmark/mapping.tsv)

To reproduce the audit, use `STUDY`, `BIO` and `DESIGN` from `metacompass.expanded_cptac` for the three PDC accessions, with follow-up queries scoped to each returned study UUID. Save the JSON data as `<PDC>.json`. Use `CASES` for the PDC000741 case interface, save the complete case rows as `PDC000741-case-metadata.json` and verify the total across pages. Query the GDC file endpoint with the existing `gdc_filters` and `GDC_FIELDS` over those case submitter IDs and save the distinct hits as `gdc_files.json`. The audit used batches of six case IDs, checked each page against its reported total, and sorted by file ID. [PDC GraphQL API](https://pdc.cancer.gov/pdc/publicapi-documentation)

Read the PDC ZIP central directory for file ID `d4659d00-ae1d-11f1-b328-0a200668d9ef`. Save the archive member path, uncompressed length, compressed length and CRC32 as `name`, `length`, `compressed` and `crc32` records under `members` in `pdc741-supplement-members.json`. Extract only `metabolite_ontologies.csv` and `lipid_ontologies.csv`. Save the archive filename, file ID and member path, CRC32 and SHA-256 records as `pdc-source-ontologies.json`. Keep the original versioned metadata snapshots with their fingerprints.

```bash
python -m scripts.metabolic_skcm_source_audit --metadata "$SKCM_SOURCE_METADATA" \
  --out "$OUT/skcm-source-audit.json"
```

## Verified checkpoint and local inference

Use BulkFormer revision `cec8b90587691341f44e9ac6b46ce18c82c60bcd` and its `latest-20261106-epoch20-update148300` bundle. The published `model.pt` SHA-256 matches the PR #26 archive. The bundle manifest and serialized checkpoint agree on epoch 20 and update 148,300. The separate release `training_config.json` lists epoch 19 and update 140,885, so use the manifest and payload for checkpoint identity. That configuration reports 711,826 training samples and provides no specimen-level training inventory. [Pinned published download manifest](https://github.com/KangBoming/BulkFormer/blob/cec8b90587691341f44e9ac6b46ce18c82c60bcd/src/bulkformer/manifests/latest.json)

The probe uses upstream float32 inference and observed-gene mean pooling. For the Metal comparison, it keeps the released sparse graph block on the CPU. Test inputs contain RNA alone. The brain metastasis probe uses one deterministically selected linked specimen from each center and matches 12,837 of 19,973 gene positions by unique released symbols. The SH-HCC probe uses one linked tumor/adjacent pair and matches 19,807 positions by Ensembl ID. Both produce finite 768-dimensional embeddings. The maximum CPU-to-Metal relative L2 error is below `3e-6` across the four profiles. These probes establish local inference readiness. The archived fitting features still require the original input axes and partitions.

When the original scope and prepared v1.2 release are available, rebuild the fitting-view cache from the verified RNA, frozen donor roles and assay row indexes. The rebuild excludes monitor and held rows and leaves target arrays unread. It records the scope, RNA, split, checkpoint, feature and row fingerprints. The regenerated artifact covers fitting rows and uses the archived float32 pooling recipe. Its byte fingerprint can differ from the historical full CUDA cache. The replay accepts the regenerated receipt after verifying the source, row membership and feature shape.

```bash
PYTHONPATH="$BULKFORMER/src" python -m metacompass.metabolic_bulkformer_cache \
  --archive docs/metabolic-performance-results/round2/nested-bulkformer.json \
  --release "$V12_RELEASE" --scope "$V12_SCOPE" --weights "$BULKFORMER_LATEST" \
  --out "$BULKFORMER_CACHE" --device mps
```

In an integration run with public CMUH RNA and simulated original-release roles, the command encoded the three designated fitting rows and excluded one monitor row and one held row. The stored target array was deliberately unreadable without pickle. The three vectors were identical to the corresponding vectors from direct CMUH inference on the same device. The original v1.2 matrices and scope remain necessary to reproduce the archived scores.

```bash
python -m scripts.metabolic_shhcc_audit --archive author-v1.5.zip \
  --out /tmp/shhcc-audit.json --probe-rna /tmp/shhcc-rna.csv
PYTHONPATH="$BULKFORMER/src" python -m scripts.metabolic_bulkformer_probe \
  --bundle "$BULKFORMER_LATEST" --archive docs/metabolic-performance-results/round2/nested-bulkformer.json \
  --rna /tmp/shhcc-rna.csv --gene-axis ensembl --input-scale counts --compare-mps \
  --out /tmp/shhcc-bulkformer.json
```

The upstream historical model card gives a 719,174-profile epoch-19 corpus across ARCHS4 (668,208), DiSignAtlas (3,899), GDC (27,279) and GTEx (19,788). The epoch-19 and epoch-20 published manifests pin the same training configuration bytes. The configuration records 711,826 training and 7,348 total validation profiles, so the documented epoch-19 split would have included at least 19,931 GDC profiles. The 104 candidate RNA files traced from the original SKCM panels also come from GDC and belong to CPTAC-3. This establishes shared source-collection provenance. The exact GDC files used in pretraining and any changes between checkpoint rosters remain unverified. No RNA or assay arrays were decoded for this audit. [Historical model card](https://github.com/KangBoming/BulkFormer/blob/bd01091143b52a82eb7d9b77b1dda2d75297c2cf/docs/models/latest.md) · [Final checkpoint release](https://github.com/KangBoming/BulkFormer/commit/cec8b90587691341f44e9ac6b46ce18c82c60bcd)

```bash
python -m scripts.metabolic_bulkformer_source_audit --upstream "$BULKFORMER" \
  --training-config "$BULKFORMER_LATEST/training_config.json" \
  --skcm-trace "$OUT/skcm-source-audit.json" --out "$OUT/bulkformer-source-lineage.json"
```

## Public CAMP BRCA1 pilot

The public native RMA track provides a real-data test of RNA rank, RBF and random-projection mixtures. Use the authors' pre-fill metabolite sheet and the original GEO donor grouping. The code checks the published archive checksum, 29,393 measured values and the 46-fit/17-development donor partition before fitting. The leading contrast is the inner-selected RNA-only mixture versus Raw RNA Ridge. Report tissue-mean predictions and tumor-only, normal-only and donor-mean sensitivities. This historical development track uses microarrays. [CAMP v0.3.4](https://zenodo.org/records/7874228) · [GSE37751 sample metadata](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE37751&targ=gsm&form=text&view=brief)

```bash
python -m metacompass.metabolic_camp_kernel_pilot \
  --archive pancancer_metabolomics_v.0.3.4.tar.gz \
  --geo GSE37751_metadata.txt --out /tmp/camp-brca1-pilot.json
```

On 349 common development targets and 7,683 observed labels, the inner-selected RBF mixture scored mean Spearman 0.37091, compared with 0.36955 for the same-penalty Raw RNA Ridge. The paired donor-bootstrap difference was +0.00137 [−0.00383, +0.00633]. Donor-mean scoring gave +0.00318 [−0.00331, +0.01071]. The tissue-mean comparator scored 0.23109 on common development profiles. These estimates support a useful linear RNA readout and leave the incremental kernel effect unresolved.

The split sensitivity uses the original 46 CAMP fitting donors and 78 profiles. It repeats nested three-fold donor CV with outer partition seeds 3019, 3027, 3041, 3053 and 3061. All repeats use the same inner tuning rules, penalty grid and matched mixture scale. Compare the inner-selected RNA mixture against Ridge using a target set shared across all repeated partitions and methods. The repeat-level donor intervals condition on each corresponding fitted set of predictions. Summarize split sensitivity across the five repeats and retain each repeat's interval. The original 17 development donors do not participate in tuning or scoring here. [CAMP v0.3.4 release](https://zenodo.org/records/7874228)

```bash
python -m metacompass.metabolic_camp_kernel_pilot --fit-resampling \
  --archive pancancer_metabolomics_v.0.3.4.tar.gz --geo GSE37751_metadata.txt \
  --out "$OUT/camp-brca1-fit-resampling.json"
```

The five repeats shared 386 targets and 20,265 observed profile–target cells. The primary RNA mixture contrast was 0 in the first repeat and negative in the other four. Its median was −0.00243. The donor-mean median was −0.00252 on 14,024 donor–target observations. Seven of the 15 held folds gave the chosen auxiliary RNA kernel a nonzero weight. All auxiliary weights were zero in the first repeat. The five repeats reuse the same donors, so their intervals describe sensitivity to fold design. This test concerns RNA-only kernels on native microarrays. [CAMP v0.3.4](https://zenodo.org/records/7874228)

### Blind forecasts for a second breast cancer study

GSE173991 provides publicly processed RNA for 24 human breast tumor specimens from the UNC Tissue Procurement Facility. The authors used the same tumor specimens for RNA and LC–MS. GEO links the 24 titles to distinct BioSample accessions. Full donor-level correspondence and quantitative target identity require the assay-side metadata. The archived fitting cohort GSE37751 draws from the greater Baltimore area. We found no exact match for any of the 40 GSE173991 accessions in the November 6 ARCHS4 sample index or the 581,503-row original-paper PreBULK map. Raw RNA sequencing reads use controlled dbGaP access, and the specific Latest checkpoint's training membership remains unresolved. [GSE173991](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE173991) · [Liao et al.](https://doi.org/10.1158/0008-5472.CAN-21-2745) · [GSE37751](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE37751) · [BulkFormer paper map](https://github.com/KangBoming/BulkFormer/issues/8)

We excluded normal tissue and xenografts, discarded the explicit `Group` row and matched 15,253 literal gene symbols. Before estimating any external assay score, we fit on the 45 historical CAMP fitting donors with a tumor profile. Targets required at least eight measured fitting donors and an unambiguous CAMP KEGG or HMDB candidate ID. This produced 238 target columns eligible for assay-identity review. The query gene-wise mean and standard deviation were estimated from the 24 unlabeled tumor RNA profiles and aligned to CAMP RMA moments. This cohort-level calibration makes any eventual transfer score conditional on access to the unlabeled query cohort. Inner fitting folds used native CAMP profiles. The Ridge penalty was eight, and rank, RBF and projection weights were all zero. All five model variants produced identical predictions for every candidate specimen and target. The lock stores both ordered axes, prediction fingerprints and model settings. Absolute Spearman scores, assay support and a score interval remain unverified until external donor and assay metadata are confirmed. The current run used RNA kernels without pretrained representations. [AACR supplementary assay deposit](https://doi.org/10.1158/0008-5472.22431225.v1) · [CAMP official release](https://zenodo.org/records/7874228)

Extract the exact `PreprocessedData_BRCA1.xlsx` member from the CAMP archive used above. Download the GEO supplemental expression file and `targ=gsm&form=text&view=brief` records for GSE173991. The CLI verifies the complete expression file digest, GEO sample roster and the CAMP workbook digest. It accepts no external outcome input.

```bash
python -m metacompass.metabolic_camp_breast_transport --archive "$CAMP_ARCHIVE" \
  --camp-geo "$CAMP_GEO" --camp-book "$CAMP_BOOK" --matrix "$LIAO_RNA" \
  --metadata "$LIAO_GEO" --out "$OUT/camp-to-liao-forecast"
```

## Independent validation

Freeze target matching, assay coverage rules, evaluation metrics, the minimum meaningful gain and the precision target before opening independent labels. Audit cohort and donor exposure across representation pretraining, supervised fitting and prior model selection. Archive forecasts before scoring genuinely independent cohorts. Report both the Ridge and strongest RNA-only contrasts on the same support. A biological mechanism requires an independent experimental test. A lipid claim requires independent lipid cohorts. [Nature Portfolio machine learning checklist](https://www.nature.com/documents/ML-reporting-summary.pdf) · [ML data leakage taxonomy](https://doi.org/10.1016/j.patter.2023.100804)

The public SH-HCC release links RNA and all three metabolite/lipid assay headers for 15 specimens from eight participants. Six participants have both tumor and adjacent tissue, and five have exactly one specimen in each tissue. These counts precede assay quality and target-coverage filters. The audit leaves quantitative outcomes unread. This cohort supports input qualification. Its paired support is below the eight-donor minimum for paired tissue scoring, and checkpoint pretraining exposure remains unresolved. [Author's pinned v1.5 archive](https://zenodo.org/records/19926040) · [Primary study](https://doi.org/10.1016/j.jlr.2026.101081)

### GEO screen after checkpoint publication

The GEO release query returned 521 series indexed under human between November 7 and 25, 2026. Of these, 20 matched at least one assay term. Review of all 20 series records found no public clinical bulk-RNA cancer cohort with same-specimen quantitative metabolomics and confirmed donor-level support. The metadata-update query returned six additional series whose releases preceded the checkpoint, including CMUH tumor RNA. These findings are scoped to GEO, this date window and the indexed terms. The date on a series record can differ from its specimen release dates or first availability in other repositories. [NCBI GEO query guide](https://www.ncbi.nlm.nih.gov/geo/info/qqtutorial.html) · [BulkFormer release manifest](https://github.com/KangBoming/BulkFormer/blob/cec8b90587691341f44e9ac6b46ce18c82c60bcd/src/bulkformer/manifests/latest.json)

| Reason for ineligibility in the cancer validation | GEO series |
|---|---|
| Cell-line, organoid, isogenic or technical replicate study | GSE234662, GSE234664, GSE236126, GSE261701, GSE309869, GSE319832, GSE354043, GSE354640, GSE354866, GSE355017 |
| Protein or DNA assay investigated, or mouse cohort | GSE312306, GSE350229, GSE353321 |
| Sequenced cell exposure experiment differs from the human tissue metabolomics arm | GSE354602 |
| Single-cell or spatial RNA design | GSE300341, GSE326628 |
| Noncancer cohort with RNA and metabolomics from different sample types | GSE328687, GSE329249, GSE350954 |
| Purified pancreatic beta-cell perturbation, ten RNA libraries | GSE348135 |

The cardiac cohort GSE334029 and ST005210 supports a separate cross-tissue feasibility assessment. Exact donor and tissue identifiers joined 68 specimens across 34 people. Sex and availability-normalized hypertension, coronary artery disease and diabetes labels agreed for all 68 joins. The depositor's targeted-metabolomics quality flag retained 62 specimens, covering 28 donors with both tissues. The 80 GEO specimen records are dated September 15, 2026. ARCHS4 contained 52 RNA accessions, including 44 of the joined specimens across 31 donors. A range-read scan of the official snapshot's 1,133,451 accession entries reproduced the same set. The paper's 581,503-row PreBULK map had no exact match. The specific Latest checkpoint's training membership remains unresolved. Of the three PDC–CMUH lipid candidates, only CE 18:1 had a direct RefMet match in the 1,347 Workbench annotation rows from three of the five registered analyses. The CE was indexed under positive HILIC, for which the summary omitted units. Workbench reports internal-standard or pooled-QC-scaled ratios and peak intensities for other analyses. Quantitative assay values were left unread. [Heart RNA](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE334029) · [Workbench study](https://www.metabolomicsworkbench.org/rest/study/study_id/ST005210/summary) · [Compound annotations](https://www.metabolomicsworkbench.org/rest/study/study_id/ST005210/metabolites) · [ARCHS4 release](https://archs4.org/download) · [PreBULK accession map](https://github.com/KangBoming/BulkFormer/issues/8)

For reproduction, save NCBI GEO ESearch JSON responses with `db=gds`, `retmode=json` and every result ID. Use the query `("2026/11/07"[PDAT] : "2026/11/25"[PDAT]) AND "Homo sapiens"[ORGN] AND gse[ETYP]` for `geo-esearch-all.json`. Add `AND (metabolom*[All Fields] OR lipidom*[All Fields] OR "mass spectrometry"[All Fields] OR "LC-MS"[All Fields] OR "LC-MS/MS"[All Fields] OR "GC-MS"[All Fields])` for `geo-esearch-direct.json`. Use `UDAT` in place of `PDAT` for `geo-esearch-updated.json`. Save three controls. Use `GSE320365[ACCN]` plus the assay terms for `geo-esearch-positive_before.json`, the direct query constrained to that accession for `geo-esearch-positive_excluded_after.json`, and expand its start to July 1, 2026 for `geo-esearch-positive_in_release_window.json`. Save the GEO text pages with `targ=self&form=text&view=full` as `<GSE>.record.txt`. GEO search results are a mutable index. Preserve the responses with the audit fingerprint.

Save GEO `GSE334029` with `targ=gsm&form=text&view=brief` as `GSE334029-family-meta.txt`. Save Workbench `ST005210/summary`, `/factors` and `/analysis` with filenames `ST005210-<endpoint>.json`. Save `ST005210/metabolites` as `ST005210-target-annotations.json`. Save the ARCHS4 human search responses for GSE334029 and the controls specified below as `<GSE>-archs4.json`. For `GSE334029-archs4-snapshot.json`, use the accession-only scan below and the GEO specimen list in place of the CMUH crosswalk.

```bash
python -m scripts.metabolic_external_cohort_audit --metadata "$GEO_HEART_METADATA" \
  --prebulk "$PREBULK_SAMPLE_MAP" --cmuh-eligibility "$OUT/cmuh-eligibility.json" \
  --out "$OUT/external-cohort-audit.json"
```

### Measured cardiac donor comparison

The cardiac method comparison uses GEO GSE334029 and Workbench ST005210, with a design committed before quantitative assay access (commit `5ea2ac1`). The left ventricular positive-mode panel is primary. The other tissue and the negative-mode assay are secondary. There are 28 left ventricular and 34 epicardial adipose specimens after the exact donor, tissue and targeted-QC checks. Both observations from a donor share the outer assignment. Models are trained separately within tissue. The same three inner folds select the Ridge penalty and matched auxiliary kernel weights. The RNA controls and pinned BulkFormer share a gene axis and log2 length-adjusted expression input. The outcomes are log2(1 + relative peak area ratios). Preserve deposited zeros and missing values, and grade the common observed support with 2,000 paired donor resamples. The primary gain and interval half-width thresholds are +0.01 and 0.02. [GSE334029](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE334029) · [Positive-mode source](https://www.metabolomicsworkbench.org/rest/study/analysis_id/AN008898/mwtab/txt) · [Negative-mode source](https://www.metabolomicsworkbench.org/rest/study/analysis_id/AN008899/mwtab/txt)

The two GEO count files agree on all 4,853,440 cells for the 80 libraries. Exact gene length matching covers 49.3–71.1% of reads in the 62 registered specimens. The sensitivity registered before score review (commit `486ad7c`) uses exact length where present and a unique Ensembl stable ID for remaining genes. It covers 99.932–99.984% of reads. The common model axis grows from 14,341 to 19,860 genes. Gene-level exon union lengths approximate TPM. Workbench's negative-mode index says class internal standard. Its deposit names 4-nitrobenzoic acid and confirms scaling to the pooled quality control mean. The replay checks the latter description explicitly. [Ensembl release 104](https://ftp.ensembl.org/pub/release-104/gtf/homo_sapiens/) · [Assay metadata](https://www.metabolomicsworkbench.org/rest/study/study_id/ST005210/analysis)

| Assay and tissue | Donors | Scored targets | Exact version Δρ vs Ridge | Stable-ID fallback Δρ vs Ridge |
|---|---:|---:|---:|---:|
| Positive, left ventricle | 28 | 230 | −0.0168 [−0.0534, +0.0210] | +0.0021 [−0.0323, +0.0324] |
| Positive, epicardial fat | 34 | 230 | −0.0029 [−0.0197, +0.0140] | 0.0000 [0.0000, 0.0000] |
| Negative, left ventricle | 28 | 191 | −0.0571 [−0.1324, +0.0075] | −0.0499 [−0.1253, +0.0069] |
| Negative, epicardial fat | 34 | 160 | −0.0080 [−0.0358, +0.0179] | −0.0046 [−0.0277, +0.0165] |

The primary contrast against the strongest matched RNA control was +0.0162 [−0.0254, +0.0503] with exact versions and +0.0336 [−0.0105, +0.0784] with stable IDs. Neither primary contrast met both criteria with either normalization. In an exploratory diagnostic performed after the pooled score review, a model that returned each training fold's target mean had pooled ρ −0.2881 in the primary panel and averaged zero within folds. Within-fold Ridge and fusion ρ averaged −0.0138 and −0.0209 for exact versions, then −0.0205 and −0.0296 for stable IDs. The diagnostic shows that differences in the training-fold intercept can contribute to markedly negative pooled correlations. It preserves the registered pooled comparisons. This is method replication within a distinct cohort, conditional on the specific encoder. ARCHS4 contains 42 of the 62 scored RNA specimens from 31 of the 34 donors. Exact pretraining overlap and original-fit external transport remain unresolved. [Cross-validation distributional bias](https://pubmed.ncbi.nlm.nih.gov/41313770/) · [ARCHS4](https://archs4.org/download)

Use the exact GEO counts file, `Homo_sapiens.GRCh38.104.chr_patch_hapl_scaff.gtf.gz` and the two Workbench mwTab text files. Save them at `$HEART/GSE334029-counts.csv.gz`, `$HEART/Ensembl104.gtf.gz`, `$HEART/AN008898.mwtab.txt` and `$HEART/AN008899.mwtab.txt`. Use the source metadata filenames from the cohort screen above. The encoder and replay retain the input hashes and per-panel observation and forecast packs. The two replay runs for each gene-matching policy are byte-identical when run from the same encoded RNA.

```bash
spec=configs/metabolic-heart-kernel.json
PYTHONPATH="$BULKFORMER/src" python -m metacompass.metabolic_heart_kernel encode \
  --study "$HEART" --metadata "$GEO_HEART_METADATA" --weights "$BULKFORMER_LATEST" \
  --spec-path "$spec" --device mps --out "$OUT/cardiac-encoded"
python -m metacompass.metabolic_heart_kernel replay \
  --study "$HEART" --metadata "$GEO_HEART_METADATA" --encoded "$OUT/cardiac-encoded" \
  --spec-path "$spec" --out "$OUT/cardiac-replay"
python -m scripts.metabolic_heart_fold_audit --replay "$OUT/cardiac-replay" --out "$OUT/cardiac-folds.json"
```

The stable-ID run passes `--sensitivity-spec configs/metabolic-heart-kernel-stable-sensitivity.json` to both the encoder and replay and uses separate output directories.

### Washington to Sydney cardiac transfer

The protocol in commit `b7c3a68` registered a fixed transfer from 28 Washington left ventricular donors to 16 Sydney Age-OME left ventricular donors before accessing the Sydney abundance values. The same 16 Sydney donor IDs match the GEO RNA and Workbench sample registry, with eight per age group. Within each ion mode, the target join uses a unique RefMet ID in each study, agreement of submitted names after the registered normalization, and eight finite Washington fitting observations. The annotation filter retained 21 positive and 16 negative candidates. The fitting coverage filter left 13 and 14, respectively. Hyperparameters were selected with Washington donor folds alone. [Washington GEO](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE334029) · [Sydney GEO](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE263566) · [Sydney study and assay methods](https://doi.org/10.21228/M8N42X)

Both studies use a common denominator of 24,735 genes with unique Ensembl exon-union lengths and a common 19,046-gene predictor axis. The Sydney GEO sample description refers to normalized Voom expression. The deposited CSV used here has nonnegative integer entries and library totals in the tens of millions. The pipeline treats that file as count-like input and reports the length-scaled expression as a TPM proxy. The retained read mass ranges from 91.34% to 96.96% in Washington and 35.79% to 93.87% in Sydney. This cross-platform variation limits interpretation. The frozen encoder took 74.35 seconds on Metal for 44 profiles, with sparse graph operations on CPU.

The predictions and target coordinates were fingerprinted before downloading the Sydney measurements. Both predictor packets must pass verification before either assay is parsed. The positive-mode text REST endpoint returned an empty body. The official mwTab JSON returned the full positive assay, and its 2,000 abundance cells matched the official downloadable table exactly. The two apostrophe escapes in JSON feature names affected neither locked target list. The negative-mode mwTab text provided the full second assay. Empty values remained missing and numeric zeros were retained. [Positive-mode mwTab JSON](https://www.metabolomicsworkbench.org/rest/study/analysis_id/AN005082/mwtab/json?download=1) · [Positive-mode table](https://www.metabolomicsworkbench.org/data/study_textformat_view.php?STUDY_ID=ST003104&ANALYSIS_ID=AN005082&MODE=d) · [Negative-mode mwTab text](https://www.metabolomicsworkbench.org/rest/study/analysis_id/AN005083/mwtab/txt)

| Sydney assay | Donors | Targets / observed cells | Ridge ρ | Fusion Δρ vs Ridge | Fusion Δρ vs best fitting RNA control |
|---|---:|---:|---:|---:|---:|
| Positive, primary | 16 | 13 / 208 | 0.1514 | 0.0000 [0.0000, 0.0000] | +0.0133 [−0.0204, +0.0452] |
| Negative, secondary | 16 | 14 / 221 | 0.0652 | 0.0000 [0.0000, 0.0000] | −0.0065 [−0.0453, +0.0343] |

The selected frozen auxiliary weight was zero on both assays, yielding elementwise identical Ridge and fusion predictions. The fitting-selected RNA controls were rank for the positive assay and RBF for the negative assay. Both prespecified gain tests failed, and the primary comparison with the strongest RNA control exceeded the interval half-width of 0.02. All age-stratified intervals against the strongest RNA control crossed zero. Each stratum had eight donors and the negative assay retained 13 targets per stratum. The intervals reflect 2,000 paired Sydney donor resamples conditional on the Washington fits. This was external to supervised model fitting. Latest ARCHS4 metadata contained 13 of 16 Sydney GSM accessions. The published PreBULK accession map contained zero direct hits, and the exact training membership of the Latest checkpoint remains unverified. The original v1.2 fit and its held evaluation remain outstanding. [ARCHS4](https://archs4.org/download) · [PreBULK accession release](https://github.com/KangBoming/BulkFormer/issues/8)

Use the exact files in `configs/metabolic-cardiac-transfer.json`, the stable-ID Washington replay above, and the fixed Workbench Washington annotation as inputs. Save the official Sydney positive JSON and negative text at `$SYDNEY/AN005082.mwtab.json` and `$SYDNEY/AN005083.mwtab.txt` after forecasting. The score receipt retains the quantitative source fingerprints. Repeating the score from the same lock was byte-identical. In an independent Metal rerun, the largest absolute drift was 2.98 × 10⁻⁶ in a frozen-only forecast. Forecast ranks, selected settings and scores reproduced exactly. [Washington annotation](https://www.metabolomicsworkbench.org/rest/study/study_id/ST005210/metabolites) · [NCBI gene cross-references](https://ftp.ncbi.nlm.nih.gov/gene/DATA/GENE_INFO/Mammalia/Homo_sapiens.gene_info.gz)

```bash
spec=configs/metabolic-cardiac-transfer.json
PYTHONPATH="$BULKFORMER/src" python -m metacompass.metabolic_cardiac_transfer forecast \
  --fit-study "$HEART" --fit-replay "$OUT/cardiac-stable-replay" \
  --fit-annotations "$WASHINGTON_ANNOTATIONS" --query "$SYDNEY" \
  --weights "$BULKFORMER_LATEST" --spec-path "$spec" --device mps --out "$OUT/sydney-locked"
python -m metacompass.metabolic_cardiac_transfer score \
  --query "$SYDNEY" --lock "$OUT/sydney-locked" --spec-path "$spec" --out "$OUT/sydney-scored.json"
```

#### Original BulkFormer-147M checkpoint sensitivity

Commit `8613a23` records a retrospective checkpoint sensitivity after the Latest Sydney scores were available. The same Washington fitting rows and Sydney query rows, assay support, raw RNA axis, Ridge penalties and ranking rules were retained. The original paper release uses mean pooling over all 20,010 gene token outputs and retains the three upstream summary channels, producing 643 features. Both checkpoints received the same 19,046 observed genes. The random RNA projection used the corresponding embedding width. Ridge, rank and RBF predictions reproduced exactly across the two checkpoints. [Original model and readout](https://github.com/KangBoming/BulkFormer/blob/cec8b90587691341f44e9ac6b46ce18c82c60bcd/docs/original-paper.md) · [Published graph and gene inputs](https://zenodo.org/records/15744294)

| Sydney assay | Donors | Targets | Selected auxiliary weight | Paper model Δρ vs Ridge | Paper model Δρ vs best fitting RNA control |
|---|---:|---:|---:|---:|---:|
| Positive, primary | 16 | 13 | 0.25 | −0.0355 [−0.1017, +0.0330] | −0.0222 [−0.0955, +0.0486] |
| Negative, secondary | 16 | 14 | 0 | 0.0000 [0.0000, 0.0000] | −0.0065 [−0.0453, +0.0343] |

The two positive-mode intervals crossed zero and exceeded the planned precision threshold. The negative-mode fusion and Ridge gave identical predictions. The score was byte-identical on repeat. Metal processed 44 profiles in 65.19 seconds with the graph operation on CPU. Two matched RNA profiles had a largest CPU-to-Metal relative L2 difference of 1.51 × 10⁻⁶. The comparison used a different pretrained release with its own graph and readout, so it does not isolate the source of any difference in prediction.

The authors' 581,503-row PreBULK map has 580,315 training rows and 1,188 test rows. The Washington and Sydney GEO series, all 44 scored or fitting GSM IDs and their 88 linked BioSample or SRA experiment IDs had zero direct matches. The map does not resolve undocumented duplicate donors with other accessions or membership in the Latest checkpoint. The source includes the author's TCGA graph. No statement about graph-derived or indirect exposure follows from the accession audit. [Author PreBULK map](https://github.com/KangBoming/BulkFormer/issues/8)

Use the original 147M download as `$PAPER/BulkFormer-147M.pt`, plus the three hashed Zenodo files listed in `configs/metabolic-cardiac-transfer-paper.json`. The latter records the upstream code hashes. The upstream `utils` and `model` imports resolve from `$BULKFORMER` for this run. The original cross-study `$BULKFORMER_LATEST` folder still supplies the fixed RNA axis.

```bash
spec=configs/metabolic-cardiac-transfer-paper.json
PYTHONPATH="$BULKFORMER" python -m metacompass.metabolic_cardiac_transfer forecast \
  --fit-study "$HEART" --fit-replay "$OUT/cardiac-stable-replay" --fit-annotations "$WASHINGTON_ANNOTATIONS" \
  --query "$SYDNEY" --weights "$BULKFORMER_LATEST" --paper-release "$PAPER" \
  --spec-path "$spec" --device mps --out "$OUT/sydney-paper-locked"
python -m metacompass.metabolic_cardiac_transfer score --query "$SYDNEY" \
  --lock "$OUT/sydney-paper-locked" --spec-path "$spec" --out "$OUT/sydney-paper-scored.json"
python -m scripts.metabolic_cardiac_paper_audit --washington "$GEO_HEART_METADATA" --query "$SYDNEY" \
  --prebulk "$PREBULK_SAMPLE_MAP" --washington-spec configs/metabolic-heart-kernel.json \
  --query-spec "$spec" --out "$OUT/sydney-paper-prebulk.json"
```

#### Within-phenotype ranking diagnostic

The retrospective protocol in `07b9830` fixes both forecast locks and the source assays. No new fitting or target selection was performed. For each observed target, the covariance of pooled prediction and measurement ranks was decomposed into within-group and between-group terms using the registered age and sex labels. Each term retains the pooled Spearman denominator. Conditional Spearman is the correlation of the two sets of ranks after subtracting their respective group means. The conditional summary uses the same targets across all four columns of forecasts. [Sydney assay metadata and age groups](https://doi.org/10.21228/M8N42X) · [Sydney cohort description](https://doi.org/10.1111/acel.70219)

| Sydney assay and forecasts | Pooled ρ | Between age–sex groups | Within age–sex groups | Conditional ρ |
|---|---:|---:|---:|---:|
| Positive Ridge and Latest fusion | 0.1514 | 0.1393 | 0.0121 | 0.0127 |
| Positive strongest RNA control | 0.1380 | 0.1283 | 0.0097 | 0.0122 |
| Positive paper fusion | 0.1158 | 0.1111 | 0.0048 | −0.0016 |
| Negative Ridge and either fusion | 0.0652 | 0.0588 | 0.0063 | 0.0109 |
| Negative strongest RNA control | 0.0717 | 0.0608 | 0.0109 | 0.0228 |

All 13 positive and 14 negative targets remained eligible. The four age–sex strata contained 6, 4, 4 and 2 donors. For the positive Ridge diagnostic, 739,836 of 829,440 exact donor permutations were at least as extreme as the observed conditional correlation, giving two-sided p = 0.892. Each permutation moved whole forecast rows jointly across targets within strata with the same observation mask. The age-only Ridge conditional correlation was 0.0486 in the positive assay. The small age–sex cells and retrospective analysis constrain the individual-level interpretation of the pooled correlation. The decomposition describes the current cohort and does not identify a causal effect of age or sex. [Restricted permutation methodology](https://doi.org/10.1016/j.neuroimage.2014.01.060)

```bash
python -m scripts.metabolic_cardiac_phenotype_audit --query "$SYDNEY" \
  --latest "$OUT/sydney-locked" --paper "$OUT/sydney-paper-locked" \
  --spec-path configs/metabolic-cardiac-phenotype-audit.json --out "$OUT/sydney-phenotype-audit.json"
```

### CMUH cohort

The public CMUH hepatocellular carcinoma study links the GEO tumor and non-tumor TPM tables to Metabolomics Workbench lipidomics through the authors' specimen crosswalk and the GEO specimen records. The RNA and lipidomics metadata link 122 specimens from 67 donors. Fifty-five donors have both tissues. The RNA tables share 60,617 unique Ensembl genes, including 19,856 of the checkpoint's 19,973 genes. Metal inference produced a finite 768-dimensional vector for each specimen. The GEO and Workbench accessions were absent from the tracked v1.2 study ledger. Both GEO series were public before the verified checkpoint, so exposure through pretraining remains unresolved. Quantitative lipid outcomes and clinical records were held back. The ability to score shared lipid targets depends on assay identity and coverage after a matching policy and predictions are locked. [Author crosswalk](https://zenodo.org/records/22057859) · [Tumor RNA](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE242315) · [Non-tumor RNA](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE339353) · [Lipidomics](https://doi.org/10.21228/M8DS1X)

Use the Zenodo `sample_crosswalk_public.csv`, Workbench `ST005107/factors` as `workbench-factors.txt`, the GEO family SOFT files as `GSE242315.soft.gz` and `GSE339353.soft.gz`, and the corresponding GEO TPM tables as `tumor-tpm.tsv.gz` and `normal-tpm.tsv.gz`.

```bash
PYTHONPATH="$BULKFORMER/src" python -m scripts.metabolic_cmuh_audit \
  --inputs "$CMUH" --out "$OUT/cmuh-audit.json" --rna-out "$OUT/cmuh-rna.npz" \
  --weights "$BULKFORMER_LATEST" --frozen-out "$OUT/cmuh-frozen.npy" --device mps
```

The authors' original-paper PreBULK map contains 580,315 train and 1,188 test accessions. Neither CMUH GEO series nor any of its 146 RNA specimen accessions appears in that map. This screens the paper-era corpus for direct accession overlap. BulkFormer-Latest reports 711,826 training profiles in its separate configuration. Exclusion for that release and cross-accession aliases remains unresolved. [Author's original-paper accession map](https://github.com/KangBoming/BulkFormer/issues/8) · [BulkFormer paper](https://doi.org/10.1016/j.cels.2026.101657)

The current ARCHS4 metadata search contains 65 of the 71 CMUH tumor RNA accessions and 59 of the 75 adjacent-tissue accessions. It contains 101 of the 122 RNA specimens linked to lipidomics, spanning 64 of 67 donors. A range-read scan of all 1,133,451 sample accessions in the official November 6, 2026 ARCHS4 gene-level release verified the same 124 members. The audit queried the HDF5 accession dataset and left the expression dataset unread. Each GEO specimen was verified against its NCBI BioSample, SRA experiment and public sequencing run. Tumor runs were public by August 29, 2025 and adjacent-tissue runs by August 26, 2026. These samples were available in public source collections. The exact BulkFormer-Latest training membership and data cutoff remain unresolved. [ARCHS4 release](https://archs4.org/download) · [GEO tumor series](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE242315) · [GEO adjacent series](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE339353)

To reproduce the search audit, save the human series responses from `https://maayanlab.cloud/sigpy/meta/quicksearch?query=<GSE>&species=human` as `<GSE>.json` for `GSE242315`, `GSE339353`, the positive control `GSE30017`, and the negative control `GSE000000000`. Save the [ARCHS4 version listing](https://archs4.org/api/versionfile) as `versions.json`. Record the contents of the responses because the search index changes over time.

```bash
python -m scripts.metabolic_cmuh_archs4 --cmuh "$CMUH" --index "$ARCHS4_METADATA" \
  --sra "$NCBI_SRA_METADATA" --snapshot "$ARCHS4_SNAPSHOT_MEMBERSHIP" \
  --out "$OUT/cmuh-archs4-audit.json"
```

The optional NCBI input saves the SRA `efetch` XML batches for BioProjects `PRJNA1013091` and `PRJNA1498489` in files named `<PRJNA>-ncbi-sra-*.xml`. The optional ARCHS4 snapshot input records `source`, `n`, `dataset` and the set of candidate `accessions` found within `/meta/samples/geo_accession`. The official S3 object supports byte ranges. Read that metadata field in chunks through an HTTP-backed file object, intersect each chunk with the GEO accessions in the author crosswalk, and retain the matched accession set. [NCBI SRA](https://www.ncbi.nlm.nih.gov/sra) · [ARCHS4 data layout](https://github.com/MaayanLab/archs4-api)

### CMUH expression-only kernel geometry

Split the 67 donors into three folds of 23, 22 and 22 held donors. Fit gene selection and scaling in each corresponding fitting fold and form the Gram matrices on held RNA. Use the same raw, rank, RBF and 768-dimensional Gaussian projection controls as the matched replay. U-center the Gram matrices to remove self-similarity before computing normalized alignment. The residual is the squared Frobenius norm fraction after projecting the U-centered frozen kernel onto the span of the four RNA-control kernels in the same held fold. The fit of that projection is descriptive. It uses Gram entries and does not select prediction settings. [Centered kernel alignment methodology](https://proceedings.mlr.press/v97/kornblith19a.html)

| Held analysis | RNA | RNA rank | RNA RBF | RNA random projection | Frozen squared norm outside control span |
|---|---:|---:|---:|---:|---:|
| All 122 profiles | 0.789 | 0.640 | 0.775 | 0.817 | 16.0–37.2% |
| 59 tumor profiles | 0.793 | 0.559 | 0.750 | 0.811 | 15.4–41.2% |
| 63 adjacent profiles | 0.831 | 0.586 | 0.811 | 0.859 | 7.7–34.8% |
| 55 paired tumor-minus-adjacent contrasts | 0.777 | 0.610 | 0.639 | 0.799 | 19.7–46.4% |

Alignment values are unweighted means across the three held folds. Residuals are fold ranges. The difference of paired tissue representations is computed in kernel space, so it also applies to RBF. Frozen features share substantial sample-similarity structure with the projected RNA control. A residual component persists in the within-donor tissue contrasts. Outcome utility and pretraining independence remain open. [CMUH specimen linkage](https://zenodo.org/records/22057859)

```bash
python -m metacompass.metabolic_cmuh_geometry --rna "$OUT/cmuh-rna.npz" \
  --frozen "$OUT/cmuh-frozen.npy" --rna-audit "$OUT/cmuh-audit.json" \
  --mapping docs/metabolic-performance-results/published-benchmark/mapping.json \
  --protocol docs/metabolic-performance-results/published-benchmark/run-protocol.json \
  --out "$OUT/cmuh-kernel-geometry.json"
```

The Workbench feature-only response includes 2,324 distinct submitted names and 2,140 unique nonempty RefMet IDs. For 77 features the submitted shorthand uses an underscore and the RefMet name uses a slash. The PDC000741 supplement's ontology lists 919 source features. A literal name join to the CMUH RefMet names yields 56 one-to-one candidates across the source catalogs. The public v1.2 target audit classifies 256 evaluated PDC000741 lipid coordinates as unresolved for the project's stricter biological mapping. The published benchmark's coordinate map separately provides the original names and formulas for those coordinates. Its scope and checksum match the benchmark receipts, and its target order matches the target audit. [Workbench feature annotations](https://www.metabolomicsworkbench.org/rest/study/study_id/ST005107/metabolites) · [PDC000741 supplement](https://pdc.cancer.gov/pdc/study/PDC000741) · [Frozen target audit](../round2-followup/target-quality.json) · [Published coordinate map](../published-benchmark/mapping.tsv) · [LIPID MAPS notation standard](https://doi.org/10.1194/jlr.S120001025)

The frozen axis contains 11 name-and-formula coordinate matches, representing 10 distinct lipid names. Eight have an ion in the PDC source ontology that corroborates the original panel polarity. Three also share the CMUH paper's class-level reported ammonium adduct: `TG 58:6` at coordinate 727, `CE 18:1` at 771 and `TG 51:4` at 700, all in `PDC000741_Positive`. The other coordinates retain their polarity or adduct flags. The three shared-adduct candidates have agreement at sum composition. Assay comparability and measured outcome coverage are still needed for transfer scoring. CMUH RNA also covers all 19,062 genes of the published v1.2 axis, enabling the same input coordinates for raw RNA controls. [CMUH assay methods](https://doi.org/10.1186/s12929-025-01178-y) · [Workbench RefMet API](https://www.metabolomicsworkbench.org/tools/MWRestAPIv1.2.pdf)

```bash
python -m scripts.metabolic_cmuh_eligibility \
  --crosswalk "$CMUH/sample_crosswalk_public.csv" --sample-map "$PREBULK_MAP" \
  --annotations "$CMUH/workbench-metabolites.json" \
  --archive docs/metabolic-performance-results/round2/nested-bulkformer.json \
  --targets docs/metabolic-performance-results/round2-followup/target-quality.json \
  --pdc-ontology "$PDC741_LIPID_ONTOLOGY" \
  --mapping docs/metabolic-performance-results/published-benchmark/mapping.json \
  --protocol docs/metabolic-performance-results/published-benchmark/run-protocol.json \
  --refmet "$CMUH_REF_MET_DETAILS" --rna "$OUT/cmuh-rna.npz" \
  --out "$OUT/cmuh-eligibility.json"
```

The ontology is `Discovery_cohort/Metabolomics/lipidomics/lipid_ontologies.csv` from the PDC publication supplement `CPTAC_Melanoma_MultiOmics_Processed_Data_20260902.zip`. The RefMet details file is a JSON object keyed by the literal candidate names with each value returned by `/rest/refmet/name/<URL-encoded name>/all`. The audit records SHA-256 for each input. The PDC and CMUH quantitative tables stayed sealed. The Workbench record describes pmol units and lists its deposited lipidomics license as CC BY-NC-ND 4.0. [Workbench study metadata](https://www.metabolomicsworkbench.org/rest/study/study_id/ST005107/summary)

For a future CMUH evaluation of v1.2 lipid transfer, register an exact one-to-one mapping on the original fitted targets before accessing the lipid values. Require matching measured chemical resolution and compatible quantitative interpretation for each target. Preserve assay polarity where it distinguishes measurements. Shared class, precursor mass or sum composition across assays of different resolution is insufficient to establish the mapping. Lock the three model forecasts and their fingerprints on RNA alone. Use tumor profiles as the primary score to evaluate transport from the original tumor setting. Report adjacent tissue and exact within-donor tissue differences as separate sensitivities. Use the shared measured support, eight observed donors and paired donor bootstrap already used in the development protocol. The design margin for a practically meaningful improvement is +0.01 mean Spearman in each contrast against Ridge and the strongest matched RNA control. For a positive claim require both lower 95% bounds to exceed the margin and each interval half-width to be at most 0.02. These are design thresholds chosen before CMUH outcome access. Report estimates and intervals even when they are inconclusive.

The prediction command uses the original positive lipid panel and verifies the same-reported-adduct candidates against the fitted target list and native target axis. It decodes original fitting labels only. It selects weights and penalties on the full original fitting panel with the matched procedure and exports forecasts for the three candidates. The output directory records the exact RNA, embeddings, target mapping, source and prediction fingerprints. It includes both tissue groups and leaves external outcomes sealed. A test with simulated fitting data and the actual 122 CMUH RNA profiles reproduced the same prediction archive byte-for-byte and rejected a second write to the same path. Original fitting evidence is still required for a study prediction.

```bash
python -m metacompass.metabolic_cmuh_forecasts \
  --release "$V12_RELEASE" --scope "$V12_SCOPE" --fitting-frozen "$BULKFORMER_CACHE" \
  --archive docs/metabolic-performance-results/round2/nested-bulkformer.json \
  --eligibility "$OUT/cmuh-eligibility.json" --rna "$OUT/cmuh-rna.npz" \
  --query-frozen "$OUT/cmuh-frozen.npy" --query-audit "$OUT/cmuh-audit.json" \
  --out "$OUT/cmuh-prediction-lock"
```

The Workbench mwTab metadata confirms that the deposited matrix contains absolute pmol. A blank indicates a species that was below the provider's reporting threshold. The deposit leaves those cells empty. The published biological analysis used a separate missing-value imputation procedure. The official `Samples` row contains 168 unique columns and matches the author's `lipidomics_matrix_column` field exactly. The metadata audit stopped at the sample and factor rows of the data block and left measured values sealed. [Workbench mwTab deposit](https://www.metabolomicsworkbench.org/rest/study/study_id/ST005107/mwtab/txt) · [Author crosswalk](https://zenodo.org/records/22057859) · [Published CMUH analysis](https://doi.org/10.1186/s12929-025-01178-y)

Once the original v1.2 prediction lock exists, use the official Workbench mwTab text release to import the locked lipids. The importer verifies the archived scope, eligibility receipt, unchanged Workbench metadata and author crosswalk. It preserves blanks as unobserved and writes the measured pack and source receipt locally. A simulated run using the real metadata and specimen layout verified the import and scorer together. [Official mwTab source](https://www.metabolomicsworkbench.org/rest/study/study_id/ST005107/mwtab/txt)

```bash
python -m metacompass.metabolic_cmuh_workbench \
  --lock "$OUT/cmuh-prediction-lock" --eligibility "$OUT/cmuh-eligibility.json" \
  --crosswalk "$CMUH/sample_crosswalk_public.csv" --mwtab "$CMUH_PUBLISHED_MWTAB" \
  --out "$OUT/cmuh-measured"
```

The score command first verifies the locked prediction archive. It aligns the outcome pack by Workbench sample accessions and RefMet IDs and checks the import's lock fingerprint. Estimates use common observed support and 2,000 donor bootstrap draws. The primary analysis uses tumor tissue. The paired sensitivity compares tumor minus adjacent forecasts on the fitted log2 intensity scale to the log2 ratio of positive measured pmol values from both samples. The report retains per-target and aggregate effects, missing support, intervals and the pretraining-audit status. Candidate outcome scores remain conditional on the locked models and the sampled cohort. A simulated scoring run verified sample and target reordering, all three tissue analyses and a zero-effect archive.

```bash
python -m metacompass.metabolic_cmuh_score \
  --lock "$OUT/cmuh-prediction-lock" --outcomes "$OUT/cmuh-measured/measured.npz" \
  --outcome-source "$OUT/cmuh-measured/completed.json" --out "$OUT/cmuh-score.json"
```

The repository includes aggregate archives, code and synthetic data generation. Reproducing the original v1.2 comparison requires the project RNA and assay matrices, the scope and a verified frozen embedding cache. A manuscript data availability statement should identify source accessions, licenses and reviewer access terms. [Project data and run provenance](../round2/README.md)
