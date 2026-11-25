# Additional paired training data

The two releases add 291 donors to paired development. The four CAMP training studies contributed 300 donors and CCLE contributed 727, bringing the total to 1,318 before withholding any development study. A repeated donor contributes once to this count. Gene coverage uses the ordered 3,793-gene axis shared with RNA pretraining. Target coverage includes cohort-local features, which can supply training signal even when another assay cannot score them.

| Source | Published profiles reviewed | Joined training donors | RNA mapped to axis | Assay features used | Identities shared with the legacy registry |
|---|---:|---:|---:|---:|---:|
| FUSCC TNBC, Shanghai, frozen primary breast tumor | 330 tumor metabolomes, 448 tumor and normal RNA runs | 258 | 3,791 | 594 LC-MS/MS polar peaks | 227 |
| iPOP exercise, Stanford, pre-exercise PBMC and plasma | 176 plasma visits, 159 PBMC visits | 33 | 2,802 | 728 plasma LC-MS features | 69 |

## FUSCC

The polar assay workbook names each peak and specimen. Table S5 identifies 258 of 330 patients with both modalities. All 258 donor IDs also match one primary tumor RNA run in the ENA manifest, a column in the recount3 matrix and a tumor column in Table S1. The 149 adjacent normal tissues, normal RNA runs and patients lacking tumor expression do not enter the selected panel. The 29 published tumor runs with a `.rep` suffix belong to distinct donors in the run manifest. The program checks uniqueness before joining. A GENCODE v26 exonic-length correction converts gene-level integrated coverage to transcript-per-million equivalents, followed by `log2(1 + TPM)`. The primary paper and supplement are licensed under CC BY 4.0. The pipeline distributes the identifier bridges and retrieves the matrices from their original public archives. [Study and author supplement](https://doi.org/10.1038/s41422-022-00614-0) · [ENA SRP157974](https://www.ebi.ac.uk/ena/browser/view/SRP157974) · [recount3 raw file specification](https://rna.recount.bio/docs/raw-files.html)

Table S3 annotates all 594 polar features at the authors' B(i) or B(iii) MS2 identification levels. Of 227 cross-cohort matches, 208 align through Human-GEM identifiers and 19 through unique assay aliases. Colliding peaks and ambiguous biochemical assignments retain local peak IDs. Tables S2 and S4 also contain 1,944 annotated lipid peaks from the same patients. The v6 abundance experiment uses the polar assay. Additional lipid peaks would expand target coverage without adding patients. [Supplementary Tables S1–S5](https://pmc-oa-opendata.s3.amazonaws.com/PMC9061756.1/41422_2022_614_MOESM12_ESM.xlsx)

The released intensity table has zero missing and zero literal zero entries in the 258 selected tumor rows. During primary processing, the authors removed peaks missing in more than half of specimens, replaced missing readings with half the observed minimum, then applied total-ion-current normalization and QC-based LOESS. The original per-cell detection flags cannot be recovered from the final matrix by treating its smallest values as missing. V6 uses source-relative target ranks. [Author methods supplement](https://pmc-oa-opendata.s3.amazonaws.com/PMC9061756.1/41422_2022_614_MOESM1_ESM.pdf)

## iPOP

The public matrix has 159 same-visit RNA–metabolomics pairs across 33 open-release donors. Each donor contributes one baseline specimen to abundance training. The remaining 126 post-exercise pairs are repeated visits on the same donors. The authors’ exercise study identifies PBMC VST expression, untargeted plasma HILIC/RPLC LC-MS acquisition and 33 volunteers who consented to open data release. Plasma and tumor assays measure different biological compartments. Their raw intensities are ranked within each source. The reanalysis repository distributes these files at a pinned revision and includes an MIT software license. The manifest does not ascribe the repository software license to participant consent or to every third-party input. [Primary cohort and methods](https://doi.org/10.1016/j.cell.2020.04.043) · [Pinned public matrices and visit metadata](https://github.com/gmiaslab/TemporalMultiomicsDiabetes/tree/ba55996cb51a8bc4fbe9374633e9cb3223c6ea8c)

The source applied k-nearest-neighbor imputation to RNA and low-intensity random draws to missing untargeted metabolite measurements. The released baseline matrix has no NA or zero metabolite cells. Counts in the registry describe source-reported nonmissing values. Distinct, multi-peak and unresolved chemical identities stay assay-local. The matched RNA sample, visit suffix, donor, and baseline time are independently checked against the schedule. [Primary methods](https://doi.org/10.1016/j.cell.2020.04.043)

## Other sources screened

| Candidate | Compatibility and access | Training donors added |
|---|---|---:|
| FUSCC pan-subtype breast cancer, PRJCA017539 | The 773-patient paper references controlled human RNA and metabolomics archives. OMIX lists a 94-sample HR+/HER2− assay and a 330-sample Asian cohort, with provenance including OEP000155, the TNBC source above. The current public joins do not identify additional independent patient pairs. [Paper](https://doi.org/10.1038/s43018-024-00725-0) · [GSA-Human](https://ngdc.cncb.ac.cn/gsa-human/browse/HRA004845) · [OMIX](https://ngdc.cncb.ac.cn/omix/release/OMIX004302) | 0 |
| NAFLD, human liver RNA and serum metabolites | Downloaded the GSE135251 GEO sample matrix and the ST001964 factors and abundance release. There are 216 GEO sample titles and 41 distinct local Workbench sample identifiers. Their exact intersection is empty. Workbench sample IDs use a different numbering system and the exported subject field is blank. The current manifests require an author donor crosswalk for individual pairing. [GEO RNA](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE135251) · [Workbench study](https://www.metabolomicsworkbench.org/data/DRCCMetadata.php?StudyID=ST001964) | 0 |
| NCI-60 CORE | The 60 cell-line study measures consumption and release into growth medium. An extracellular exchange target needs its own assay head, cell-line alias audit versus CCLE and a dedicated evaluation endpoint. [Original study](https://doi.org/10.1126/science.1218595) | 0 |
| Repeated iPOP and FUSCC releases | The full iPOP observational RNA file has 881 rows under ordinary clinical visit IDs. The acquired paired exercise plasma matrix uses the study's exercise visit codes. Adding longitudinal RNA rows alone would give an inflated paired denominator. FUSCC derivative articles that reuse the 465-patient TNBC cohort need cross-release deduplication. [iPOP release](https://github.com/gmiaslab/TemporalMultiomicsDiabetes/tree/ba55996cb51a8bc4fbe9374633e9cb3223c6ea8c/data) · [Derivative FUSCC inventory](https://doi.org/10.1038/s41421-024-00715-7) | 0 |

## Reproduction and identity checks

Run the preparation command from the repository root after preparing the v5 Human-GEM and identity manifests. With a populated cache it runs offline. The download flag fetches missing inputs and preparation verifies SHA-256 for every required file.

```bash
python -m metacompass.v6_corpus --download
python -m metacompass.v6_corpus
```

The preparation command writes compact float32 training archives under `data/v6/processed`. Each JSON manifest binds the archive to the ordered RNA axis and source files. The accompanying sample manifests preserve all training donor-to-assay links. The per-target registries record source names, matching rule and number of nonmissing source values. The gene registry records observed row counts per gene for each added source. Input hashes for the two training archives reproduced byte-for-byte across independent local preparations.

Every new donor and its published sample/run aliases were checked against the existing RNA pretraining manifest, CCLE, UnitedMet and 15 CAMP study registries. No exact alias was shared. CAMP BRCA1 carries GSE37751 RNA and BRCA2 uses PMC4187326 RNA. Neither record cites the Shanghai SRP157974 cohort. The acquired blood donors and Shanghai breast tumors have study-specific identifiers and neither source belongs to GTEx. These checks cover publication origin and published aliases. They cannot detect the same person pseudonymized without a cross-study key.
