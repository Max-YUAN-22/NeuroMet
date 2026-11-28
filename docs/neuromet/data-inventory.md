# Data inventory and verification status

This is an input ledger, not a list of completed analyses. Store downloaded data outside Git and record accession, retrieval date, file checksum, assay, species, specimen identity, and use terms before processing.

| Resource | Verified content | Intended role | Unresolved checks |
| --- | --- | --- | --- |
| [GSE152506](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE152506) | AppNL-G-F and WT mouse spatial RNA, 20 sections across 3, 6, 12, 18 months from 12 mice in the [original study](https://doi.org/10.1016/j.cell.2020.06.038). Verified raw matrix: 19,160 grid rows × 47,298 gene columns. Verified filtered logCPM: 10,327 tissue spots × 46,455 gene columns. | Full-gene spatial RNA and pathology context | Verify 12 slide-name-prefix groups against original Table S1 animal IDs, coordinates/images and filtering/QC provenance; matrix-wide numeric values/missingness are not yet audited |
| [SpaTemGRN](https://doi.org/10.64898/2026.07.28.738702) | At commit `596ff076`, processed input has eight sections, 3,995 tissue spots, 56 plaque-induced genes, with coordinates, region labels and plaque index. | Reproduce section selection and complement/glial patterns | Spatial correction implementation and possible held-out exposure |
| [GSE174321](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE174321) | Four 5xFAD/WT mouse spatial RNA sections at 3 and 7 months; SpaTemGRN used it as a batch-correction reference | Audit preprocessing dependency | Different AD model and age scheme; cannot be untouched external validation if used for correction |
| [GSE233208](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE233208) | [Metadata audit](gse233208-metadata-audit.json) found 80 unique mouse sample IDs across six public sheets and 97 Mouse_Visium GEO records. At 12M, two sample sheets label mice `5X?`. | Independent mouse RNA stage replication | Confirm the two 12M labels with the published table or authors, join the processed expression object by sample ID and harmonize regions. The published cohort includes human spatial RNA with a [metadata correction notice](https://github.com/swaruplabUCI/DSAD_Spatial_Miyoshi_Morabito_2024). |
| [GSE168137](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE168137) | 5xFAD and WT cortex and hippocampus bulk RNA at 4, 8, 12 and 18 months. After excluding two conflicting genotype IDs, 188 tissue profiles from 94 paired groups entered the [RNA pilot](plaque-region-and-bulk-rna-pilot.md). | Independent cross-model check of RNA direction | Spatial localization and measured lipid validation require additional paired assays. |
| [GSE263791](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE263791) / [GSE263789](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE263789) | Public CosMx plaque-stained sections and Stereo-seq from the same independent AppNL-G-F study | Cross-platform and plaque-neighborhood RNA replication | Confirm animal/field map, region coverage, panel overlap and plaque registration |
| [GSE318590](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE318590) | Public early-stage AppNL-G-F/WT posterior-cortex CosMx, with 16 mouse IDs in eight capture records | Early-stage spatial and cell-type RNA replication | Confirm the field-to-mouse and pathology links in the processed object |
| Measured metabolomics | Public mouse spatial MSI, sorted brain-cell measurements and human bulk tissue chemistry nominated in the [validation ledger](public-data-validation.md). OpenFISH pairing is already audited. | Orthogonal measured chemistry and a technical paired benchmark | Independent spatial RNA/MSI pair coverage, compound IDs, sample linkage and applied access terms |
| Independent human AD cohorts | Public GSE233208 human spatial RNA, GSE269906 prefrontal Stereo-seq and SEA-AD processed cell-resolved RNA with pathology and donor metadata | Donor-level external biological replication | Corrected annotations, brain regions, ortholog and donor-level joins |

## SpaTemGRN's selected GSE152506 sections

The preprint names these sections. Join age and animal IDs from primary metadata before splitting or modeling.

| Genotype | Section IDs |
| --- | --- |
| AppNL-G-F | `N02_D1`, `N07_C1`, `N06_D2`, `N04_E1` |
| WT | `B02_D1`, `B07_C2`, `B06_E1`, `B04_D1` |

With one representative section per genotype and age in SpaTemGRN, spot-level contrasts are exploratory within-section summaries, not population-level inference. The full GEO dataset has two mice per genotype at 3M and 18M, and one at 6M and 12M. Animals, not sections or spots, are biological replicates. GEO SOFT does not explicitly assign animal IDs to the sections; the 12 slide-name-prefix groups match the published design, but the exact map requires Table S1 confirmation.

The [source registry](../../configs/neuromet/gse152506_sources.json) pins URLs, the SpaTemGRN commit, and checksums. The [audit script](../../scripts/audit_gse152506.py) verifies those files and the selected-spot joins. GEO matrices and SpaTemGRN reference files remain outside Git.

See the [public-data validation plan](public-data-validation.md) for the analysis order and the [access plan](cohort-access-and-endpoints.md) for existing clinical access and conditional requests.

### Reproduce the GSE233208 metadata audit

Download the seven files listed in the [audit output](gse233208-metadata-audit.json) to one directory, then run:

```bash
python3 scripts/audit_gse233208_metadata.py --source-dir /path/to/metadata --output /path/to/audit.json
```

The processed mouse object can be joined next by its `SAMPLE` field, following the [authors' assembly code](https://github.com/swaruplabUCI/DSAD_Spatial_Miyoshi_Morabito_2024/blob/5775f130506d80917461fb27226f44130e2ba783/spatial/clustering/mouse_create_seurat.Rmd). Keep both ambiguous labels explicit until their genotypes are resolved and report their exclusion in any fit using the current sample sheets.
