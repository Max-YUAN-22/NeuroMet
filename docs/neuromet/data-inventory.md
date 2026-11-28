# Data inventory and verification status

This is an input ledger, not a list of completed analyses. Store downloaded data outside Git and record accession, retrieval date, file checksum, assay, species, specimen identity, and use terms before processing.

| Resource | Verified content | Intended role | Unresolved checks |
| --- | --- | --- | --- |
| [GSE152506](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE152506) | AppNL-G-F and WT mouse spatial RNA, 20 sections across 3, 6, 12, 18 months. Verified raw matrix: 19,160 grid rows × 47,298 gene columns. Verified filtered logCPM: 10,327 tissue spots × 46,455 gene columns. | Full-gene spatial RNA and pathology context | Explicit animal IDs, coordinates/images and filtering/QC provenance; matrix numeric values/missingness are not yet audited |
| [SpaTemGRN](https://doi.org/10.64898/2026.07.28.738702) | At commit `596ff076`, processed input has eight sections, 3,995 tissue spots, 56 plaque-induced genes, with coordinates, region labels and plaque index. | Reproduce section selection and complement/glial patterns | Spatial correction implementation and possible held-out exposure |
| [GSE174321](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE174321) | Four 5xFAD/WT mouse spatial RNA sections at 3 and 7 months; SpaTemGRN used it as a batch-correction reference | Audit preprocessing dependency | Different AD model and age scheme; cannot be untouched external validation if used for correction |
| Measured metabolomics | **Not yet selected or verified** | Primary validation endpoint | Species, region, AD/control status, donor count, spatial resolution, compound identity, standards, registration, access |
| Independent human AD cohort | **Not yet selected or verified** | External biological replication | Donor metadata, pathology, region, sex/age, assay and rights |

## SpaTemGRN's selected GSE152506 sections

The preprint names these sections. Join age and animal IDs from primary metadata before splitting or modeling.

| Genotype | Section IDs |
| --- | --- |
| AppNL-G-F | `N02_D1`, `N07_C1`, `N06_D2`, `N04_E1` |
| WT | `B02_D1`, `B07_C2`, `B06_E1`, `B04_D1` |

With one representative section per genotype and age, spot-level contrasts are exploratory within-section summaries, not population-level inference. Animals, not spots, are biological replicates. GEO SOFT does not explicitly assign animal IDs to the sections; slide-name prefixes alone are insufficient proof of biological independence.

The [source registry](../../configs/neuromet/gse152506_sources.json) pins URLs, the SpaTemGRN commit, and checksums. The [audit script](../../scripts/audit_gse152506.py) verifies those files and the selected-spot joins. GEO matrices and SpaTemGRN reference files remain outside Git.
