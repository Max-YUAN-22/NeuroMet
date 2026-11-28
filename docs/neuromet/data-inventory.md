# Data inventory and verification status

This is an input ledger, not a list of completed analyses. Store downloaded data outside Git and record accession, retrieval date, file checksum, assay, species, specimen identity, and use terms before processing.

| Resource | Verified content | Intended role | Unresolved checks |
| --- | --- | --- | --- |
| [GSE152506](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE152506) | Mouse spatial RNA from AppNL-G-F and WT animals; 20 sections across 3, 6, 12, and 18 months; GEO lists raw and logCPM count tables | Spatial RNA and pathology context | Section-to-animal and age map, coordinates, images, plaque annotation, counts, QC |
| [SpaTemGRN](https://doi.org/10.64898/2026.07.28.738702) | One AD and one WT section per age (eight total), 56 plaque-induced genes; reports a global expression drop at 6 months and a spatially guided correction | Reproduce section selection and complement/glial patterns | Processed-data version; ensure correction does not expose held-out units |
| GSE174321 | Cited by SpaTemGRN as an external AD batch-correction reference | Audit preprocessing dependency | Study design, specimens, assay, suitability and independence |
| Measured metabolomics | **Not yet selected or verified** | Primary validation endpoint | Species, region, AD/control status, donor count, spatial resolution, compound identity, standards, registration, access |
| Independent human AD cohort | **Not yet selected or verified** | External biological replication | Donor metadata, pathology, region, sex/age, assay and rights |

## SpaTemGRN's selected GSE152506 sections

The preprint names these sections. Join age and animal IDs from primary metadata before splitting or modeling.

| Genotype | Section IDs |
| --- | --- |
| AppNL-G-F | `N02_D1`, `N07_C1`, `N06_D2`, `N04_E1` |
| WT | `B02_D1`, `B07_C2`, `B06_E1`, `B04_D1` |

With one representative section per genotype and age, spot-level contrasts are exploratory within-section summaries, not population-level inference. Animals, not spots, are biological replicates.
