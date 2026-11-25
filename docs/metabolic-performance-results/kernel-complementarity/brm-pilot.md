# Public brain metastasis pilot

Use the 74 CNS-metastasis specimens that match exactly between the authors’ discovery RNA counts and MetaboLights MTBLS13554. Use the two assay panels as released, preserve missing values, and exclude glioblastoma and quality-control samples. This is an exploratory within-cohort benchmark. [RNA counts](https://zenodo.org/records/17879312) · [MetaboLights release](https://ftp.ebi.ac.uk/pub/databases/metabolights/studies/public/MTBLS13554/)

Use log1p counts per million from the released RNA gene axis. Compare Raw RNA Ridge with trace-matched rank, RBF and same-width random projection mixtures. Select the strongest RNA-only mixture in the existing grouped inner folds. Report target mean Spearman on common observations and paired 95% bootstrap intervals. Use donor clusters when the publication metadata verifies them. Otherwise use unique specimen identifiers as the experimental unit and label the results accordingly. A frozen BulkFormer comparison requires a separately verified input mapping and checkpoint receipt.

The project’s existing protected cohorts are excluded. Inspected pilot labels make this cohort a development benchmark for later work on the same task. Assess independent transfer on an untouched cohort with verified donor linkage and pretraining exposure.

## Release audit

The public RNA matrix has 13,339 genes across 130 specimen columns. All 74 metastasis names match the assay sample metadata. The quantitative columns for those specimens contain no values in the first released annotation file. The second annotation file has no specimen columns. The public release links to mzML spectra. The pilot needs a verified quantitative matrix or a documented raw-spectrum quantification workflow. [MetaboLights files](https://ftp.ebi.ac.uk/pub/databases/metabolights/studies/public/MTBLS13554/)

Supplementary Data 1 confirms 74 distinct participants, with 41 specimens from SYSUCC and 33 from QMH. The released Figure 4 source workbook provides group-level metabolite summaries and sample-level PCA coordinates. The candidate needs matched sample-level metabolite quantities. [Publisher’s supplements](https://doi.org/10.1038/s41467-026-68748-y)

With `rdata==1.1.0` installed, audit the specimen and donor matches with `python docs/metabolic-performance-results/kernel-complementarity/audit_brm_inputs.py discovery.counts.rds s_MTBLS13554.txt --clinical paper-supplement.xlsx`.
