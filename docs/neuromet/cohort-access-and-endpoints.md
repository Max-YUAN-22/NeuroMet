# Cohort access and validation endpoints

## Use the existing clinical access

| Cohort | Role in NeuroMet | First availability check |
| --- | --- | --- |
| ADNI | Develop a clinical prognosis model. Estimate the incremental value of baseline blood lipids on the subset with matched cognition and follow-up. | In IDA Study Data, locate visit dates, diagnosis, CDR Sum of Boxes (CDR-SB), baseline demographics/APOE and ADMC lipidomics tables including `ADMCLIPIDOMICSMEIKLELABLONG`. Count the intersection by phase and outcome horizon. [ADNI dictionary](https://adni.loni.usc.edu/data-samples/data-dictionary-search/?q=ID) |
| AIBL | Test transport of the clinical model and, if compatible lipids are available, of the lipid model. | Check clinical visits and CDR-SB in the authorized IDA subset. The published AIBL lipidomics release was available by request. Confirm plasma lipid data, analyte dictionary, study IDs, visit matching and access with AIBL if missing from the current grant. [IDA subset](https://data.aibl.org.au/adni/) · [AIBL collaboration](https://aibl.org.au/collaboration/) · [Published ADNI/AIBL lipidomics](https://www.nature.com/articles/s41467-020-19473-7) |
| SCAN/NACC | Test the shared clinical/derived imaging model in a multisite cohort. | Verify access to the NACC Uniform Data Set (UDS) and linked SCAN numeric summaries/QC. If missing, request the linked package through NACC Quick Access File. Review tracer, site and visit coverage and verify participant overlap before treating it as external. [SCAN](https://scan.naccdata.org/) · [NACC request](https://www.naccdata.org/data-front-door) |

Start with table-level phenotype and derived imaging data. Request raw scans only if a later analysis specifically requires image reprocessing. In the authorized environment, record counts of unique eligible participants, baseline windows, 24-month follow-up coverage, lipid overlap, and diagnoses. ADNI explicitly restricts transfer of participant data to third-party tools that cannot guarantee containment. Use the authorized research environment for any participant-level processing and share aggregate coverage or public dictionaries for implementation discussions. [ADNI DUA, Appendix A](https://adni.loni.usc.edu/wp-content/themes/adni_2023/documents/ADNI_Data_Use_Agreement.pdf)

## Apply for the human brain bridge

Prioritize **ROSMAP through AD Knowledge Portal/Synapse**. Request DLPFC brain metabolomics (Metabolon HD4, `syn26007830`; Biocrates p180, `syn26007829`), matched DLPFC RNA, assay and biospecimen metadata, clinical/pathology metadata and the specimen-to-donor key. Seek annual cognitive trajectories from the Rush RADC Sharing Hub if the necessary fields are absent from the Synapse release. Check the actual matched donor count and lipid coverage before choosing a compound panel. Human postmortem chemistry can test molecular mechanisms at the donor/region level and be related retrospectively to prior cognitive decline. Clinical prognosis uses measurements available at the prediction date. [AD Knowledge Portal access](https://help.adknowledgeportal.org/apd/access-data) · [Metabolon](https://www.synapse.org/Synapse:syn26007830) · [Biocrates](https://www.synapse.org/Synapse:syn26007829) · [ROSMAP integration study](https://pmc.ncbi.nlm.nih.gov/articles/PMC12485691/) · [Rush RADC](https://www.radc.rush.edu/)

## Obtain measured spatial chemistry

1. Use OpenFISH for a technical pilot. The [file audit](openfish-pair-audit.json) verifies RNA/MALDI row IDs and spatial coordinates for 16,169 5xFAD rows and 18,367 control rows. The two inspected pairs each have one sample label. Both RNA panels contain 99 genes and zero of NeuroMet's 19 stage panel genes. The released tables share 1,000 exact m/z labels, which require compound annotation for chemical interpretation. [OpenFISH paper](https://doi.org/10.1016/j.neuron.2026.09.007) · [Zenodo archive](https://zenodo.org/records/17659890)
2. Pursue iMIST processed per-spot RNA and MSI, section/animal IDs, plaque annotations and ion identification evidence. Ask how many independent animals have both modalities per age and genotype and request the spot join and assay/QC notes. The reported APP23×APOEε4 model offers a different AD model and the brain regions of interest. Availability and replication of the matched matrices remain to be confirmed. [iMIST preprint](https://doi.org/10.64898/2026.01.23.701345)
3. Use the published 5xFAD/AppNL-G-F neurolipidomics for corroboration of measured lipids at the region/compound level. Its RNA and MSI were collected from different cohorts. Aligning brain regions supports a population comparison. Spot prediction requires RNA and MSI measurements linked at the specimen and spatial level. [Multimodal neurolipidomics](https://www.nature.com/articles/s41467-025-65956-w)

To reproduce the OpenFISH check, extract the four `9AA_20_6` transferFISH and transferMALDI files named in the report from `processed.zip` into one directory. Install NumPy and h5py in the analysis environment, then run:

```bash
python3 scripts/audit_openfish_pairs.py --source-dir /path/to/openfish --output /path/to/audit.json
```

## Define the prognosis estimand before modeling

- First candidate: among participants with MCI at baseline, predict CDR-SB at 24 months conditional on baseline CDR-SB and clinical covariates. Define the visit window and rule for missing follow-up after inspecting authorized coverage summaries and before evaluating external outcomes. Consider an incident dementia endpoint if event counts and labels support it.
- Lock an ADNI participant split and reserve compatible AIBL and linked SCAN/NACC data for external evaluation. Fit and compare a clinical baseline and clinical-plus-lipids on the same held-out participants. Report error, calibration and coverage. SCAN can test the shared clinical/imaging model using its available modalities. Use repeated lipid measures only before the prediction cutoff or at a separately defined later landmark.
- The literature already tested circulating lipids and incident AD in ADNI and AIBL. A NeuroMet contribution would test a chemically matched, brain-informed panel selected independently of clinical outcomes and compare it with a data-driven lipid panel under identical splits. Serum and plasma measurement differences, lipid identities and covariate overlap need verification. [Huynh et al.](https://www.nature.com/articles/s41467-020-19473-7)
