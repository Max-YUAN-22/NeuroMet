# Biological questions and validation ledger

Status: hypotheses and source screening, **not NeuroMet findings**. Freeze the exact endpoints and exclusion rules before any model comparison. The primary discovery cohort, [GSE152506](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE152506), has spatial RNA and plaque context but no metabolite measurements or explicit animal IDs in its GEO SOFT metadata.

## Prior art that sets the novelty bar

- [SpaTemGRN](https://doi.org/10.64898/2026.07.28.738702) reports an early C1qa–C4b statistical edge and later spatial C4b–Gfap / C4a–Hexa edges in the 56-gene panel. Its edges do not establish molecular binding, regulation or causality; one selected section per genotype/age gives exploratory within-section comparisons.
- [Complement perturbation experiments](https://pmc.ncbi.nlm.nih.gov/articles/PMC5094372/) support a role for C1q/C3/CR3 in early mouse synapse loss. That result does not show that the SpaTemGRN gene–gene edge drives a metabolic transition.
- A [2025 multimodal neurolipidomics study](https://www.nature.com/articles/s41467-025-65956-w) already combined lipid MSI from 5xFAD and APPNL-G-F mice with published spatial RNA, including the APPNL-G-F series used here. It reported HEXA/HEXB/CTSA and GM2/GM3 co-enrichment. Repeating that association is not a new result; its RNA and MSI came from different animal cohorts, so it is not a matched spot-level supervised dataset.
- [iMIST](https://pmc.ncbi.nlm.nih.gov/articles/PMC12871637/) reports co-registered RNA, pathology and lipid MSI in APP23×APOEε4 mouse sections. It describes plaque-associated PA/PC/PE remodeling and a plaque-sparse white-matter Ugt8a–GalCer pattern. These are strong biological comparators, not claims NeuroMet can rediscover as novel.
- PLD4 should **not** be inserted as the classical PC→PA phospholipase in a metabolic prior. [Biochemical work](https://www.nature.com/articles/s41590-018-0179-y) identifies PLD3/PLD4 as 5′ exonucleases with little classical PLD activity. A PLD4–lipid correlation may reflect endolysosomal/immune state rather than direct lipid conversion.

All genes named below occur in GEO's 46,455-gene filtered matrix. C1qa, C4b, C4a, Gfap, Hexa, Hexb, Ctsa, Apoe and Trem2 also occur in SpaTemGRN's 56-gene panel; Pld4, Ugt8a, Glb1, Asah1 and Abca1 require the full-gene matrix.

## Falsifiable biological programs

| Program | Specific prediction | Independent measurement and competing explanation | Result that would weaken it |
| --- | --- | --- | --- |
| Complement → lysosomal lipid handling near plaques | Within matched anatomical regions, an early complement-enriched neighborhood precedes or predicts a later HEXA/HEXB/CTSA-associated GM2/GM3 state, beyond plaque burden and cell-composition effects. Synaptic injury is a distinct downstream endpoint. | Quantified MSI GM2/GM3 with isomer/identity confidence; C1q/C4 protein deposition, microglial lysosome activity, synaptic proteins. Adjust for age, region, plaque distance, and animal; perturb complement or lysosomal pathway with measured lipid and synapse outcomes. | The association vanishes after region/cell adjustment, reverses across AD models, or lipid and synapse readouts fail under perturbation. Cross-sectional age ordering alone cannot prove temporal sequence. |
| Plaque-independent white-matter lipid vulnerability | Oligodendrocyte Ugt8a/myelin programs and measured GalCer/sulfatide species are altered in plaque-distant corpus callosum or fiber tracts, with an effect not explained by nearby plaque density. | Registered MSI in white matter, oligodendrocyte cell-state markers, myelin ultrastructure and conduction/axon measures. Analyze matched animals and age/region strata; compare to plaque-near gray matter. | The signal is explained by tissue composition, section effects, ion suppression, or plaque proximity, or fails in an independent cohort. |
| Spatial immunometabolic interaction as a generalizable model target | A model with explicit spatial/temporal biochemical structure improves **held-animal measured-metabolite** predictions over RNA Ridge, region/age-only and matched pathway-kernel controls, with calibrated uncertainty across AD models. | Matched RNA–MSI training data with animal IDs; locked held-animal/held-study tests; exact compound mapping and missingness accounting; ablate GRN, spatial and biochemical components separately. | Gains disappear against strong controls, are driven by leakage/region labels, or fail on a different AD model. No therapeutic claim follows from prediction alone. |

Each row is a research hypothesis. The first two are biologically motivated by published findings, so a paper needs a new, directly measured distinction or mechanism. Candidate genes are markers or perturbation choices pending validation, not drug targets.

## Public measurement source triage

| Source | What is available | Use decision |
| --- | --- | --- |
| [GSE152506](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE152506) / [SpaTemGRN](https://github.com/yibingjiang/SpaTemGRN) | Full-gene spatial RNA; selected 56-gene GRN panel with plaque/region metadata | Discovery context only. No measured metabolite labels or confirmed animal map. |
| [2025 neurolipidomics](https://www.nature.com/articles/s41467-025-65956-w), [MassIVE MSV000099585](https://www.omicsdi.org/dataset/massive/MSV000099585), [Illinois data](https://databank.illinois.edu/datasets/IDB-4907703) | Measured lipid MSI in 5xFAD and APPNL-G-F animals; published gene–lipid integration used independent RNA cohorts | Strong external region/compound validation candidate. Check processed feature table, animal metadata, chemistry and access before defining an endpoint. **Do not** pair individual GSE152506 spots to these different animals. |
| [iMIST](https://pmc.ncbi.nlm.nih.gov/articles/PMC12871637/) | Same-section RNA/MSI/plaque in APP23×APOEε4, including white matter | Highest-value matched validation candidate, but machine-readable per-spot matrices and animal counts/access still need confirmation. Published pathway results are prior art. |
| [Zenodo 16676234](https://zenodo.org/records/16676234) | 10/18-month GeoMx RNA (19,963 gene rows; 16/18 ROI columns) and ROI MALDI spectra (16/18 files). All five downloaded files matched the Zenodo MD5 checksums. Spectral m/z ranges were 3,525–5,525 and 3,517–5,517, respectively. | **Exclude from primary metabolite supervision**: released ROI spectra target high-mass amyloid peptide signals rather than the lipid/small-molecule endpoint. Retain as an orthogonal plaque-age/synaptic biology reference if ROI/animal IDs can be verified. |
| [SEA-AD](https://brain-map.org/consortia/sea-ad/our-data) | Human molecular and pathology data | Human transcriptional/pathology context; not metabolite validation without matched chemical measurements. |

## Study design required for a Nature Machine Intelligence submission

1. The method must solve a general learning problem, such as measured-metabolite prediction from partially paired spatial RNA/MSI with biochemical constraints and uncertainty under domain shift. Merely applying Meta-COMPASS to AD or adding SpaTemGRN edges is insufficient.
2. Separate training, tuning and locked tests by animal/donor and study. Any spatial alignment, batch correction, feature selection, pathway weighting, or GRN learning that uses test outcomes must be re-fit inside training folds. The 6-month GSE152506 expression anomaly is a predefined sensitivity analysis.
3. Show paired biological-unit uncertainty and compound-level coverage, not spot-count significance. Compare identical targets and splits against mean/region-only, RNA Ridge, GPR/pathway kernel, relevant spatial integration methods and ablated NeuroMet modules.
4. Validate the mechanism with lipid identity standards/MS/MS when feasible, cell-type localization, synapse or myelin function, and perturbation. Human tissue replication is needed for human AD claims.

Go/no-go: without accessible, biological-unit-resolved measured metabolomics, NeuroMet can produce an RNA/GRN resource but cannot establish an RNA-to-metabolite prediction method or therapeutic discovery claim. The target journal is an aspiration, not a result guarantee.
