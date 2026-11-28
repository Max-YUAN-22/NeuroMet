# NeuroMet research plan — preparation version

## Question and claim boundary

Test whether plaque-associated, region-specific glial metabolic programs in Alzheimer's disease are supported by measured metabolite/lipid changes and relate to neuronal or synaptic injury. This is a hypothesis, not a finding. GSE152506 supplies RNA and spatial/pathology context; it does not measure metabolite abundance, flux, cell-specific uptake, or drug response.

## Phase 0: source and data audit

- Preserve the Max-YUAN-22/Meta-COMPASS `main` snapshot, history, and team provenance. Record collaborator reuse terms and third-party data/code licenses before public release.
- Catalog GSE152506 section, animal, age, genotype, sex, region, coordinate, and plaque fields. Reproduce SpaTemGRN's eight selected sections, then assess the full 20. Investigate its reported 6-month expression anomaly using raw counts before adopting a correction.
- Select measured metabolomics with documented compound identities, compatible brain tissue, biological replicates, assay coverage, missingness, and access rights. Bulk tissue can validate region/donor-level signals, not spot-level abundance.
- Follow the [public-data validation plan](public-data-validation.md) for independent mouse RNA and plaque validation, human RNA replication, and measured chemistry at the available resolution. Use new controlled-access requests only for a defined endpoint that requires otherwise unavailable linked fields.

## Phase 1: evaluation

- Define discovery, model-selection, and locked external sets by **animal/donor**. Keep all sections from one specimen together. Avoid label and pretraining exposure across folds. If an age/genotype cell has one animal, report descriptive maps only.
- Initial endpoints: transfer of prespecified RNA contrasts and orthogonal checks of identified lipids at their measured resolution. The supervised prediction endpoint requires aligned RNA and chemistry from independent animals or donors. Report target coverage, per-compound and per-unit metrics, paired biological-unit uncertainty, and multiple-testing control. Freeze mapping and comparisons before external scoring.
- Controls: training-fold mean, raw RNA Ridge, matched-size local RNA kernel, GPR/Human-GEM pathway kernel, and relevant region/age-only or shuffled-prior controls. Adapt RankNet/DeepKernel only if chemistry and sample size justify them. Use identical targets, folds, input exposure, and fit budgets.
- Do not interpret inferred metabolic scores as measured concentration or flux.

## Phase 2: biological validation

- Predefine candidate pathways such as lipid handling, lysosomal metabolism, oxidative stress, and complement-linked glial response. Separate RNA markers, enzyme activity, measured compounds, and causal evidence.
- Test plaque and neuronal/synaptic associations while accounting for region, animal/donor, age, sex when available, and cell composition. Replicate direction in independent human tissue before a human AD claim.
- Rank intervention candidates by measured metabolite support, biochemical plausibility, cell localization, human replication, perturbation availability, and safety. Require perturbation plus metabolite and functional readouts before calling a target therapeutic.

## Time, progression, and prognosis: distinct endpoints

- **Now: cross-sectional stage analysis.** GSE152506 samples different mouse brains at 3, 6, 12 and 18 months. Its 20 sections represent 12 mice according to the [original study](https://doi.org/10.1016/j.cell.2020.06.038): two mice per genotype at 3M/18M, one at 6M/12M. It can describe age-associated spatial programs, with all sections from an inferred animal grouped together. It cannot observe an individual spot or animal evolve over time, and age is not itself a clinical prognosis label. The 6M/12M comparisons have no biological replication within genotype; even 3M/18M have only two mice per genotype. [GSE233208](https://pmc.ncbi.nlm.nih.gov/articles/PMC11631771/) offers a larger, independent 5xFAD age series for RNA program replication, subject to its own animal/region audit; it is still cross-sectional and has no direct metabolite labels.
- **Next: prospective biological prediction.** In a cohort with multiple animals per stage and measured outcomes, freeze an early-stage RNA/metabolite signature and predict later group-level pathology, synaptic/myelin function or cognitive performance in independently followed animals. If animals are sacrificed for brain assays, follow-up observations must come from a separate longitudinal cohort or nonterminal repeated measures; do not pretend serial sections from different mice are repeated measures of one mouse.
- **Later: patient prognosis.** A human longitudinal dataset with baseline biomarkers and later cognitive/clinical outcomes is required to claim prognosis. [ADNI's data dictionary](https://adni.loni.usc.edu/data-samples/data-dictionary-search/?q=ID) lists a longitudinal lipidomics matrix (`ADMCLIPIDOMICSMEIKLELABLONG`), making it a concrete *peripheral* metabolomics candidate. Its blood lipids are not direct measures of brain spatial metabolism; the cross-tissue bridge must be independently justified. [Access requires an application](https://adni.loni.usc.edu/data-samples/adni-data/), and the [data-use agreement](https://adni.loni.usc.edu/wp-content/themes/adni_2023/documents/ADNI_Data_Use_Agreement.pdf) restricts use of AI tools and redistribution of participant-level data. Do not ingest ADNI participant data into this workflow without an approved, compliant setup. Without matched human chemistry and outcome data, report only external association, not individual risk prediction.
- Evaluate stage reconstruction separately from forward prediction. For genuine prognosis, define baseline time, horizon, event/continuous outcome, censoring, patient-level split, calibration and external validation before fitting. Compare to age, APOE, pathology and established biomarker baselines; never use post-baseline information as an input.

## Go/no-go gates

1. **Metadata:** trustworthy animal/donor and section map; otherwise GSE152506 is descriptive only.
2. **Measurement:** suitable measured metabolomics; otherwise no abundance-prediction claim from RNA alone.
3. **Model:** locked common-support comparison against Ridge and GPR. Keep complexity only for robust biological-unit improvement.
4. **Mechanism:** independent human evidence and perturbation/functional validation before therapeutic claims.

Sources: [SpaTemGRN preprint](https://doi.org/10.64898/2026.07.28.738702), [GSE152506 GEO](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE152506), [imported source snapshot](https://github.com/Max-YUAN-22/Meta-COMPASS/tree/cc4a55552da6f5fb00d3d3f14eaa2a3bd6560d8a), and [team provenance](../../IMPORT-PROVENANCE.md).
