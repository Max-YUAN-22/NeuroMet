# NeuroMet

Spatial immunometabolic modeling and therapeutic target discovery in Alzheimer's disease.

**Status: exploratory spatial RNA analyses.** Validation against measured lipids and therapeutic testing are planned.

## Latest results

[Figure 1 (PDF)](docs/neuromet/figures/NeuroMet-Figure1.pdf) · [Figure caption](docs/neuromet/figures/NeuroMet-Figure1-caption.md) · [Analysis and reproducibility](docs/neuromet/cosmx-pilot.md) · [Derived results](docs/neuromet/results/cosmx/)

[![NeuroMet Figure 1 showing study design and public CosMx results](docs/neuromet/figures/NeuroMet-Figure1.png)](docs/neuromet/figures/NeuroMet-Figure1.pdf)

## Research question

How do plaque-associated glial and neuronal neighborhoods change their metabolic state across brain region and disease stage, and which measured changes identify testable intervention points?

The initial spatial transcriptomics dataset is [GSE152506](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE152506), as used in [SpaTemGRN](https://doi.org/10.64898/2026.07.28.738702). It contains mouse RNA measurements, **not spatial metabolomics**. RNA-derived metabolic states are hypotheses until checked against independently measured metabolites or lipids.

## Code and provenance

This repository preserves the tracked code and commit history imported from [Max-YUAN-22/Meta-COMPASS](https://github.com/Max-YUAN-22/Meta-COMPASS), `main` at `cc4a55552da6f5fb00d3d3f14eaa2a3bd6560d8a` (2026-11-27). The original README is archived at [METACOMPASS_README_AT_IMPORT.md](METACOMPASS_README_AT_IMPORT.md); earlier team provenance remains in [IMPORT-PROVENANCE.md](IMPORT-PROVENANCE.md). Existing cancer, cardiac, and course benchmark results are historical source-project evidence, not NeuroMet results. Source license and collaborator reuse terms require a recorded decision before public release.

Imported methods include RNA Ridge, GPR/Human-GEM components, RankNet, and DeepKernel variants. Their performance in AD brain tissue is untested. Large raw data, predictions, and weights are not included in Git.

## First research gates

1. Audit GSE152506 animal identity, ages, regions, coordinates, plaque annotations, and preprocessing. Reproduce SpaTemGRN's eight-slide selection and examine the full 20-slide series.
2. Find a compatible dataset with **measured** metabolites or lipids; document chemistry, spatial registration, biological replicates, and access terms.
3. Predefine animal/donor-level splits. Fit preprocessing, feature selection, and tuning inside training folds.
4. Benchmark raw RNA Ridge, GPR/pathway kernels, and adapted neural models on identical measured targets and held-out units.
5. Advance candidate mechanisms only after independent replication and perturbation with functional readouts.

See the [data inventory](docs/neuromet/data-inventory.md), [SpaTemGRN integration notes](docs/neuromet/spatemgrn-integration.md), [biology and validation ledger](docs/neuromet/biology-and-validation.md), [first cross-sectional stage analysis](docs/neuromet/gse152506-stage-pilot.md), and [research plan](docs/neuromet/research-plan.md). Reproducible scripts are [source audit](scripts/audit_gse152506.py) and [stage panel summary](scripts/summarize_stage_panel.py). For the imported source project's reproduction instructions, see [PROJECT-OVERVIEW.md](PROJECT-OVERVIEW.md) and [SUBMISSION_README.md](SUBMISSION_README.md).
