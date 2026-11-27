# HSCI4012 · MetaCOMPASS benchmark submission

This submission evaluates models that predict measured metabolite and lipid ranks from RNA. It includes four final figures and the aggregate tables that generated them. The reproduction command uses synthetic test fixtures and aggregate tables.

## Reproduce the submission

From the repository root, run the following command with Python 3.12, Bash and `curl` available. The first run needs network access to public software repositories.

```bash
bash scripts/reproduce_submission.sh
```

The script creates a virtual environment in `.venv/submission-python312`, installs the pinned packages, and fetches three checksum-verified public UnitedMet source files for the synthetic regression tests. It runs the 292 core tests and the ten additional Metal/MPS tests when that device is available. It then verifies the six aggregate TSV checksums and regenerates all four figures as 300 DPI PNGs and vector PDFs with embedded fonts.

Validation on macOS ARM64 produced 292 passes with Metal unavailable and 302 passes with Metal enabled. The copy with only tracked inputs regenerated all eight image files byte for byte.

The tested Python version is **3.12.13**. Key pins include PyTorch **2.10.0**, torchvision **0.25.0**, torchaudio **2.10.0**, NumPy **2.5.2**, SciPy **1.18.0**, pandas **2.2.3**, scikit-learn **1.8.0**, Pyro **1.9.1**, Matplotlib **3.10.8**, Pillow **12.3.0**, pytest **9.2.0** and immuno-compass **2.5.3**. The submission package list is in [requirements-submission.txt](requirements-submission.txt). The bootstrap selects the PyTorch CPU wheel index on Linux. Set `PYTHON312` to the path of a Python 3.12 executable if it is installed under a different name.

## Files for review

| Location | Contents |
| --- | --- |
| [Final figures](artifacts/nextgen/final-figures/) | Four figures in PNG and PDF |
| [Figure tables](docs/nextgen-upgrade/final-tables/) | Locked aggregate TSVs and `SHA256SUMS` |
| [Plotting script](scripts/plot_nextgen_figures.py) | Deterministic rendering from the checked tables |
| [Experiment record](docs/nextgen-upgrade/PROGRESS.md) | Cohorts, model selection, paired estimates, controls and experiment receipts |
| [Models](metacompass/) and [regression tests](tests/) | Model implementations, split and scoring logic, synthetic fixtures and leakage checks |
| [Course benchmark](course_benchmark/) and [ProgramHub diagnostics](programhub_diagnosis/) | Historical benchmarks and their regression tests |

The v1.2, renal and CMUH inputs are byte copies of the final aggregate tables. The Sydney tables are aggregate exports from the locked scoring report. Its SHA-256 is `c955a2026de25ed42bcd74ab51fc954357916f7b3f9fbc939a6e2f6420fbfe58`. The plotting script checks that Sydney's within-group and between-group contributions sum to the pooled score.

## Interpreting the figures

1. **v1.2.** The primary comparison averages per-target Spearman correlations within each held-out donor fold. RankNet and DeepKernel v2 improve on ProgramHub Direct across the three reported endpoints. Their paired intervals against Ridge all cross zero.
2. **Renal and GAZE.** DeepKernel v2 has a positive point estimate against Ridge in eight of eight renal cohort–protocol comparisons. Four paired intervals are above zero. The GAZE common-target intervals for v2 cross zero.
3. **CMUH HCC.** The primary analysis evaluates tissue-specific ranking and two within-donor tumor–adjacent changes. In the joint-fit adjacent-tissue endpoint, AdaptiveMetaRidge gains 0.03876 over Ridge with a paired 95% interval of [0.01119, 0.06095]. DeepKernel v2 has the highest point estimate in both paired-change endpoints, with intervals crossing zero.
4. **Washington to Sydney.** Negative-ion RankNet gains 0.10211 over Ridge with a paired 95% interval of [0.02755, 0.16501]. The within-age–sex contributions for the two new models are 4.3–10.7 times their respective Ridge contributions. The primary positive-ion conditional tests use 829,440 exact permutations per model and yield P values of 0.494 and 0.517 for the new models.

The plotted confidence intervals are paired differences in Spearman correlation against Ridge using 2,000 donor-block bootstrap draws. The absolute score markers report point estimates. All figures use a shared teal, ochre and slate palette.

## Public data provenance

These sources document the original benchmarks. The reproduction command uses the checked-in aggregate tables as figure inputs.

| Benchmark | Public sources |
| --- | --- |
| v1.2 development corpus | [Corpus source and release ledger](docs/expanded-corpus-v12/README.md), [CAMP](https://zenodo.org/records/7874228), [DepMap](https://depmap.org/portal/), [NCI Proteomic Data Commons](https://pdc.cancer.gov/pdc/) |
| Renal cancer and GAZE | [UnitedMet data](https://zenodo.org/records/11286535), [UnitedMet public code](https://github.com/reznik-lab/UnitedMet/tree/a9a5a5c3d8980eab90843d47d3e7d32948e319fc), [GAZE reproducibility release](https://github.com/nrclaudio/gaze-reproducibility/releases/tag/v2026.11.11) |
| CMUH hepatocellular carcinoma | [Author specimen crosswalk](https://zenodo.org/records/22057859), [Tumor RNA GSE242315](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE242315), [Adjacent RNA GSE339353](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE339353), [Workbench ST005107 lipidomics](https://doi.org/10.21228/M8DS1X) |
| Washington to Sydney transfer | [Washington RNA GSE334029](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE334029), [Washington Workbench ST005210](https://www.metabolomicsworkbench.org/rest/study/study_id/ST005210/summary), [Sydney RNA GSE263566](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE263566), [Sydney Workbench ST003104](https://doi.org/10.21228/M8N42X) |
