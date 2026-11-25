# MetaCOMPASS v3 measured metabolite benchmark

The v3 research reset starts at PR #16 commit `3a9108a`. The first benchmark asks how accurately expression predicts measured metabolite ranks in an unseen study. Here the UnitedMet publication, its notebook, and the tumor-only inductive benchmark supply distinct evaluation settings.

## Verified input inventory

All eight public UnitedMet matrices passed the archived byte counts and MD5 checks. The pinned author mapping paired every row in all four studies. The primary set keeps 246 eligible tumor samples and excludes adjacent-normal specimens and documented non-clear-cell samples. CPTAC tissue labels are present and the release assigns those studies to ccRCC. CPTAC prefixes identify donors. RC18 and RC20 provide exact specimen IDs without a universal donor crosswalk. Exact accessible case/specimen namespaces and hashes of expression profiles on the common gene axis show zero cross-study overlaps. Unknown donor aliases remain a limitation. [UnitedMet source release](https://zenodo.org/records/11286535) · [Author mapping and implementation](https://github.com/reznik-lab/UnitedMet/tree/a9a5a5c3d8980eab90843d47d3e7d32948e319fc)

| Study | RNA and metabolite pairs | Primary tumors | Unambiguous RNA headers | Observed metabolite headers | Native assay missingness | Unique Human-GEM metabolite mappings |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CPTAC | 50 | 50 | 57,988 | 181 | 0.0% | 70 |
| CPTAC_val | 71 | 56 | 57,988 | 130 | 0.5% | 61 |
| RC18 | 144 | 89 | 22,937 | 783 | 18.4% | 128 |
| RC20 | 76 | 51 | 22,987 | 1,012 | 21.0% | 150 |

The conservative analysis retains 60,134 distinct RNA headers across the union and 20,787 common headers before train-only variance filtering. It retains 1,147 analyte names and 85 shared names across all studies. Duplicate gene symbols or metabolite headers are quarantined in the relevant source. The authors' loader uses a different duplicate and expression-filtering convention and retained 20,171 genes in the reproduced notebook. The historical paper reported 1,148 metabolite names and 86 present across all four studies.

| Extension | Actual cache verification | Preparation policy |
| --- | --- | --- |
| CAMP release 7874228 | 988 paired specimens across 15 studies, including 764 tumors and 224 normals. Exact metabolomics and RNA specimen IDs identify 220 specimens shared with UnitedMet RC18/RC20. | Matched each study's original `data` sheet and accompanying RNA matrix through the official crosswalk. The pre-imputed Excel sheets are excluded. TPM and processed microarray inputs are retained separately. 32 paired tutorial rows have a separate inventory. |
| CCLE and DepMap 24Q2 | 928 metabolomics rows and 1,517 RNA models. Exact model IDs and released metadata yield 911 pairs from 895 documented donors. 225 observed analytes and 19,193 observed genes remain. | Kept targeted LC–MS signal separate from tissue datasets. Used the uncorrected log2(TPM + 1) RNA file. A future split must group documented donors, including the 32 paired model rows with repeated donor IDs. |
| Human-GEM v2.1.1 | 12,748 reactions, 8,374 compartment-specific species, 2,870 annotated genes, 9 compartments and 54,325 nonzero signed stoichiometric entries. 7,746 reactions carry a GPR and 5,668 are marked reversible. | Parsed SBML-FBC GPR trees and cross-checked gene, reaction and species identifiers against release tables. Stable sparse axes retain coefficients, substrate/product direction, bounds and compartments. |

CAMP and CCLE were acquired and harmonized as candidate extensions. The scored primary benchmark is UnitedMet. CAMP's cross-source profiles require grouped identity exclusion and platform-specific processing before independent training. Compound annotations preserve supplied HMDB and KEGG IDs and validated Human-GEM ChEBI links. Matching accepts chemical identifiers or unique source-name matches, retaining unresolved and ambiguous features explicitly. InChI is retained where the source supplies it. InChIKey remains empty when no key was supplied. [CAMP release](https://zenodo.org/records/7874228) · [CAMP paper](https://doi.org/10.1038/s42255-023-00817-8) · [CCLE metabolomics](https://doi.org/10.1038/s41591-019-0404-8) · [DepMap 24Q2](https://doi.org/10.25452/figshare.plus.25880521.v1) · [Human-GEM](https://github.com/SysBioChalmers/Human-GEM/releases/tag/v2.1.1)

## Evaluation design

The primary lane uses four outer study holdouts. The three non-test studies rotate as inner validation studies, with the other two supplying each fit. Each method's single hyperparameter is selected on the equal-study average of development median Spearman. The method then refits on all three development studies. The hyperparameter lock and predictions are written before held metabolite labels enter scoring. RNA filtering, scaling and PCA use fitting rows only. The frozen legacy Foundation uses its archived normalization and weights, with a separate train-only readout. The ID audit found zero exact matches to 10,791 archived pretraining identifiers. Alias-level exposure is unresolved.

The fit targets are empirical within-study percentiles computed from measured fitting values. Native metabolite matrices remain separate. Missing outcomes never become regression targets. The comparable scoring panel requires at least eight total reference observations and three in each of at least two fitting studies. Held outcome pairs need at least eight measurements and nonconstant truth. A constant train-mean prediction receives zero rank skill. Spearman uses measured native held values and the corresponding predictions. The optional RMSE and MAE columns use unitless observed held percentiles for scoring. Native RMSE and MAE are blank because these relative assay signals lack a shared calibrated measurement scale.

The statistical baselines include train mean, one gene selected within each training fold, curated pathway averages with Ridge, expression Ridge, Elastic Net, XGBoost, an ordinary masked MLP and the archived frozen RNA Foundation with a Ridge head. Elastic Net, XGBoost and MLP use fitting-only RNA PCs. The same scoreable targets apply across primary methods. Per-study conditional uncertainty comes from 160 paired observed-row bootstrap resamples. Uncertainty across future studies requires additional independent cohorts. The result exports retain failed support rows, paired deltas, and the fraction of scoreable metabolites exceeding Ridge or train mean.

The second lane runs the authors' variational rank model with target RNA included and every target metabolite masked before joint training. It uses the same tumor specimens and support rules, 1,024 training-selected genes, rank 30 and 1,000 SVI steps. It is transductive. The original notebook lane uses the full 341-sample population, all common expression features, the author's TIC transformation and censor-aware rank score. The author holdout retains target-only compounds outside the scored set and includes target RNA in fitting. Original and strict transductive scores are reported separately from the inductive scores. [UnitedMet paper](https://doi.org/10.1038/s43018-025-00943-0)

## Measured benchmark results

Values are the median per-metabolite Spearman in each held study. The last column gives an equal-study average. Between-study differences in scoreable metabolites are reported explicitly.

| Inductive arm | CPTAC | CPTAC_val | RC18 | RC20 | Mean of study medians |
| --- | ---: | ---: | ---: | ---: | ---: |
| Scoreable metabolites | 120 | 100 | 114 | 117 | — |
| Train mean | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| Single expression gene | 0.111 | 0.165 | 0.100 | 0.166 | 0.135 |
| Pathway mean and Ridge | 0.131 | **0.270** | 0.158 | 0.180 | 0.184 |
| RNA Ridge | **0.186** | 0.251 | **0.190** | **0.248** | **0.219** |
| Elastic Net | 0.128 | 0.223 | 0.146 | 0.233 | 0.182 |
| XGBoost | 0.134 | 0.191 | 0.159 | 0.200 | 0.171 |
| MLP | 0.014 | 0.111 | 0.011 | 0.110 | 0.062 |
| Frozen v2 RNA Foundation and Ridge | 0.059 | 0.072 | 0.071 | 0.091 | 0.073 |

Across studies, 83.1% of Ridge analytes exceeded train mean. The pathway model exceeded Ridge for an average of 44.2% of scoreable analytes and had the highest median in CPTAC_val. Its paired median difference in that study had a 95% bootstrap interval of −0.076 to +0.100. Ridge is the strongest aggregate inductive anchor in this benchmark. The frozen v2 representation has lower performance on these targets. The new architecture will test whether training against matched biochemical routing improves representation quality.

In the separately reported strictly masked transductive lane, UnitedMet medians were 0.157, 0.183, 0.147 and 0.167, with mean 0.164. That run uses a different feature panel and budget from the publication. It estimates an RNA-transductive forecasting setting. [Full inductive per-metabolite results](metabolic-v3-results/inductive_per_metabolite.csv) · [Strict transductive per-metabolite results](metabolic-v3-results/transductive_per_metabolite.csv) · [Study intervals, errors and win rates](metabolic-v3-results/study_summary.csv) · [Inductive study plot](metabolic-v3-results/inductive_study_intervals.png)

## External author replication

The RC18 run executes the pinned author notebook's unweighted SVI, original loaders, masking, posterior and score functions with rank 30, seed 42 and 1,000 posterior draws. The full run completed 4,000 CPU steps in about 19 minutes. The README short schedule ran 100 steps. Separate scored feature masks and censoring are inherited from the upstream code. The original RC18 workflow retains 74 target-only compound columns during fitting, and 709 shared substances enter its benchmark. The strict transductive lane removes all target metabolite values from training.

| RC18 author setting | Positive and significant | Median per-metabolite Spearman |
| --- | ---: | ---: |
| Local 100-step run | 337 / 709 (47.53%) | 0.150 |
| Local 4,000-step notebook | 472 / 709 (66.57%) | 0.230 |
| Published Figure 2 | 472 / 709 (66.57%) | 0.243 |

The published median is computed from the 708 numeric RC18 Figure 2b source entries matched by exact name. The Spearman agreement of metabolite-level scores between the local 4,000-step run and the published entries was 0.191. The aggregate count reproduces exactly and individual scores differ. The release contains an author-supported single-run notebook. Reproducing the published repetition and weighting schedule in full remains separate work. Neither the publication's target-feature benchmark nor the target-RNA-only variant ranks alongside the inductive methods as a superiority result. [Published source workbook](https://media.springernature.com/original/springer-static/esm/art%3A10.1038%2Fs43018-025-00943-0/MediaObjects/43018_2025_943_MOESM3_ESM.xlsx) · [Local full author comparison](metabolic-v3-results/author_per_metabolite.csv) · [Matched metabolite plot](metabolic-v3-results/author_rc18_replication.png)

## Reproduction

Run from the repository root in Python 3.12. The tested versions are pinned in `requirements-locked.txt` and `requirements-v3.txt`. XGBoost on Apple Silicon requires an arm64 OpenMP runtime such as Homebrew's libomp. The original UnitedMet code runs on CPU. The ordinary MLP and frozen encoder were exercised on MPS with CPU fallback disabled. Use `--device cpu` for a CPU-only primary run.

```bash
python -m pip install -r requirements-locked.txt -r requirements-v3.txt
export PYTHONHASHSEED=0
export PYTORCH_ENABLE_MPS_FALLBACK=0

python -m scripts.metabolic_v3 download --include-extensions
python -m scripts.metabolic_v3 prepare
python -m scripts.metabolic_v3 audit_extensions

python -m metacompass.metabolite_benchmark --device mps \
  --output artifacts/metabolic-v3/inductive
python -m metacompass.metabolite_benchmark --device cpu --transductive --threads 2 \
  --output artifacts/metabolic-v3/transductive

python -m metacompass.unitedmet_reference --author data/v3/author/UnitedMet \
  --data data/v3/source/unitedmet --target RC18 --steps 100 \
  --output artifacts/metabolic-v3/author-RC18
python -m metacompass.unitedmet_reference --author data/v3/author/UnitedMet \
  --data data/v3/source/unitedmet --target RC18 --steps 4000 \
  --output artifacts/metabolic-v3/author-RC18-4000

python -m scripts.summarize_metabolic_v3 --output docs/metabolic-v3-results
python -m pytest -q
```

The default Foundation control uses the existing v2 checkpoint `artifacts/mac-training/stage-a-wide/metabolic_foundation.pt`. Pass `--checkpoint` for the same archived checkpoint stored elsewhere or `--without-foundation` to run the other seven methods. The legacy training command is in the Mac report. Preparation exports sample, gene, chemical and network registries, sparse stoichiometry and assay masks under `data/v3/processed`. Raw files, individual predictions and sample/split files stay in ignored directories. The PR exports the public gene, compound and graph axes. Result provenance contains the input license references and source digests via the fixed manifest, per-registry and split hashes, the frozen checkpoint hash, method choices and executable paths. The full suite passed 90 tests. [Source and license manifest](../configs/metabolic_v3_sources.json) · [Run and split provenance](metabolic-v3-results/provenance.json) · [Gene registry](metabolic-v3-results/gene_registry.csv.gz) · [Metabolite registry](metabolic-v3-results/metabolite_registry.json) · [Human-GEM axes](metabolic-v3-results/human_gem_axes.json.gz) · [Legacy checkpoint documentation](mac_training_report.md) · [v3 structure and next training protocol](metabolic_v3_architecture.md)
