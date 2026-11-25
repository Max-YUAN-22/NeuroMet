# Pathway-masked transcriptome pretraining

GTEx v8 provides versioned, sample-level TPM and tissue metadata on the same public bucket. The pipeline joins the GCT header to the attributes table, excludes cultured cells, and retains one profile per donor and tissue. Among duplicates it prefers the highest RNA integrity number and then the lexicographically first specimen ID. All tissues of one donor travel together. A deterministic subject hash assigns approximately 10% of GTEx donors to RNA validation. The original TCGA/CPTAC split preserves its study exclusions. The GTEx identifier check covers CAMP, CCLE, UnitedMet and inherited RNA manifests. Anonymous donor aliases cannot be adjudicated from accession strings. Human-GEM v2.1.1 supplies publicly distributed gene–reaction rules and subsystem membership. [GTEx data portal](https://gtexportal.org/home/downloads/adult-gtex/bulk_tissue_expression) · [GTEx Consortium, 2020](https://doi.org/10.1126/science.aaz1776) · [Human-GEM](https://github.com/SysBioChalmers/Human-GEM/releases/tag/v2.1.1)

The derived data stay in the local ignored data directory. The manifest records the source and derived SHA-256 digests. Download only the public expression/attribute objects. Controlled individual-level genotypes and sequencing reads are separate GTEx resources. GTEx requested acknowledgment and source terms apply to reused data. [GTEx documentation](https://gtexportal.org/home/documentationPage)

The 3,793-gene vocabulary matches the supervised RNA input. GTEx Ensembl IDs are version-stripped and duplicate mappings are excluded. TCGA/CPTAC and GTEx linear TPM first undergo log2(TPM + 1). The encoder receives the same per-sample median/MAD transform as the downstream pretrained branch. The transform retains distances between measured genes, clips extremes, and supplies a separate mask for unobserved values. It can run on an individual query. The gene-wise train-set mean is a validation comparator.

Each training profile loses one randomly drawn Human-GEM subsystem and 30% of observed genes chosen independently. A learned missing value for each gene represents every withheld or unobserved value in the encoder. A dense stem and residual block output a 256-dimensional embedding. The decoder predicts observed expression in withheld genes. Random-gene and subsystem smooth-L1 losses receive equal weight. Subsystems contain 5–500 measured-vocabulary genes and exact duplicates are collapsed. GPR union supplies subsystem membership, without making a claim about measured reaction activity. Downstream abundance prediction assesses transfer.

Complete shuffled passes cover every fitting specimen. Model selection uses equal weight for fixed-mask reconstruction loss in held GTEx donors and the inherited held studies. Each epoch saves an atomic optimizer/scheduler/model/sampler checkpoint. An interruption replays the incomplete epoch on resume. GPU kernels may vary slightly across PyTorch versions or devices.

## Reproduce

Run from the repository root with the pinned project Python environment and the inherited audited corpus in `artifacts/metabolic-v3-training/corpus`.

```bash
bash scripts/v6_pretrain_download.sh
python -m metacompass.v6_pretrain_corpus
python -m metacompass.v6_pretrain --device mps
# Continue an interrupted run with exactly the same configuration and prepared corpus.
python -m metacompass.v6_pretrain --device mps --resume
```

`pretrain_corpus.json` gives coverage, tissue counts, source identities and preparation digests. `pretrain_curve.csv` records both held-source losses and full-pass coverage per epoch. The validation-selected encoder loads with `load_encoder(path, axis)` in `metacompass.v6_pretrain`. `pretrain_run.json` records the optimizer resume file digest, the encoder digest, and process memory. The local training directory contains the full optimizer checkpoint.

The prepared input directory is about 463 MiB. Synchronize the directory as a unit when changing machines. The loader verifies every prepared file against the corpus manifest before optimization. For Linux use the same project environment with a CUDA build of PyTorch, retain the same seed and config, and pass `--device cuda` inside the allocated job. The wide run command is below. The local MPS experiments required no cluster submission.

```bash
python -m metacompass.v6_pretrain --device mps \
  --config configs/metabolic_v6_pretrain_wide.json \
  --output artifacts/metabolic-v6/pretraining-wide
```

The GTEx GCT contains 17,382 assayed specimens from 948 donors. After excluding 678 cultured samples, 16,704 primary tissue profiles remain across 52 named tissues. The split contributes 14,784 fitting profiles from 841 donors and 1,920 validation profiles from 107 donors. Of the fixed 3,793 input genes, 3,784 have one GTEx expression row and two have duplicated version-stripped identifiers. The combined fitting set contains 23,018 profiles from 9,075 donors. Each 32-epoch run sees 736,576 profile instances, takes 2,880 optimizer steps and uses the same fitting and validation masks protocol. Distinct GTEx tissues from the same donor count as separate profiles, so increasing the profile count does not add an equal number of donors.

We chose GTEx public TPM because its donor and tissue IDs support a direct isolation audit. recount3 also indexes GTEx and TCGA alongside SRA, so adding its sample count to this corpus would count known sources twice. Registry matching across independent SRA submissions requires resolving accession and donor aliases before using those profiles. Public single-cell weights such as Geneformer use single-cell tokenization and rank embeddings. Their transfer to bulk expression and to the measured analyte panel remains untested here. [recount3](https://doi.org/10.1186/s13059-021-02533-6) · [Geneformer](https://doi.org/10.1038/s41586-023-06139-9)

## Local training and transfer

| Denoiser parameters | Reusable encoder parameters | Embedding width | Held TCGA/CPTAC loss | Held GTEx loss | Equal-domain loss | Time in 32 epoch loops |
|---:|---:|---:|---:|---:|---:|---:|
| Fitting gene mean | — | — | 0.09988 | 0.10076 | 0.10032 | — |
| 6,625,442 | 3,511,249 | 256 | 0.03012 | 0.01156 | 0.02084 | 64 s |
| 22,218,914 | 12,294,097 | 512 | 0.02925 | 0.01088 | 0.02006 | 155 s |

Both runs selected epoch 32 by held RNA loss. Per-epoch times include forward and backward passes and held validation. Checkpoint I/O falls outside this timer. The wide model used 965 MB of process peak RSS and at most 1.12 GB of Metal driver allocation sampled at epoch boundaries. These separately sampled values have overlapping unified memory and should be interpreted individually.

The frozen-encoder transfer probe fits an analyte-specific linear ridge regression in each contributing source and averages forecasts from sources which measured that analyte. Each source fits its feature centering and scaling using its own fitting donors. On the final expanded paired corpus, the four development study medians average **0.05314** for the 512-dimensional pretrained encoder and **0.03399** for its matching seeded initialization at regularization 8. On the mapped panel these are 0.06690 and 0.03625. The 256-dimensional pair gives 0.04384 and 0.03398. All evaluated penalties, all study scores, and per-target results are in `probe/`. These results combine a pretrained representation with supervised linear readouts. The initial 256-dimensional development screen with 33 additional iPOP donors and before FUSCC integration gave 0.03445 and 0.03723, respectively. The change in training corpus affects the result.

The ancillary functional task evaluates within-person response to exercise. Frozen bulk RNA encoders map PBMC expression at baseline and after exercise to embeddings. A linear probe uses the difference to predict the measured plasma log2 fold change of 728 assay features. The raw RNA comparator uses the same normalized inputs. Training-only centering by time and scoring separately among donors at 2, 15, 30 and 60 minutes remove a shared time trend. Thirty-three exercise donors contribute 126 paired differences. All visits of each donor fall in the same fold. This task uses RNA-only pretraining and its own probe fitted exclusively to the other exercise donors. It uses the author's processed assay matrices, whose upstream normalization and imputation were performed before this cross-validation. This makes the exercise results exploratory.

| Input to exercise probe | Mean of 16 within-time, held-donor fold medians |
|---|---:|
| Direct RNA | 0.02842 |
| Initialized width 256 | 0.02619 |
| Pretrained width 256 | 0.00945 |
| Initialized width 512 | 0.09561 |
| Pretrained width 512 | 0.00819 |

At width 512 the paired pretrained-minus-initialized difference is −0.0874, with a 95% within-fold donor bootstrap interval of [−0.1800, −0.0152] across 300 resamples. Against direct RNA the pretrained interval is [−0.0944, 0.0229]. Small folds and one random initialization limit this comparison. Frozen bulk-tissue denoising offered no detectable advantage for short-timescale, paired PBMC-to-plasma response. The fold, assay, forecast and bootstrap files are in `exercise/`.

```bash
python -m metacompass.v6_pretrain_probe artifacts/metabolic-v6/pretraining/encoder.pt \
  artifacts/metabolic-v6/pretraining-wide/encoder.pt --output docs/metabolic-v6-results/pretraining/probe
python -m metacompass.v6_pretrain_probe artifacts/metabolic-v6/pretraining-wide/encoder.pt \
  --lock-from docs/metabolic-v6-results/pretraining/probe --output artifacts/metabolic-v6/pretrain-probe-final
python -m metacompass.v6_pretrain_exercise artifacts/metabolic-v6/pretraining/encoder.pt \
  artifacts/metabolic-v6/pretraining-wide/encoder.pt
```
