# Stage C · Clinical LOCO pilot

The immune tower uses official frozen COMPASS-PT and native `extract()` and `project()` normalization. The matched immune-only head is fit within each outer fold and then frozen. A second frozen metabolic tower provides RNA-only or protein-transferred pathway tokens. The clinical head adds separately reportable metabolic and interaction logits with exact zero initialization. The interaction has two cross-attention directions. A soft prior uses exact gene overlap between the COMPASS concept sets and the pinned Reactome registry. A no-prior ablation measures this design choice.

Use the [official COMPASS checkpoint releases](https://www.immuno-compass.com/download/) to cache `pretrainer.pt` and the three leave-cohort-out checkpoints listed in `configs/compass.json`. Retain the Phase 0 Gide and Rose data. Fetch the [GSE78220 Hugo FPKM workbook](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE78220) and COMPASS clinical table to the corresponding filenames used by the audit.

```bash
python main.py --mode train_ici_loco --device auto \
  --input artifacts/research/stage-a-integrated/metabolic_foundation.pt \
  --protein-checkpoint artifacts/research/stage-b-integrated/proteomic_student.pt \
  --output artifacts/research/stage-c-integrated
```

For an RNA-only capacity comparison, pass `--capacity-checkpoint` trained with the same inputs, split, and seed. Use the small integrated config for the full TCGA+CPTAC run, or the small CPTAC config for the CPTAC-only pilot. Each protocol has a separate outer loop and uses fixed development settings. Matched COMPASS-PT, Elastic Net, RNA-only, no interaction, no prior and optional capacity variants share each split. Score tables contain cohort AUROC and average precision with within-cohort paired patient bootstrap intervals versus matched COMPASS-PT. The official checkpoint saw a larger training cohort pool and serves as a separate reference. The intervals do not reflect uncertainty across different training cohorts or seeds.

The prespecified primary cohorts are Gide (73) and Rose (89), using COMPASS original labels. Hugo contributes to a separate sensitivity protocol. The published Hugo FPKM workbook is converted to TPM by summing across the full original dataset within each sample. One ambiguous multi-specimen patient is excluded before evaluation, leaving 25. The exploratory comparison is specific to that reconstructed input. Cross-cohort identity verification is limited to available source identifiers and exact expression duplicates.

An external score TSV may be passed via `--external-scores`. Include `model`, `version`, `cohort`, `sample`, `score`, `exposure`, and `provenance`. The score must be oriented toward response, and the provenance must identify the official model and held-out protocol and use `held_out` as the exposure value. [IRnet](https://github.com/yuexujiang/IRnet) documents a gene-count input contract. [TIDEpy](https://github.com/liulab-dfci/TIDEpy) documents control-relative expression preprocessing. Their current holdout rows are pending because fold-matched, input-compatible scoring and exposure have not been established.

## Measured clinical pilot

| Held-out cohort | Model | AUROC | AUPRC (average precision) |
| --- | --- | ---: | ---: |
| Gide (73) | Matched COMPASS-PT | 0.627 | 0.727 |
| Gide (73) | Full MetaCOMPASS | 0.628 | 0.728 |
| Gide (73) | Official COMPASS leave-Gide | 0.798 | 0.807 |
| Rose (89) | Matched COMPASS-PT | 0.609 | 0.310 |
| Rose (89) | Full MetaCOMPASS | 0.611 | 0.311 |
| Rose (89) | Official COMPASS leave-Rose | 0.683 | 0.352 |
| Hugo (25), sensitivity | Matched COMPASS-PT or full MetaCOMPASS | 0.404 | 0.579 |
| Hugo (25), sensitivity | Official COMPASS leave-Hugo | 0.494 | 0.578 |

The full clinical residual head has 22,116 trainable parameters. The paired AUROC delta interval includes zero in both primary cohorts. The observed results do not establish a benefit from protein supervision, the overlap prior or bidirectional attention. Consult the [full benchmark](research-results/c-integrated-benchmark.csv), [learning curves](research-results/c-integrated-learning.csv), and [run manifest](research-results/c-integrated-run.json). The [CPTAC-only pilot benchmark](research-results/c-cptac-benchmark.csv) uses the matched capacity control for that source split.
