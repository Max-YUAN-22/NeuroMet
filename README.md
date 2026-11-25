# MetaCOMPASS v2.4

[MetaRidge 研究报告](docs/metabolic-performance-results/kernel-complementarity/research-brief-zh.md) · [复制来源和范围](IMPORT-PROVENANCE.md)

Proteome-supervised residual immunometabolic modeling for cross-cohort immune checkpoint inhibitor response prediction. The v2.4 specification is the design authority. The repository preserves Phase 0 and the Phase 1 protein prediction pilot. The research model extends them with a pretrained hierarchical metabolic tower.

## v6 metabolic foundation research

V6 tracks supervised metabolite prediction, pathway-masked RNA pretraining and the locked CAMP GBM evaluation. [Research report](docs/metabolic_v6_research.md) · [Training and SICC](docs/metabolic_v6_compute.md) · [RNA inference](docs/metabolic_v6_inference.md)

## v3 metabolic foundation research

The v3 benchmark branch evaluates measured metabolites from RNA under study-separated splits. The report includes download and reproduction commands, experimental units and coverage, and the comparison with the author UnitedMet protocol. [Benchmark report](docs/metabolic_v3_benchmark.md) · [Encoder specification](docs/metabolic_v3_architecture.md) · [Phase 2 training](docs/metabolic_v3_training.md)

The v4 study tests full Human-GEM neighborhoods and a compact RNA representation with assay-local readouts. It includes a retrospective UnitedMet comparison and a donor-isolated CCLE Lung evaluation. [v4 report and reproduction](docs/metabolic_v4_research.md)

## Research model

- [Stage A · Metabolic RNA pretraining](docs/stage-a-foundation.md)
- [Stage B · Proteomic transfer](docs/stage-b-transfer.md)
- [Stage C · Clinical LOCO](docs/stage-c-clinical.md)
- [Stage D · Virtual perturbation](docs/stage-d-perturbation.md)
- [Mac CPU and Metal training report](docs/mac_training_report.md)

## Phase 0

- [Audit report](docs/phase0.md) and [machine-readable evidence](docs/phase0/)
- [Source registry](configs/sources.csv) and [pinned official checkpoints](configs/compass.json)
- The gate requires both clinical and protein data review before training. Read the report for the distinction between downloaded files, matched cases, and split-approved data.

## Installation

Use Python 3.12 and an isolated environment. The full dependency snapshot was resolved on macOS arm64 with Python 3.12.14. The audit and checkpoint adapters were exercised on CPU.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-locked.txt
python -m pip check
python main.py --mode smoke_test
```

On Linux with CUDA, install the upstream Torch, torchvision and torchaudio wheels first using the [PyTorch wheel index matching the driver](https://pytorch.org/get-started/previous-versions/). For example, on a CUDA 12.8 compatible host:

```bash
python -m pip install torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-locked.txt
python -m pip check
python -c 'import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available()'
```

The verification and extraction modes accept `--device cpu`, `auto`, `cuda`, and `cuda:<index>`. Linux CUDA execution remains to be verified.

## Data audit and official integration

```bash
python main.py --mode audit_data
python main.py --mode audit_data --download \
  --source gide_tpm --source gide_clinical --source gide_example_clinical \
  --source compass_pt --source compass_loco_gide
python main.py --mode verify_compass_gide --device cpu
python main.py --mode extract_compass_pt --input data/raw/compass_gide_tpm.tsv --device cpu
```

Choose additional download IDs explicitly from `configs/sources.csv`. The two CPGTA omics archives total approximately 990 MB. For networks that interrupt larger transfers, resume them into the declared cache filenames using the listed URLs and validate the Zenodo checksums with `audit_data`. A controlled-access record documents the approval route.

The extractor expects sample-indexed TSV, an integer `cancer_code` column, and exactly the official checkpoint gene panel in raw nonnegative TPM. It reorders genes to the checkpoint order. Official extraction preserves the native 44-column scalar output and the 43×32 biological concept vectors. Official leave-Gide inference is a separate reference and uses its own hashed checkpoint.

Data and checkpoints belong under ignored `data/`. Intermediate per-sample manifests, features and probabilities go under ignored `artifacts/`. Only aggregate audit evidence is versioned. Approved project checkpoints may be distributed as release assets with a SHA-256 and a training manifest, subject to upstream terms.

## Phase 1 and Stage B

See the [audit, measured results, and remaining gates](docs/phase1.md). Stage B uses a fixed COMPASS-compatible Reactome 98 registry. Masked RNA gene-to-pathway pooling and a concept Transformer predict standardized, protein-derived pathway abundance proxies. The frozen official COMPASS adapter remains available for immune feature extraction. Stage C is gated on the Stage B data work.

~~~bash
python main.py --mode audit_data --download \
  --source cpgta_inventory --source cpgta_source --source cpgta_proteome --source cpgta_transcriptome
python main.py --mode audit_protein --output artifacts/phase1/audit
python main.py --mode train_protein --device auto --output artifacts/phase1/ucec-forward
python main.py --mode evaluate_protein --device auto \
  --input artifacts/phase1/ucec-forward/stage_b.pt --output artifacts/phase1/ucec-forward-replay
python main.py --mode train_protein --device auto \
  --config configs/stage_b_ucec_reverse.json --output artifacts/phase1/ucec-reverse
python main.py --mode predict_protein --device auto --input artifacts/phase1/ucec-forward/stage_b.pt \
  --rna data/new_samples.tsv --output artifacts/phase1/new_samples
python main.py --mode extract_compass_rose --output artifacts/phase1/rose
~~~

Use a separate output directory per run. The Stage B JSON controls data thresholds, both seeds, model and search settings. Both archives must match the Zenodo inventory. Assessment inputs are per-study tumor `tidy` matrices, case-matched to unique primary tumor protein aliquots. For RNA-only inference, use a TSV with sample IDs in column `Index` and gene symbols as headers. Numeric values are raw TPM. Missing registered gene measurements stay masked, and samples must meet the registry coverage threshold.

`stage_b.pt` stores both neural state dicts, baseline fits, preprocessing tensors, resolved config, model metadata and local partition assignments. `predictions.local.npz` contains means and latents for both loss variants, plus variance for the Gaussian NLL model, on the training-standardized protein target scale. Arrays are ordered by the exported sample and pathway axes. `run.json` records software, the Git revision, data and registry hashes, selected epochs and baseline penalties. `evaluate_protein` checks hashes and replays exactly the stored test partition.

The default uses PDC000125 for development and PDC000439 for independent external testing. The separate reverse run is explicitly supplementary because its shared reference was prepared using discovery-study tissue. Single-study pilot configs are also available. For study-held-out use `protocol=study_held_out` with explicit `train_studies` and `test_studies`. For cancer-held-out use `protocol=cancer_held_out` with explicit `train_studies` and `test_cancers`. Both use disjoint patient IDs and PDC UUIDs and require reviewed shared quantitation evidence. The CLI writes the approval decision and any reasons to `split_gate.json`. Aggregate QC and metrics can be committed. All patient-level material and checkpoints should stay under ignored directories.

## Cross-cancer and cross-cohort benchmark

The [generalization report](docs/generalization_report.md) records the independent PDAC and GBM protein holdouts, the expanded clinical LOCO benchmark, the matched supervision controls and local reproduction commands. The new cancer mode scores relative protein ranks within each external study. Use the existing shared-reference protocol when absolute protein-scale comparison is justified by assay provenance.
