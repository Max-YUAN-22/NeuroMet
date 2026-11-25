# MetaCOMPASS local Mac training

Runs were performed on November 17, 2026. The base is Stage D commit `bf4bbe3`. Stage A ran from `81d71e1`. Stage B and Stage C used `bcf1e0e`, which adds the frozen-input Metal gradient fix. The first-pass experiments reported in PRs #4–#7 are preserved. New runs live under the Git-ignored `artifacts/mac-training/` tree. The [run fingerprints](mac-training-results/provenance.json) record the exact configurations, assay and RNA source digests, registry digests, patient split hashes, and selected checkpoint digests. The Stage A source export did not contain Git metadata. Its model, training and diagnostics code match the training revision above.

## Mac and device performance

The MacBook Air (Mac17,3) ran macOS 26.5 build 25F71, with an Apple M5 (4 performance and 6 efficiency CPU cores, 10 GPU cores) and 24 GiB of unified memory. The existing arm64 virtual environment used Python 3.12.14 and PyTorch 2.10.0. A native process reported MPS built and available. A Metal tensor carried out a forward and backward calculation, and the training process reported `mps:0` model parameters with `PYTORCH_ENABLE_MPS_FALLBACK=0`. The restricted process could import the same build but could not access Metal. CUDA was unavailable on the Mac.

The short benchmark uses the same 512 real fitting cases, 1,080 real validation cases, masks, and seed for each CPU–MPS pair. The epoch time includes train and validation, with device synchronization and excludes data load and input preparation. Peak process RSS is measured across the whole process. MPS driver allocation is the highest epoch sample and shares physical memory with RSS. The memory columns cannot be added.

| Batch | CPU seconds | MPS seconds | CPU / MPS RSS (GiB) | MPS driver (GiB) | CPU / MPS train loss | CPU / MPS validation loss |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 4.47 | 4.92 | 1.33 / 1.05 | 0.50 | 0.41562/0.41561 | 0.36321/0.36318 |
| 32 | 4.16 | 2.85 | 1.38 / 1.12 | 0.82 | 0.46084/0.46050 | 0.36387/0.36378 |
| 48 | 4.14 | 2.82 | 1.44 / 1.21 | 1.14 | 0.51372/0.51459 | 0.36721/0.36873 |

All six measured runs completed with finite losses and gradients. Batch 48 gave the strongest observed throughput together with a small memory footprint on this machine. On the complete Wide split at batch 48, the single observed CPU epoch took 71.65 s and used 1.92 GiB maximum RSS. The first MPS epoch took 23.94 s and used 1.64 GiB maximum RSS and at most 1.22 GiB sampled driver memory. The CPU full-split epoch overlapped with a Stage B diagnostic and the full-split timing is descriptive. The [raw aggregate benchmark](mac-training-results/device-benchmark.csv) includes parameter placement, gradients, optimizer updates and split/config hashes.

The first native benchmark exposed an explicit MPS device parsing error and a noncontiguous-input limitation of the native Smooth L1 kernel. The first full Stage B MPS attempt completed Teacher training and aborted before the first Student optimizer update. A frozen-input LayerNorm had invalid affine gradients. Splitting the MPS normalization and affine operations preserves its forward math and checkpoint keys. The focused regression uses a synthetic 24×44×384 input and checks both the frozen adapter and the partially unfrozen Transformer layer against CPU. The original failure remains in its own local log. The implemented fixes preserve checkpoint tensor shapes. Stage A computes the same two-stage fixed graph reduction with a matrix multiply. Stage D keeps its final double-precision probability arithmetic on CPU. The final native test run passed **44 tests**, including forward, backward, optimizer updates, CPU–MPS numerical agreement and held-out isolation. The actual Stage D compatibility check applied IDO1 and one matched control to the Gide and Rose smoke checkpoints. It completed both folds on the Metal path. That test is separate from a full perturbation benchmark.

The official COMPASS API produced the frozen features on CPU, with its native input normalization. When compared with the previous native Phase 1 CPU exports, the maximum absolute differences were 2.97×10⁻⁸ for Gide scores and 9.78×10⁻⁸ for Gide vectors, and 1.09×10⁻⁷ and 1.11×10⁻⁷ for Rose. The cache is keyed by aligned RNA, checkpoint and runtime. The clinical trainable head used MPS.

## Stage A · RNA representation

The 2,560-gene panel and 44 pathway tokens use the same registry and patient split as the original TCGA/CPTAC experiment. After deduplication and QC, 8,988 TCGA and 1,803 CPTAC cases were eligible. The previous rule excluded 198 potentially shared TCGA cases. The fixed assignment uses 9,711 training and 1,080 validation cases. PDC000439 was excluded from pretraining and model selection. RNA standardization, the masked mean/median baselines, and probe regressions are fit on development training cases.

| Model | Parameters | Epochs completed | Gradient updates | Median epoch seconds | Best epoch | First / best validation loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Wide | 10,778,569 | 30 | 6,090 | 26.54 | 27 | 0.344001 / 0.333542 |
| Small | 432,745 | 30 | 6,090 | 5.40 | 30 | 0.343661 / 0.334074 |

Wide reached the 30-epoch cap with all scheduled learning rates at 3×10⁻⁴. Small reached the same cap and its plateau scheduler reduced the learning rate to 1.5×10⁻⁴. The measured epoch sums were 13.48 minutes for Wide and 2.80 minutes for Small, excluding data preparation and probing. On the fixed 553,110 masked validation entries, the mean and median training-gene baselines scored 0.380829 and 0.381226. The randomly initialized Wide and Small decoders scored 0.686075 and 0.398103. Their differing untrained output scales mean that improvement from random alone does not compare the two architectures.

The historical first-epoch CPU losses were 0.34380073 (Wide) and 0.34379533 (Small). Current first-epoch MPS losses are also close, despite exact shared patients and masks. Pretraining improves both beyond those initial losses. The selected Wide checkpoint leads Small by 0.00053 on reconstruction, with a larger separation on a fixed held-gene probe. Across 40 pathway targets, the Wide tokens gave mean Spearman 0.879 and RMSE 0.182 compared with 0.834 and 0.211 for random Wide tokens. Small gave 0.863 and 0.193 compared with 0.809 and 0.223 for random Small tokens. The visible pathway mean had mean Spearman 0.719 and RMSE 0.267. The early shared scalar metric can mask differences in the learned representation. This single-seed experiment does not isolate the cause of the original numerical tie or establish that larger models improve clinical prediction.

![Training and fixed validation curves for both Stage A capacities](mac-training-results/a-training-curves.png)

See [per-epoch loss, learning rate, gradients, time and effective updates](mac-training-results/a-learning.csv), [masked reconstruction controls](mac-training-results/a-simple-baselines.csv), and the [held-gene pathway probe](mac-training-results/a-pathway-probe.csv). The probe is an internal RNA evaluation. Protein transfer and independent clinical validation have separate targets and error sources.

## Stage B · Proteomic transfer

The 17 development studies provided 1,436 fitting and 367 internal validation cases. PDC000439 supplied 136 external cases under the same target and patient partition as the historical experiment. Development checkpoint selection uses the unweighted per-study average of masked loss. Teacher selection uses protein denoising. Paired and shuffled students use protein abundance, while the RNA-only student uses masked RNA reconstruction. That control preserves the paired-cohort sample selection and has no protein-supervised updates. Shuffling permuted the entire protein target package within each training study with no fixed patients. Validation and external case linkage remain intact. Study-relative auxiliary targets and the PDC000125-fitted reference scale are unchanged.

The paired Adapter run selected Teacher epoch 35 (development denoising 0.32720) and Student epoch 45 (development abundance 0.40955, down from 0.43002). The Teacher and Student recorded 3,570 and 4,590 optimizer updates, respectively. The adapted VAE selected epoch 17 and stopped at 25. The Student's epoch-average gradient norms were finite throughout. Final training component losses were 0.3804 abundance, 0.3154 RNA-unexplained residual, 0.1571 program and 2.1612 contrastive alignment under their respective definitions. Its development embedding standard deviation rose from 0.135 to 0.326, effective rank from 2.24 to 7.64, and mean pairwise cosine fell from 0.798 to 0.111. At the selected checkpoint, study-macro matched RNA–protein top-1 retrieval was 23.6% against 5.0% random expectation. The Teacher's final effective rank was 9.71.

| External method | Gene Spearman | Gene RMSE | Phase 1 pathway Spearman | Phase 1 pathway RMSE |
| --- | ---: | ---: | ---: | ---: |
| Historical paired Student | 0.048 | 1.065 | 0.173 | 0.990 |
| New paired Adapter Student | 0.166 | 1.051 | 0.382 | 0.918 |
| Gene-wise cis-Ridge | 0.378 | 0.945 | 0.293 | 0.977 |
| Historical cis-Ridge + Student residual | 0.394 | 0.939 | 0.335 | 0.942 |
| New cis-Ridge + Student residual | 0.420 | 0.927 | 0.443 | 0.876 |
| Original 38K Transformer (NLL) | — | — | 0.351 | 0.934 |
| Original Phase 1 pathway Ridge | — | — | 0.480 | 0.882 |
| Refitted adapted VAE | 0.242 | 1.038 | 0.390 | 0.924 |

Across 1,793 scoreable genes, the Adapter improved the historical Student on 1,395 genes and improved the historical Ridge + residual on 1,222. The new Adapter improved 18 of 20 comparable Phase 1 pathway targets and 41 of 44 registry pathway targets relative to the historical Student. Aggregate gene coverage remained 67.7%. The direct program head improved both historical contrasts. Cholesterol synthesis versus fatty acid oxidation reached Spearman 0.500, and glycolytic versus respiratory protein abundance reached 0.182. Gene-aggregated contrast improvements were mixed. The historical comparison changes both upstream pretraining and Stage B duration/selection, so it cannot isolate any one change.

| Student training control | Selected / total epochs | Standalone gene ρ | Ridge + residual gene ρ | Phase 1 pathway ρ, standalone | Phase 1 pathway ρ, Ridge + residual |
| --- | ---: | ---: | ---: | ---: | ---: |
| Paired, frozen tower + adapter | 45 / 45 | 0.166 | 0.420 | 0.382 | 0.443 |
| Paired, frozen tower + head only | 43 / 45 | 0.165 | 0.423 | 0.412 | 0.471 |
| Paired, final block and adapter trainable | 45 / 45 | 0.175 | 0.423 | 0.386 | 0.445 |
| Shuffled pairs, frozen tower + adapter | 14 / 22 | 0.004 | 0.378 | 0.038 | 0.295 |
| RNA-only reconstruction, frozen tower + adapter | 45 / 45 | 0.069 | — | 0.085 | — |

Paired supervision gave clearer cross-modal alignment than shuffling. The shuffled control's matched retrieval was 5.3%, close to the 5.0% chance level. Its combined cis-Ridge residual model also returned to the cis-Ridge gene Spearman. The trained final block had a nonzero gradient norm of 0.627 at selection. Partial unfreezing reduced macro development loss slightly, while the frozen head-only option had the stronger external Phase 1 pathway rank among the paired variants. These results depend on the target and do not justify a global architecture switch. The predeclared paired Adapter remained the Stage C input.

The paired Adapter checkpoint replay matched all 15,770 aggregate target rows at relative tolerance 10⁻⁷ and absolute tolerance 10⁻⁸. Evaluation and model selection can therefore be audited independently.

See the [new vs historical summary](mac-training-results/b-new-vs-historical.csv), [pathway and program metrics](mac-training-results/b-pathways-programs.csv), and [pathway and program changes from the original adapter](mac-training-results/b-pathway-program-changes.csv). Each local run’s `target_metrics.csv` contains all gene-wise protein and residual Spearman, RMSE, MAE and coverage. The equivalent historical file is under `artifacts/research/stage-b-integrated/`. The gene-aggregated protein contrast comparisons use the external assay’s measured support for like-for-like scoring. The direct Student program head consumes RNA-derived tokens alone at inference. The [optimization curves](mac-training-results/b-learning.csv), [selected-checkpoint study validation losses](mac-training-results/b-developments.csv), [embedding statistics](mac-training-results/b-embedding-diagnostics.csv), and [selected-checkpoint paired retrieval](mac-training-results/b-paired-retrieval.csv) allow an audit of convergence and representation collapse. Gene coverage includes unscoreable targets. RNA-only Student predictions are in normalized RNA units. The report omits absolute protein-scale errors for those predictions. Program contrasts represent measured protein abundances. They do not measure metabolic flux.

## Stage C · Clinical LOCO

Gide (73) and Rose (89) retain the COMPASS labels and the primary protocol. The sensitivity protocol also uses the previously harmonized Hugo cohort (25) and Riaz GEO GSE91061. Riaz had 109 public RNA samples, with 51 exact pretreatment expression/clinical matches (10 responders). Riaz is FPKM converted to TPM by sample across the original expression table, with unambiguous Entrez-to-symbol mapping and audited missing genes. This sensitivity input may differ from the original official feature pipeline. The official checkpoints also have a different training exposure from the matched local controls.

The Snyder author archive was downloaded and verified against MD5 `0de840f92bb3844568867eadeab0761f`. Of 26 quantified tumor samples, 25 linked unambiguously to the author clinical table. Only 19 of 21 COMPASS patient keys matched exactly. Release-75 assay identifiers, the two aliases, response label agreement and independence from IMvigor210 require more verification before including this cohort. IRnet and TIDE remain unscored where input-compatible, audit-ready holdout scores are unavailable. A valid TSV can be supplied via `--external-scores`.

Each outer fold takes a fixed stratified 24% internal development partition of its training cohorts. Baselines and residual variants fit on the same inner training cases. Validation BCE selects clinical checkpoints. The held-out cohort remains untouched during selection. The current matched reference therefore has fewer training cases than the historical reference, so model comparisons are interpreted within this run. Fusion uses extra protein-output summaries scaled on the inner fitting data. The primary full model still uses the original adapted tokens. Shuffle independently permutes tokens within each partition and cohort, and the constant control uses the fit mean. The small overfit debug uses eight inner-fitting cases as a separate run and does not enter checkpoint selection.

| Protocol | Cohort | Matched COMPASS-PT AUROC / AP | RNA-only AUROC / AP | Full AUROC / AP | Official COMPASS AUROC / AP |
| --- | --- | ---: | ---: | ---: | ---: |
| Primary | Gide | 0.639 / 0.746 | 0.631 / 0.738 | 0.639 / 0.746 | 0.798 / 0.807 |
| Primary | Rose | 0.582 / 0.282 | 0.582 / 0.282 | 0.582 / 0.282 | 0.683 / 0.352 |
| Sensitivity | Gide | 0.783 / 0.799 | 0.786 / 0.792 | 0.786 / 0.817 | 0.798 / 0.807 |
| Sensitivity | Rose | 0.596 / 0.317 | 0.601 / 0.344 | 0.611 / 0.315 | 0.683 / 0.352 |
| Sensitivity | Hugo | 0.449 / 0.594 | 0.449 / 0.594 | 0.417 / 0.543 | 0.494 / 0.578 |
| Sensitivity | Riaz | 0.729 / 0.447 | 0.729 / 0.455 | 0.785 / 0.451 | 0.763 / 0.435 |

On both primary folds the full head ran 20 steps and selected step 1. Both alphas had magnitude approximately 0.001. On Gide, the held-out median absolute metabolic and interaction logits were 0.00015 and 0.00089. On Rose they were 0.00046 and 0.00097. Post-update validation BCE selected these checkpoints. The two full-head gradient norms were already nonzero at initialization. Selected-checkpoint rankings were identical to matched COMPASS-PT, constant tokens, shuffled tokens, and the no-interaction model. This constrains any interpretation of additional clinical information from the primary result.

In the sensitivity fits, the full head selected steps 73, 50, 86 and 90 for Gide, Rose, Hugo and Riaz. Absolute alphas increased to 0.055–0.104, with observable variation in both held-out logit channels. The full model's AUROC and AP differences versus matched COMPASS-PT had within-cohort 95% intervals containing zero on all four folds. For example, Riaz had an absolute AUROC change of +0.056, with a 95% interval of [−0.032, +0.179]. Stage B protein prediction therefore shows measurable transfer on the proteomic benchmark, while a reproducible clinical gain remains unestablished. The optional abundance and residual fusions produced changes that varied by cohort. On primary Rose, abundance fusion moved AUROC from 0.582 to 0.584 and AP from 0.282 to 0.286. In sensitivity Gide, full-model AP exceeded the no-interaction and constant-token AP by 0.036 and 0.063, respectively, with nominal within-fold intervals above zero. Those two comparisons are exploratory across multiple ablations and recurred in neither primary fold. All paired AUROC differences against RNA-only, no-interaction, shuffled tokens and constant tokens had intervals containing zero.

The eight-case overfit diagnostic reached training accuracy 1.0, with BCE going from 0.47746 to 0.00017. It demonstrates that the head could use its optimizer and fit the selected training labels. Generalization is still assessed by the separate fold runs.

See [all model metrics](mac-training-results/c-benchmark.csv), [paired feature contrasts](mac-training-results/c-feature-contrasts.csv), [alpha trajectories and gradients](mac-training-results/c-learning-curve.csv), [per-fold logit distributions](mac-training-results/c-logit-diagnostics.csv), and the [overfit test](mac-training-results/c-overfit-debug.json). Bootstrap intervals are within-cohort, paired and stratified by response. They do not measure variation across retraining seeds or new cohorts.

## Reproduce

Start with the existing Python 3.12 environment and [locked dependencies](../README.md). Prepare the public CPTAC/Xena inputs and COMPASS files as described in the [Stage A](stage-a-foundation.md), [Stage B](stage-b-transfer.md), [Stage C](stage-c-clinical.md) and [Phase 1](phase1.md) documents. For Riaz use [GSE91061](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE91061) `GSE91061_BMS038109Sample.hg19KnownGene.fpkm.csv.gz` as `data/raw/riaz_fpkm.csv.gz`, the official `Riaz_clinical.tsv`, and optional `pft_leave_Riaz.pt` from the [COMPASS releases](https://www.immuno-compass.com/download/). Match source hashes against the run fingerprints. Keep the checkpoints and split files in the local output alongside their aggregate summaries.

```bash
export PYTORCH_ENABLE_MPS_FALLBACK=0
export OMP_NUM_THREADS=3
out=artifacts/mac-replay
a_cfg=configs/foundation_mac_wide.json
device=mps

python -m pytest -q
for d in cpu mps; do
  for size in 16 32 48; do
    python main.py --mode pretrain_metabolic --device "$d" \
      --config "configs/foundation_benchmark_${size}.json" --output "$out/benchmark-$d-$size"
  done
done

python main.py --mode pretrain_metabolic --device "$device" --config "$a_cfg" --output "$out/stage-a-wide"
python main.py --mode pretrain_metabolic --device "$device" \
  --config configs/foundation_mac_small.json --output "$out/stage-a-small"

phase1=artifacts/phase1/ucec-forward/stage_b.pt
for variant in adapter head_only partial shuffled rna_only; do
  python main.py --mode train_proteomic_transfer --device "$device" \
    --config "configs/proteomic_mac_${variant}.json" --input "$out/stage-a-wide/metabolic_foundation.pt" \
    --phase1-checkpoint "$phase1" --output "$out/stage-b-$variant"
done

python main.py --mode evaluate_proteomic_transfer --device "$device" \
  --input "$out/stage-a-wide/metabolic_foundation.pt" \
  --protein-checkpoint "$out/stage-b-adapter/proteomic_student.pt" \
  --phase1-checkpoint "$phase1" --output "$out/stage-b-replay"

python main.py --mode train_ici_loco --device "$device" --config configs/clinical_mac.json \
  --input "$out/stage-a-wide/metabolic_foundation.pt" \
  --capacity-checkpoint "$out/stage-a-small/metabolic_foundation.pt" \
  --protein-checkpoint "$out/stage-b-adapter/proteomic_student.pt" \
  --compass-feature-cache "$out/frozen-compass" --output "$out/stage-c"
```

On a Linux CUDA server, install the pinned CUDA wheels for the driver using the [README instructions](../README.md). Use `device=cuda`, a new output directory, and set `CUBLAS_WORKSPACE_CONFIG=:4096:8` before importing Torch. The Mac configs reproduce the candidate caps. `configs/foundation_cuda_wide.json` extends the Wide cap to 60 epochs for a separately logged experiment under the same split. The six short device-probe commands in this example are specific to the Mac and can be skipped for a Linux replay. A CUDA run has not been measured here.

All Stage A checkpoints use `metabolic_foundation.pt` in their named output. Each Stage B directory uses `proteomic_student.pt`, which contains the selected Teacher and Student states plus the VAE state where used. Stage C keeps its selected per-fold states in `clinical_folds.local.pt`. Git contains only configurations, tests, code and aggregate reporting. Split files, caches and checkpoints are local.
