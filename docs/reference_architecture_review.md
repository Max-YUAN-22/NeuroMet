# MetaCOMPASS reference architecture benchmark

The benchmark starts from PR #10 at `e3bd853`. Reference source, training-data releases and checkpoints remain in isolated directories. The [source registry](../configs/reference_sources.json) pins all three commits and records their software licenses. The comparative models use the existing MetaCOMPASS CPTAC patient audits and five-cohort ICI protocol.

## Pathformer

The Methods, especially §§2.2–2.4, describe 1,497 biological pathways curated from KEGG, PID, Reactome and BioCarta. BinoX supplies a crosstalk matrix. The TCGA tissue examples combine RNA, DNA methylation and CNV. The liquid-biopsy workflow can extract multiple RNA-derived modalities. Each sample enters a gene-by-feature matrix. The pathway-based sparse neural network maps `[B,G,M]` to `[B,P,M]` with the same masked `[G,P]` weights across channels. The published reference mask contains 11,560 gene rows and 1,497 pathway columns. For one or two channels the implementation uses a trainable expansion to 32 channels.

`Pathformer_code/CustomizedLinear.py` applies the hard mask in forward and backward. It stores dense weights, including zeros outside the support. `Pathformer.py` applies column attention across pathways with crosstalk bias and row attention across modalities. An outer-mean term updates the pathway-pair state. The paper uses three blocks with eight heads, and the training script exposes these choices. The flattened classifier is 300→200→100→classes. `Pathformer_main.py` uses class-weighted cross-entropy, Adam and warm restarts. The released classifier includes softmax before cross-entropy. The sparse matrix alone stores about 17.3M weight slots, with 86,485 effective annotated edges in the release. Total parameter count depends primarily on classifier input width and task-specific modality count.

The authors benchmarked 18 integration methods across staging, survival and treatment classification and ablated pathway crosstalk, attention and modalities. This branch recomputes the supplied author scores. BRCA survival gives AUROC 0.615079, macro F1 0.650350 and accuracy 0.76 on 50 cases, matching the checked-in result. The official sparse kernel ran on MPS with a slice of the real pathway mask and synthetic activations, with zero off-mask gradients. Full author retraining requires the generated multi-omics arrays, input folds and task-specific preprocessing. The clone ships score tables and pathway resources but no ready-to-train BRCA arrays. MetaCOMPASS reimplements hard-supported pathway weights with observed-input renormalization and preserves the same Stage A context across experimental arms. It uses neither the author axial modality module nor the BinoX state update. [Methods](https://academic.oup.com/bioinformatics/article/40/5/btae316/7671099) · [Source](https://github.com/lulab/Pathformer/tree/e94b3199c3c0e9bb5d6017e544ff59e54c568bb0)

## T2Pdecoder

The Methods use 1,351 paired pan-cancer CPTAC specimens, 18,860 coding RNA features and 5,738 commonly detected proteins. The study uses sample-level quantile normalization and gene-wise z-scores. In glioma cohorts it adapts the embedding using paired samples, then trains the abundance decoder on a larger protein-only set. `src/model.py` has separate `EmbeddingModel` networks, with linear/ReLU/batch-normalized layers 951→184→162 and 12 output coordinates in the glioma release. These have 18,146,523 RNA parameters and 5,667,501 protein parameters including the registered modules. The VAE has 6,070,355 parameters with a 5,738→470→462→244→12 encoder and mirrored decoder. The implementation uses a batch-normalized location and noise term plus a learned scale. The released prediction script decodes the standardized RNA embedding directly.

`CLIP_pre_train.py` uses cosine embedding loss, matched positives and all off-diagonal negatives at margin 0. `CLIP_fine_tune.py` adapts the embedding encoders. `T2Pdecoder_VAE_train.py` uses reconstruction MSE, a KL penalty and an embedding alignment loss. Published comparisons include cis RNA, Lasso and a DREAM ensemble, cancer-specific vs pooled settings, and CITE-seq benchmarks. The paper's proteome-wide comparisons use protein-wise SCC and its figure interval resamples proteins. The reported glioma datasets and assay processing extend beyond the example supplied by Git LFS.

Both original inference scripts ran unchanged in CPU mode on the author release, with 161 paired GBM cases and matching 5,738 protein column order. Of these, 5,622 had evaluable Spearman. Mean/median ρ were 0.40867/0.42321, with RMSE 0.48546 in the released matrix units. This is an official-weight inference replay with unknown cross-stage exposure for the example patients. It does not reproduce the fully independent paper figure or train the published multimodal pipeline from zero. A device port of the same release agreed with CPU across all 161 patients, with a maximum absolute abundance difference of 8.35×10⁻⁶. The same official encoder/VAE classes are used in the fair MPS trial, retrained on each fixed CPTAC outer fold with a fit-only metabolic panel and missing-aware reconstruction. The adapter changes inputs, pooling of development losses, reconstruction from MSE to masked Smooth L1 and KL scaling. Official author checkpoints are excluded from the comparative training. [Methods](https://www.nature.com/articles/s41467-026-74209-3#Sec17) · [Source](https://github.com/Lucienxy/T2Pdecoder/tree/f56595d44fc0b9b8534bb050d4d187c9547a97e6)

## PathTIGR

The Materials and Methods build pathway node features from genomic alterations on curated topology. PathTIGR uses 18,542 genomic events from nonsynonymous mutation and GISTIC2.0 amplification/deletion. Each pathway uses three binary node channels. Two normalized graph convolution stages (first hidden width ten) and multihead attention give low-dimensional node embeddings, with a sigmoid inner-product decoder for the adjacency. The reviewed notebook `Code/pathway_activity.ipynb` uses original adjacency reconstruction, with MSE on the decoded adjacency and split edge support. Its training wrapper defaults to 30,000 epochs per pathway. A pathway-level reduction produces 230×6 representations per case. `Code/predicit.ipynb` implements the released classification stage, with two Transformer blocks of dimension six, a max over the six channels for each pathway, and a 230→2 map. The released classifiers each have 1,482 parameters, excluding the pathway-specific graph encoders. The notebook uses class-weighted cross-entropy and selects by its named validation cohort. The authors train Liu anti-PD-1 (144) and Van Allen anti-CTLA-4 (105 after QC), with separate Hugo (37) and Snyder (55) validation. They ablate topology and node representation choices and compare against clinical/genomic biomarkers and ML/DL baselines. The paper describes an end-to-end workflow in Methods; the released notebooks expose separate graph-encoding and classifier tasks.

Released CTLA4 and PD1 checkpoints ran on MPS on the published pathway activity tensors. Snyder contains 55 labeled samples and Hugo 37, matching the paper’s final QC counts despite file suffixes of 60 and 30. The measured AUROC/AP were 0.782/0.728 and 0.806/0.826. These were artifact checks using frozen embeddings. The paper reports Snyder AUROC/AP of 0.769/0.722 on its protocol. Its numerical benchmark and the GAE training from raw variant-to-node features were not reproduced. The GAE notebook imports sparse graph ops and hardcodes CUDA in several places. Its classifier MPS path is independent of those operations. No upstream source is included in the MetaCOMPASS distribution. The dynamic encoder borrows the idea of retaining audited local connectivity, while using bulk RNA and a documented enzyme/reaction membership graph rather than PathTIGR's genomic features or topology reconstruction objective. [Materials and Methods](https://doi.org/10.1126/sciadv.aed6373) · [Source and releases](https://github.com/hanjunwei-lab/PathTIGR/tree/f0e41d49d87b7b2a2ae476b69bb6c02aded7f20a)

## Matched architecture and external assessment

```mermaid
flowchart LR
  X["Fit-normalized observed RNA"] --> G["16-channel gene representation"]
  G --> M["Equal weights, learnable sparse weights, or sample-conditioned reaction gates"]
  H["Same frozen historical Stage A · 51 × 386"] --> F["Shared two-layer pathway context · 51 × 128"]
  M --> F
  F --> R["Masked RNA reconstruction"]
  F --> P["Gene abundance, cis residual, protein program heads"]
  T["Fold-local structured Teacher"] --> A["Global contrastive and local pathway distillation"]
  F --> A
  I["Frozen COMPASS-PT"] --> C["Matched additive, low-rank bilinear or gated cross-attention LOCO"]
  F --> C
```

PDAC and GBM use the same study folds as PR #9. Their frozen Stage A checkpoints exclude both outer studies of the relevant cancer, TCGA and the historical UCEC datasets. Cancer folds use stable case IDs, PDC UUIDs and exact RNA fingerprint checks. Training uses RNA and protein measurements for the 2,564-gene PR #10 panel. Proteins are normalized on fit patients within each development study. Outer labels are untouched and scored within study. The panel requires at least four development-study cis fits and at least ten external measured and varying cases. Gene, Reactome and seven curated program endpoints use identical masks across models. Pathway rank scores are relative protein abundance summaries for patients with at least half of the members observed and at least three proteins measured. Protein differences across study-specific TMT references are not pooled into absolute RMSE.

The three context stacks are identical except for the local connectivity. The fixed arm uses equal weights. The sparse arm learns shared positive gene–pathway weights with zero effective weight outside accepted memberships. It has a larger parameter tensor and the functional edges are a small subset of that tensor. The dynamic arm learns two small gates, at gene pooling and module-to-pathway pooling, with per-patient outputs. It uses 941 complete EC categories, curated program membership and a small registry of traceable reactions. A pathway receives a module only when all its genes are members. The graph does not model substrates, kinetics, compartment transfer or flux. All arms share the 10.78M parameter frozen historical foundation. RNA-only and paired arms share the same architecture and both run the same masked reconstruction task. Only the paired arm receives protein targets, local and global Teacher alignment and RNA-unexplained residual supervision. For RNA masking, the fixed foundation is recomputed using the same visible RNA entries. The Stage A historical comparator uses the original Structured Student family trained on the same cancer fold. A clinical replay of the actual PR #10 checkpoint is reported separately as an internal strong baseline.

The comparison uses seeds 3019 and 7133. Each fold uses a common fit-only Teacher checkpoint. Validation is macro by study. The RNA-only checkpoint is selected by RNA reconstruction and the protein arms by measured protein abundance. The common frozen RNA-to-protein token Ridge readout addresses comparability between RNA-only and paired representations. In clinical transfer, the PDAC fold is fixed by configuration before any evaluation and all encoders are frozen. The first representation seed is tested in all three heads, the second repeats the additive comparisons. No five-cohort outer response labels enter fitting or epoch selection. Each published clinical result includes paired patient-bootstrap intervals versus the exact PR #10 structured additive baseline.

## Multi-cancer proteomics results

Results are means across the two cancer-specific outer studies and two training seeds. The historical arm is refit on the same fit support. T2Pdecoder uses the author architecture and an adapted objective. Its direct abundance and alignment are comparators on the same samples. It has no dedicated residual predictor.

| Model | Trainable model parameters¹ | PDAC direct gene ρ | GBM direct gene ρ | PDAC cis + residual gene ρ | GBM cis + residual gene ρ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cis-Ridge | — | 0.296 | 0.394 | — | — |
| Historical Structured Student | 846,869 | 0.097 | 0.100 | 0.360 | 0.421 |
| Fixed local encoder | 1,288,721 | 0.145 | 0.169 | 0.365 | 0.421 |
| Sparse learnable encoder | 1,419,485 | 0.154 | 0.175 | 0.371 | 0.431 |
| Dynamic enzyme/reaction encoder | 1,288,721 | 0.140 | 0.170 | 0.359 | 0.418 |
| Official T2Pdecoder classes, fold-local refit | 8,381,675 | 0.206 | 0.235 | — | — |

¹ Counts are registered parameters with the shared frozen Stage A tower excluded. Paired and RNA-only variants allocate the same architecture. Some parameters are inactive in particular ablations. The sparse mask stores 130,764 more parameter slots than fixed, with 6,491 effective direct edges. T2Pdecoder totals include 5,298,054 embedding and 3,083,621 decoder parameters, trained in separate stages. The common structured Teacher has 1,190,663 parameters in each fold.

For PDAC, sparse versus fixed cis-plus-residual improves gene Spearman by +0.0062 (95% CI +0.0020 to +0.0101, 250 paired patient resamples). The GBM gain is +0.0097 (95% CI +0.0025 to +0.0176). Dynamic gates give smaller cis-plus-residual gene scores than the equal-capacity fixed arm in both cancers. All paired arms improve on cis-Ridge when used with their residual heads. The direct T2Pdecoder scores exceed the direct local model scores in both cancers, while cis-Ridge itself has the stronger gene average. T2Pdecoder leads development top-1 retrieval with 35.8% in PDAC and 40.7% in GBM, compared with 18.5% and 17.2% for the sparse encoder. These numbers measure within-study matched RNA–protein retrieval using the respective target encoders. They do not establish clinically useful information.

The task ranking depends on the readout. T2Pdecoder has the strongest direct Reactome pathway Spearman (0.331 PDAC and 0.386 GBM). In the curated program panel, the historical Student residual combination scores 0.472 and 0.535, compared with 0.444 and 0.531 for the sparse variant. The independent frozen Ridge probe gives lower curated-program Spearman for paired than for RNA-only training across each matched architecture and both cancers. For example, sparse RNA-only versus paired gives 0.445 vs 0.432 in PDAC and 0.422 vs 0.355 in GBM. The common probe uses the same protein target and decoder penalty, so this argues against assuming that a better trained protein head implies a better transferable encoder. The external residual rank probe scores patient rank departures from cis-Ridge. T2Pdecoder uses the difference of two ranks at evaluation, while the neural residual heads predict on development study standardized units. It should be read alongside the total cis-plus-residual benchmark.

There are 287 PDAC and 194 GBM external cases. The two runs completed 65,940 optimizer updates over the Teachers, students and T2Pdecoder stages. Peak sampled process RSS was 2.30 GiB. The maximum sampled Metal driver allocation was 2.45 GiB. The first training attempt surfaced a float64 preprocessing error on MPS. The completed runs and frozen probes used float32. No architecture simplification was made for memory.

[Per-study protein metrics](reference-results/protein_metrics.csv) · [Pathway and program metrics](reference-results/protein_pathways.csv) · [Paired protein bootstrap](reference-results/protein_paired_bootstrap.csv) · [Frozen representation probes](reference-results/probe_macro.csv) · [Parameter counts and training curves](reference-results/parameter_and_selection.csv) · [Run and checkpoint manifest](reference-results/provenance.json)

## Five-cohort clinical transfer results

The historical checkpoint replay reproduces PR #10 macro AUROC/AP of 0.6401/0.5257. The immune-only reference is 0.6374/0.4989. The table uses two seeds for additive and the prespecified first seed for bilinear and gated attention. All results are equal-cohort means. The split is the same historical five-cohort LOCO with 536 patients.

| Representation | Additive AUROC / AP | Bilinear AUROC / AP | Gated AUROC / AP |
| --- | ---: | ---: | ---: |
| PR #10 Structured Student checkpoint | 0.640 / 0.526 | 0.634 / 0.502 | 0.629 / 0.500 |
| Same historical Student retrained on PDAC development pool | 0.646 / 0.522 | 0.652 / 0.530 | 0.648 / 0.527 |
| Fixed weights, RNA-only | 0.596 / 0.474 | 0.604 / 0.474 | 0.595 / 0.470 |
| Fixed weights, paired protein | 0.622 / 0.489 | 0.620 / 0.488 | 0.601 / 0.472 |
| Sparse weights, RNA-only | 0.622 / 0.490 | 0.630 / 0.484 | 0.628 / 0.495 |
| Sparse weights, paired protein | 0.619 / 0.484 | 0.625 / 0.516 | 0.605 / 0.486 |
| Dynamic gates, RNA-only | 0.612 / 0.475 | 0.613 / 0.476 | 0.603 / 0.464 |
| Dynamic gates, paired protein | 0.606 / 0.484 | 0.627 / 0.508 | 0.619 / 0.518 |

Within additive fusion, protein supervision produces +0.026 AUROC and +0.016 AP for fixed weights, −0.003 AUROC and −0.007 AP for sparse weights, and −0.006 AUROC and +0.009 AP for dynamic gates. With RNA-only training, replacing fixed aggregation with sparse weights increases additive AUROC by 0.026 and AP by 0.017. Adding local structure under paired supervision does not yield the same increase. Dynamic protein gating with clinical cross-attention gives an AP gain of +0.018 relative to its own seed-3019 additive head, with no absolute improvement over PR #10. This comparison changes both the form of interaction and head parameter count. It cannot isolate a capacity-independent effect.

The historical retrain reaches 0.646/0.522 on the additive two-seed mean. The apparent AUROC gain over PR #10 varies by cohort and seed, with all 10 per-cohort paired AUROC intervals including zero. The change uses a different Stage A checkpoint and CPTAC development pool, so it provides context for training variation. It supplies no evidence of an architectural gain. The best apparent macro score from that same architecture’s single-seed bilinear head was 0.652/0.530. Selecting it by these already observed cohorts would require another external validation.

The clinical evidence does not establish a stable increment attributable to learnable metabolic connectivity, protein supervision, their combination, or conditional attention. Paired effects vary by architecture, seed and cohort. The experiments use a shared frozen Stage A tower and only one designated CPTAC fold for clinical transfer. Fusion alternatives were tested at one pretraining seed. These choices limit the scope of inference.

[Per-cohort and seed clinical metrics](reference-results/clinical_metrics.csv) · [Paired clinical contrasts](reference-results/clinical_contrasts.csv) · [Gradient diagnostics](reference-results/clinical_diagnostics.csv)

## Protocol and source notes

The five manually cited enzyme reactions annotate the catalyst membership used in the sparse graph. The final LDH record is Reactome R-HSA-70510. The initial runs recorded a different citation ID for the same ordered LDHA/LDHB members. The provenance hashes record the original file bytes. The checked-in evaluation gate accepts only that exact pair of evidence revisions, with no change to the computed matrices. The audited graph contains 953 module rows and 6,491 direct gene–pathway membership edges. [Reactome LDH review](https://reactome.org/content/detail/R-HSA-70510)

This experiment deliberately freezes the reusable Stage A context and trains the new pathway representation as an additional encoder. It tests the marginal effect of local connectivity inside a shared stack. It does not isolate replacing or retraining the entire 10.78M-parameter historical tower. The paired versus RNA-only comparisons keep the same model width and core weights under the corresponding training objective, whereas the sparse connectivity arm stores additional edge parameters. We interpret that structural comparison jointly with the same-parameter dynamic-versus-fixed contrast.

Experimental blocking and control selection use the design workflow from [Scientific Agent Skills](https://arxiv.org/abs/2609.00065).

## Reproduction

Use the [pinned MetaCOMPASS runtime](mac_training_report.md) and the original CPTAC/ICI caches. The two RNA foundation checkpoints are supplied by the [PR #9 reproduction](generalization_report.md). Set `DEVICE=cuda CUBLAS_WORKSPACE_CONFIG=:4096:8` on a compatible server. The measured benchmark uses native MPS on Apple M5 with CPU fallback disabled. No CUDA benchmark was run.

```bash
export REFERENCE_OUTPUT=artifacts/reference-replay
export DEVICE=mps
mkdir -p /tmp/metacompass-reference-sources "$REFERENCE_OUTPUT"
git clone https://github.com/Lucienxy/T2Pdecoder /tmp/metacompass-reference-sources/T2Pdecoder
git -C /tmp/metacompass-reference-sources/T2Pdecoder checkout f56595d44fc0b9b8534bb050d4d187c9547a97e6
export T2P_SOURCE=/tmp/metacompass-reference-sources/T2Pdecoder
for fold in pdac gbm; do bash scripts/run_reference_benchmark.sh "$fold"; done
bash scripts/run_reference_benchmark.sh clinical
python -m pytest -q
```

Author checks use isolated clones at the exact revisions in the source registry. Hydrate the T2Pdecoder LFS input and release files in a separate directory via Git LFS or the pinned GitHub media endpoint `https://media.githubusercontent.com/media/Lucienxy/T2Pdecoder/f56595d44fc0b9b8534bb050d4d187c9547a97e6/` followed by the file path. The expected file paths and SHA-256 digests are in `t2pdecoder_author_replay.json`.

```bash
# With AUTHOR_FILES set to the hydrated T2Pdecoder clone or file tree.
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
author_out="$REFERENCE_OUTPUT/official_gbm"
mkdir -p "$author_out"
python "$T2P_SOURCE/src/CLIP_ft_app.py" --rna_dir "$AUTHOR_FILES/data/test_gbm_rna_df.csv" \
  --model_pth "$AUTHOR_FILES/saved_model/embedding/glioma" --out_dir "$author_out" --save_name author_gbm
python "$T2P_SOURCE/src/T2Pdecoder_generator.py" \
  --model_pth "$AUTHOR_FILES/saved_model/T2Pdecoder/glioma/BN_VAE_best.pth" \
  --emb_dir "$author_out/rna_emb_df_author_gbm.csv" --out_dir "$author_out"
python scripts/native_author_metrics.py --author "$T2P_SOURCE" --files "$AUTHOR_FILES" --output "$author_out" --verify-mps
# PATHFORMER_SOURCE and PATHTIGR_SOURCE point to the pinned independent clones.
python -m pip install --no-deps --target /tmp/mc-reference-deps einops==0.8.1
PYTHONPATH="$PWD:/tmp/mc-reference-deps" python scripts/author_components.py \
  --source "$PATHFORMER_SOURCE" --output "$REFERENCE_OUTPUT/pathformer_native.json" --device mps
python scripts/pathtigr_author.py --source "$PATHTIGR_SOURCE" \
  --output "$REFERENCE_OUTPUT/pathtigr_native.json" --device mps
python scripts/collect_reference_results.py --run "$REFERENCE_OUTPUT" --output /tmp/mc-reference-results
```
