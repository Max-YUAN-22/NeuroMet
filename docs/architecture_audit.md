# MetaCOMPASS architecture and information-flow audit

This branch uses PR #9 head `c9ef68a`. The protein experiments use a previously observed UCEC holdout, and the clinical development benchmark retains the same five- and six-cohort designs. The independent transfer protocol uses the five original development cohorts and freezes model choices before scoring GSE207422.

## Historical information flow

```mermaid
flowchart LR
  RNA["Bulk RNA"] --> A["Stage A · fixed gene/EC/pathway mixing + 6 Transformer layers"]
  A --> T["44 × 384 contextual pathway tokens"]
  P["CPTAC measured protein + mask"] --> PT["32-d global MLP Teacher"]
  T --> AD["Student residual adapter"]
  AD --> H["32-d projections, abundance, residual, 2 program contrasts, global alignment"]
  PT --> H
  AD --> C["Stage C · bidirectional attention + mean pooling"]
  I["Frozen COMPASS-PT · 43 × 32"] --> C
  C --> L["Zero-initialized residual + immune-only logit"]
  H -. "optional abundance / residual / contrast fusion" .-> C
```

| Question | Code and measurement | Classification |
| --- | --- | --- |
| What learns at enzyme level? | Stage A has 1,007 EC groups, 606 single-gene groups, 66 partial EC groups and 2,896 fixed EC–pathway edges. Zero edges learn patient-conditional weights. An assay value updates its learned gene embedding. An EC identity adds a learned vector through the same static incidence. Pathway context learns only after the fixed reduction. The static enzyme–pathway gene matrix has rank 43 across 44 output rows. | Fixed structural simplification |
| Are pathways redundant? | Metabolism includes 1,971 of 2,560 genes. Sixty-one of 946 pathway pairs have at least 95% containment of the smaller set. The median cosine similarity of flattened local tokens in a 32-case real tensor trace is 0.753. These observations establish structural overlap and correlated local representations. Predictive redundancy requires a held-out ablation. | Observed overlap and local association |
| What does the Teacher retain? | Both protein values and measurement indicators enter one shared 32-dimensional embedding that supplies the denoising decoder and the Student contrastive alignment target. No protein token is tied to a pathway. | Architectural compression with a width and supervision ablation |
| How does Stage B reach Stage C? | On a real 32-case slice, the historical flow yields 32×44×384 RNA and adapted tensors, 32×2,560 abundance and residual tensors, 32×2 contrasts and 32×32 distillation embeddings. The default Stage C reads the adapted tensor. Optional fusion reads the gene heads aggregated to pathways and broadcasts the two scalar contrasts across the pathway axis. | Direct and indirect routes verified |
| Does calling `adapt()` omit learned outputs? | Raising the last distillation-layer bias by one changes the returned distillation embedding by one while the default adapted tensor stays bitwise identical. The supervised gradients still shape shared adapter weights. Branch-specific readouts and study embeddings are bypassed by the default Stage C. | Verified information routing, with impact tested downstream |
| What is lost in mean pooling? | Without a positional or overlap prior, permuting all input metabolic tokens leaves the historical residual bitwise unchanged in the real slice. Contextual input embeddings can carry pathway identity. The output pooling itself has no pathway-indexed readout. A synthetic held-out task requires recovering the signed difference of two pathway values times an immune variable. The pathway-indexed bilinear head passes that test; the additive control does not recover the interaction. | Verified output symmetry in the tested setting |
| What does the prior encode? | 154 of 1,892 entries are positive. Each is `0.35 × log1p(shared gene count)`, with maximum 0.924. It maps COMPASS cell-type/concept gene-set overlap to Reactome membership and favors larger overlapping sets. It carries neither compartment, direction, stoichiometry, ligand/receptor specificity nor cell interaction evidence. | Unsigned gene-set similarity |
| Is zero initialization suppressing useful gradients? | On the real batch, the historical attention projection gradient was 0 on the first backward pass, then 0.080 after a gate update. The metabolism projection similarly moved from 0 to 1.953. The model begins exactly at immune-only. Early stopping can favor small corrections, but vanishing or population-level suppression does not follow from this transient behavior. | Intended first-step effect and a clinical hypothesis |

The trace uses 32 cases from a historical held-out cohort and a freshly initialized historical clinical head. Its two gradient steps use a squared-logit diagnostic objective without clinical outcomes. The synthetic results are regression tests. The observed behavior is consistent with the historical implementation. The new shared-reference gate makes the provenance requirement explicit before comparing UCEC protein values.

## Structured information flow

```mermaid
flowchart LR
  P["Paired CPTAC measured protein + missingness mask"] --> PG["Protein value tokens"]
  PG --> M["Local learned weights within complete EC and curated program sets"]
  M --> PT["51 protein pathway/program tokens + global patient vector"]
  PG --> PT
  R["Bulk RNA"] --> F["Frozen Stage A · 44 tokens"]
  R --> S["Explicit abundance and coverage for 44 + 7 modules"]
  F --> ST["RNA Student · projected protein tokens"]
  S --> ST
  PT -. "masked local distillation + global contrastive alignment" .-> ST
  ST --> G["Abundance + RNA-unexplained residual + program heads"]
  I["Frozen COMPASS-PT · 43 immune concepts"] --> X["3-layer bidirectional interaction, pathway identity retained"]
  S --> X
  ST --> X
  F --> X
  X --> O["Pathway-indexed clinical additive / conditional residual"]
  I --> O
  ST --> B["Matched additive and low-rank bilinear controls"]
  TC["TCGA RNA-only token masking"] -. "initializes CPTAC interaction in joint arm" .-> X
```

The Teacher uses positive learned attention gates inside the annotated sets. Full EC classes contribute to a pathway only where all member genes are in the pathway. A parallel direct protein-to-pathway route covers nonenzymatic proteins. Missing proteins contribute neither values nor normalization mass. Patient-level attention and outputs cannot reveal enzyme activity, cell of origin, or metabolic flux from bulk abundance alone.

The separate [ICI program registry](../configs/ici_metabolic_programs.json) provides 62 curated memberships in lactate handling, kynurenine–AHR, extracellular adenosine, arginine, lipid uptake/peroxidation, ferroptosis defense and glutamine. Four genes extend the original 2,560-gene panel. The historical registry remains in use by Stage A. The current opt-in prototype changes protein aggregation and downstream routing. Its RNA Tower retains the original EC mixing, and the new program RNA inputs are abundance and coverage summaries. Each study and gene has measured RNA and protein counts in the coverage export. Members may represent opposing biochemical roles. The abundance means are unsigned and are contextual features.

## Selection and controls

- Stage B uses equal-study development validation on paired patients, a single declared seed and the 136-case PDC000439 study. Normalization and cis-Ridge use fit patients only. The held-out UCEC protein scale is anchored to PDC000125 under the shared-reference QC from the earlier work. Mixed-histology PDC000464 lacks a single reviewed COMPASS cancer code and is excluded from all new CPTAC arms. The Student MLP and structured variants share head architecture at each width. Small unused local projection parameters in MLP arms are counted but receive no local distillation updates.
- TCGA uses a balanced sample of up to 24 primary tumors per histology with CPTAC-linked case barcodes removed. The TCGA-only loss masks pathway token slots, not genes, and overlapping unmasked tokens can retain target information. The frozen COMPASS and Stage A encoders had prior TCGA RNA exposure. These numbers assess development reconstruction of the new interaction encoder with inherited representations.
- CPTAC interaction pretraining masks RNA and Student token inputs at selected pathway locations and predicts RNA module means, measured protein module means and structured teacher tokens. Controls remove patient immune features, shuffle them within each study and partition, remove all protein inputs and objectives, shuffle prior weights within each pathway, or omit the seven extra slots. The no-immune arm keeps capacity and pathway-specific prior structure while all patients receive the same zero immune input. The clinical transfer of shuffled-immune weights uses actual immune inputs to test the effect of the training pairing under the same deployment interface.
- Clinical A uses immune-only COMPASS-PT and the same train/development split and C grid as PR #9. B and C use a common additive pathway head on RNA tokens and on historical adapted tokens. D reads direct structured protein tokens. E consumes frozen pretrained interaction tokens. F adds patient-conditional clinical gating. Other arms isolate bilinear terms, random interaction initialization, pathway readout, the historically mean-pooled bidirectional attention, and pretrained controls. Early stopping uses equal-cohort development BCE. All clinical models have the same fitting partitions. Cohort-level intervals use 500 paired stratified patient bootstraps. They condition on trained checkpoints and do not capture optimization or cohort uncertainty.
- GSE207422 is a separately accessed pretreatment RNA dataset from Shanghai Pulmonary Hospital. Its primary release contains 24 matched cases. Three cases with unspecified histology and one with carcinosarcomatoid features were excluded before inference. The 20 adenocarcinoma/squamous cases have author-supplied RECIST outcomes and received neoadjuvant PD-1 plus chemotherapy. This evaluates transport to a different treatment setting. Anonymized sample labels permit exact RNA duplicate screening but limit identity linkage to prior public cohorts. [GEO GSE207422](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE207422), [Hu et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC9985263/).

## CPTAC teacher and student results

All four runs used the same masked denoising targets and model-selection policy. The observed UCEC holdout is an experimental diagnostic. It cannot validate a new cancer generalization claim.

| Teacher | Teacher parameters | Fit-selected development reconstruction loss | Student parameters | UCEC direct gene ρ | UCEC gene ρ with cis + residual |
| --- | ---: | ---: | ---: | ---: | ---: |
| 32-d global MLP | 249,860 | 0.3320 | 210,357 | 0.1390 | 0.3913 |
| 32-d structured | 225,863 | 0.3247 | 210,357 | 0.1658 | 0.4075 |
| 128-d global MLP | 1,004,036 | 0.2895 | 847,125 | 0.1665 | 0.3964 |
| 128-d structured | 1,190,663 | 0.3223 | 847,125 | 0.1692 | 0.3960 |

The cis-Ridge reference here scores 0.3782. The historical PR #8 UCEC result was 0.420 with the legacy paired residual. This is a historical reference across a different model and auxiliary study pool. At width 32, structured supervision increased the matched Student residual prediction by +0.0161 gene Spearman and +0.0511 pathway Spearman. At width 128, structured Student gene-level gain over the global MLP was near zero, with a +0.0413 gain for the seven direct program readouts. The wide MLP Teacher has the lowest development denoising loss. Better denoising, structured distillation, and stronger clinical performance are separate hypotheses.

For clinical transfer we prespecified width 128 before external scoring and keep the same width in the matched global and RNA controls. The width 32 result is reported as observed.

| ICI-related program | Measured protein sample × gene entries |
| --- | ---: |
| Lactate production, transport and acidification | 93.9% |
| Tryptophan–kynurenine–AHR | 56.4% |
| Extracellular adenosine | 63.6% |
| Arginine | 64.0% |
| Lipid uptake and peroxidation | 93.3% |
| Ferroptosis defense | 85.3% |
| Glutamine | 84.4% |

The 17 studies yielded 1,898 RNA–protein pairs across development and UCEC holdout. All seven RNA modules had measured gene rows across the patients. ADORA2A and ADORA2B each had zero measured protein values, NOS2 had 239 and AIFM2 had 1,803. Sparse proteins are represented via masks. These coverage percentages use raw availability before train-based variance or eligibility filtering.

## Interaction pretraining

The three-layer interaction encoder has 887,554 parameters, including the RNA, protein and immune projections and training heads. The Reactome-only ablation has 886,658. The historical foundation has 10,778,569 and the historical clinical residual head 22,116. The new clinical readout keeps an indexed coefficient vector for every pathway.

TCGA sampled 744 unique primary tumors across 31 histologies after the CPTAC barcode exclusion, with 589 fit and 155 development. The matched immune/full and no-immune RNA objectives selected epoch 12 at 0.03474 and 0.03683 Smooth L1. Frozen COMPASS receives a full expression profile and the masked metabolic objective retains overlapping unmasked modules, so the change measures conditional reconstruction under shared bulk RNA observations.

CPTAC has 1,404 fit pairs and 358 development pairs across 16 studies, with 136 cases in the external study. In the CPTAC-only arm, the held-out masked protein losses were 0.08303 with real immune pairing, 0.08320 without patient immune information, 0.08312 with shuffled immune pairing and 0.08018 with a row-wise randomized prior. The selected full model had lower development composite loss than the shuffled and no-immune controls. Its held-out attention entropy was 3.184 nats, versus 3.753 for shuffled and 3.757 for no-immune. A uniform distribution over 43 immune keys has entropy 3.761 nats. Focused attention establishes a learned routing property. It does not establish mechanistic specificity or better prediction. The no-protein training objective excludes the two protein terms, and Reactome-only omits seven targets, so their raw composite losses have different meanings. The common frozen Ridge readout supplies a shared protein endpoint across representations.

### Frozen protein readout on the same held-out patients

Fit the same Ridge objective and penalty separately for each token using only development-fit proteins. Apply the fit set feature scales to the UCEC holdout and evaluate the same measured protein abundance endpoint. A program is evaluated only when the patient has at least half of its members and two measured proteins. Forty-two historical pathways and seven curated programs have sufficient external support.

| Frozen representation | Reactome mean ρ | Curated program mean ρ |
| --- | ---: | ---: |
| Stage A plus RNA summaries | 0.416 | 0.499 |
| Structured RNA Student | 0.372 | 0.499 |
| CPTAC interaction, true immune pairing | 0.382 | 0.556 |
| CPTAC no immune | 0.366 | 0.560 |
| CPTAC shuffled immune | 0.357 | 0.573 |
| CPTAC no protein supervision | 0.335 | 0.509 |
| CPTAC random prior | 0.383 | 0.551 |
| CPTAC Reactome only | 0.374 | — |
| TCGA → CPTAC interaction | 0.385 | 0.554 |
| TCGA → CPTAC no immune | 0.390 | 0.572 |

CPTAC protein-supervised variants improved the curated-program readout relative to RNA-only pretraining in this observed study. The Reactome readout was stronger from Stage A. Randomized and shuffled controls retain the program-level gains. Adding TCGA initialization reduced masked protein loss to 0.08052 from 0.08303, but did not improve the common program readout. These comparisons show task-specific information and do not establish that patient-specific immune pairing or the biological overlap prior adds value. Directionality, response and causality require other evidence.

## Clinical transfer

Each cell is macro AUROC / average precision. The independent set reports its single-cohort values. Full patient-bootstrap differences versus the immune-only baseline and versus D are available in the result tables.

| Arm | Five-cohort LOCO | Six-cohort LOCO | Independent NSCLC (20) |
| --- | ---: | ---: | ---: |
| A · Immune-only | 0.637 / 0.499 | 0.604 / 0.464 | 0.725 / 0.797 |
| B · RNA additive | 0.637 / 0.499 | 0.602 / 0.463 | 0.714 / 0.788 |
| C · Original protein Student, additive | 0.628 / 0.495 | 0.603 / 0.462 | 0.725 / 0.797 |
| D · Structured protein tokens, additive | 0.640 / 0.526 | 0.631 / 0.462 | 0.791 / 0.891 |
| D · Structured protein tokens, bilinear | 0.634 / 0.502 | 0.661 / 0.473 | 0.802 / 0.899 |
| D · Same-capacity RNA-only token control | 0.640 / 0.502 | 0.601 / 0.462 | 0.692 / 0.773 |
| E · CPTAC-pretrained cross-attention | 0.636 / 0.496 | 0.602 / 0.463 | 0.692 / 0.773 |
| F · E with conditional clinical readout | 0.638 / 0.498 | 0.602 / 0.463 | 0.692 / 0.773 |
| E · TCGA → CPTAC cross-attention | 0.629 / 0.499 | 0.605 / 0.439 | 0.791 / 0.829 |
| F · Joint encoder with conditional readout | 0.630 / 0.500 | 0.606 / 0.441 | 0.780 / 0.825 |
| Historical bidirectional mean-pooled head | 0.633 / 0.504 | 0.614 / 0.464 | 0.736 / 0.799 |

D's five-cohort AUPRC was +0.027 versus A and +0.024 versus the matched RNA-only control. Its AUROC was essentially tied with the RNA-only control. The global MLP-distilled projection recorded 0.642 / 0.520, and the structured Student projection before its local distillation layer recorded 0.629 / 0.512. This exposes a possible output-routing benefit without proving superiority over global supervision. Blanking the seven program readouts moved D's AUPRC from 0.526 to 0.518 in primary, and from 0.462 to 0.465 in sensitivity. This readout ablation retains program exposure in pretraining. The Reactome-only interaction control had higher point estimates than full 51-token E in both benchmarks. Programs have usable protein signal, with unresolved clinical contribution.

The E variants did not establish a clinical advantage over D. In five-cohort LOCO, both full E models had lower AUPRC than randomly initialized interaction features (0.520). In independent NSCLC, D's AUROC difference versus A was +0.066, with a 95% patient interval of −0.061 to +0.237. The independent shuffled-immune interaction reached AUROC 0.868, and omitting direct clinical program readout reached 0.824. The 20 patients include 13 responders and received combined chemotherapy and anti-PD-1. These estimates leave uncertainty over statistical stability, clinical endpoint transfer and the signal's modality of origin. Reference baselines from PR #9 remain available in the historical report.

The pathway head has 7,456 trainable parameters on 51×128 tokens. The conditional and bilinear heads each have 8,512. In the primary analysis D selected 1–76 updates across folds, with median absolute residual logits of 0.029–0.794. Its within-fold rank correlation with the immune-only base ranged from 0.746 to 0.999. The CPTAC-pretrained E selected 3–114 updates and the joint E selected 1–24. Both had nonzero held-out metabolic gradients. The model can change patient scores and rankings. Expansion of the available hypothesis class did not yield consistent outcome improvement.

The experiments support three conclusions. First, the historical model compresses and bypasses information that a local protein decoder can recover, with benefit dependent on Teacher width and endpoint. Second, bringing interaction learning forward improves some protein program features, but the matched controls leave immune-specific interaction learning and the overlap prior unconfirmed. Third, clinical heterogeneity and the outcome signal in bulk abundance remain unresolved. These experiments do not distinguish the absence of a generalizable signal from limited sample size, clinical labels, inherited RNA aggregation and cross-treatment differences. The strongest biologically plausible point estimates require a larger independently sourced cohort under the same regimen.

## Result files

- [Historical tensor audit](architecture-results/architecture_trace.json), [Stage B metrics](architecture-results/student_metrics.csv) and [program coverage](architecture-results/program_coverage.csv)
- [Interaction learning curves](architecture-results/interaction_learning.png), [common protein readout](architecture-results/pathway_probe_summary.csv) and [aggregate pathway-to-immune attention](architecture-results/outer_attention.csv)
- [LOCO macro metrics](architecture-results/clinical_macro.csv), [per-fold comparisons](architecture-results/clinical_metrics.csv), [clinical gradients and ranks](architecture-results/clinical_diagnostics.csv) and [independent NSCLC](architecture-results/independent_metrics.csv)
- [Training configurations, counts and checkpoint hashes](architecture-results/provenance.json)

## Reproduction

Use the [pinned environment and historical checkpoint instructions](mac_training_report.md). New outputs are under a separate ignored run root. The frozen COMPASS projection uses the same official CPU API as the prior release. The structured networks ran on native MPS with fallback disabled. The wide Teacher took a median 6.81 seconds per epoch. The comparable full CPTAC interaction run took 2.70 seconds per epoch and sampled lower than 2.4 GiB process RSS over training. Metal allocations are sampled and are not a unified-memory peak measurement. The same configuration exposes CUDA.

```bash
mkdir -p data/raw
curl -fL https://pancanatlas.xenahubs.net/download/TCGA_phenotype_denseDataOnlyDownload.tsv.gz \
  -o data/raw/tcga_pancan_phenotype.tsv.gz
for asset in GSE207422_NSCLC_bulk_RNAseq_log2TPM.txt.gz GSE207422_NSCLC_bulk_RNAseq_metadata.xlsx; do
  curl -fL "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE207nnn/GSE207422/suppl/$asset" -o "data/raw/$asset"
done
export DEVICE=mps
export STRUCTURED_OUTPUT=artifacts/structured-interaction-replay
for phase in audit tcga cptac joint probe clinical independent; do
  bash scripts/run_structured_interaction.sh "$phase"
done
python scripts/collect_structured_results.py --runs "$STRUCTURED_OUTPUT" --output /tmp/meta-structured-results
python -m pytest -q
```

For Linux use `DEVICE=cuda CUBLAS_WORKSPACE_CONFIG=:4096:8` and the pinned CUDA runtime. The optional `tcga_per_cancer` cap controls the amount of RNA input independently of network depth and width. A zero cap requests the full eligible pool. An uncapped or CUDA run remains unmeasured here. The run manifests record source and model hashes, sample counts, fitted device and checkpoint selection. Raw inputs, patient-level features and weights remain outside Git.

The experimental blocking and separation of development and external outcomes follow the experimental design workflow described in [Kassis et al., Scientific Agent Skills](https://doi.org/10.48550/arXiv.2609.00065).
