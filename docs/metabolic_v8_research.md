# MetaCOMPASS v8 local development

The subsequent H800 and vehicle-matched perturbation work is documented in [the SICC follow-up](metabolic_v8_sicc.md).

Branch `research/metabolic-foundation-v8` starts at PR #22, commit `4f335e1`. The independent post-v7.1 audit motivated two changes tested here. Each target can read the entire available RNA panel, and the latent encoder receives explicit supervision from separately measured modalities and matched experimental perturbations. The v7.1 data and checkpoints remain in place.

The v7.1 near-zero Core-versus-rewire contrast was conditional on retaining GPR, the bus and the hierarchy. The fixed-penalty transfer comparison also confounded feature width with regularization. v8 retains that result as motivation and uses a separate support-only penalty search for its frozen historical protein probe.

## Data acquired and aligned

| Source | Measured records usable with inherited RNA | Fitting / development | Use |
| --- | ---: | ---: | --- |
| ProCan DIA | 541 canonical donors | 402 / 139 | Distinct protein assay |
| CCLE TMT | 282 canonical donors | 217 / 65 | Distinct protein assay |
| PRISM 24Q2 extended primary | 718 canonical donors | 546 / 172 | Relative viability |
| FUSCC TNBC lipids | 258 RNA-paired donors, 1,944 annotated rows | 206 / 52 inherited | Outcome and annotation inventory held outside the teacher and student |
| Replogle K562 essential | 1,972 unique target conditions | 1,558 / 414 target-disjoint | Measured transcriptomic response |

The assay ledger distinguishes ModelID from the inherited PatientID grouping. ProCan uses Sanger IDs, TMT uses unique deposited CCLE aliases, and PRISM uses native ModelIDs checked against the release metadata. It contains a complete pairwise overlap matrix conditional on inherited eligible cell-line RNA. For example, 432 ProCan donors overlap Chronos, 217 overlap TMT, and 416 overlap PRISM. ProCan and TMT values remain in separate assay panels, and some shared profiles have distinct culture or collection conditions. [Canonical overlap receipt](metabolic-v8-results/assay-overlap.json) · [ProCan source study](https://depmap.sanger.ac.uk/documentation/datasets/proteomics/) · [CCLE TMT deposited files](https://gygi.hms.harvard.edu/publications/ccle.html) · [PRISM 24Q2](https://doi.org/10.6084/m9.figshare.25917643.v1)

The matched local benchmark uses 23 sources from inherited CCLE, DepMap, DLBCL, FUSCC and CPTAC plus the three newly connected cell-line assays. It uses the 19,062-gene existing RNA axis and source-specific outcome scaling on fit rows only. TCGA and GTEx remain RNA-only upstream data. UnitedMet, previously scored CAMP/GBM cohorts and NCI-60 remain historical resources. NCI-60 exchange data have a separate endpoint and incomplete culture matching. Neither long-term viability nor gene dependency is treated as measured enzyme activity, abundance or flux.

The Cherkaoui author workbook and Cellosaurus crosswalk yielded 175 exact model IDs, of which 79 overlap inherited RNA. The 1,153 matrix injection IDs agree with the injection table, and the workbook contains 1,809 active ion rows. Its values stayed outside the matched fit and require a culture and replicate-level analysis before a transfer claim. Tahoe uses a bounded reader for sparse raw tokens with the documented CLS marker removed. Replicate and dose joins retain the author sample key. The 100-cell reader test retained 38 sample/line groups in one sample and contained zero matched vehicles. [Cherkaoui source workbook](https://github.com/zamboni-lab/CCL180-analysis/tree/b9b1cdc6f3730e8924321cc1ed62530c348fc040/data) · [Tahoe schema](https://huggingface.co/datasets/tahoebio/Tahoe-100M) · [Tahoe aggregation receipt](metabolic-v8-results/tahoe-pipeline.json)

## Model and adaptation

Gene identity, log expression, within-sample gene rank, across-donor rank and observation masks remain distinguishable. The across-donor quantiles use fitting RNA only. Contextual embeddings are a separate additive input. The latent encoder performs full-gene cross-attention and further mixes latent tokens by self-attention. Human-GEM subsystem member embeddings softly condition some of the tokens. Other tokens are learned independently. The same target can retrieve both genes and latent states. The known-target ID is masked for withheld dependency targets so the query must use its gene and type descriptors. Query APIs also accept external chemical descriptors. The local benchmark did not establish unseen-compound or unseen-lipid prediction.

The initial local attention-only model exposed weak amplitude transfer. The revised direct branch adds target-conditioned signed projections of all measured RNA features and explicitly exposes measured cis evidence for resolved query anchors. The same revised branch is used in direct-only and combined arms. Robust heteroscedastic loss works on observed labels. The rank term operates only with at least eight measured donors for a target in the batch. Latent-only prediction has its own loss. Separately, a multimodal teacher learns to reconstruct measured held values from disjoint observed values, source labels and observed-modality masks. The frozen teacher supplies stop-gradient targets to an RNA-only predictor with trainable slot alignment and a variance term. Donor mismatch inside each assay is a control for information beyond the source.

The verified BulkFormer Latest release has 19,973 genes, width 768, a residual GCN and 12 Performer blocks. Input is natural log(TPM+1), with measured zero kept distinct from the -10 missing sentinel. The official forward uses all input positions before selecting contextual outputs. On one actual profile the output was `[1,19973,768]` with 16,667 observed features in the inherited RNA panel. Rank-8 query/value adapters in the last two blocks added 49,152 trainable parameters to 154,551,299 frozen parameters. All four adapter outputs received gradients. Frozen extraction, LoRA, partial and full adaptation are exposed by the local code. A sample-level PreBULK overlap inventory for the project assays remains unresolved. [BulkFormer release](https://github.com/KangBoming/BulkFormer) · [Verified adapter receipt](metabolic-v8-results/bulkformer-lora.json)

## Measured perturbation phase

The author’s K562 essential archive contains per-guide mean raw counts and filtered cell denominators. Multiplying by the denominators recovered integer sums within floating-point tolerance. Verified non-targeting core controls were pooled in the author’s recorded screen context. The algorithm summed counts before panel-normalized log CPM and reserved complete gene identities. Direct cis response was masked from the scored 512-gene panel. One recorded control context, 1,972 distinct targets and 414 held targets are the relevant sample units. The source cell count describes sampling depth. This pooled release does not preserve separable experimental batch labels for this analysis. [Replogle author release](https://doi.org/10.25452/figshare.plus.20029387) · [Preparation receipt](metabolic-v8-results/replogle-coverage.json)

An identity-based transition trained for 1,400 updates. A follow-up used training-fold coexpression descriptors and centered its response at the training mean for 1,600 updates. The follow-up reached cosine 0.1777 and RMSE 0.3831 on the held targets, compared with 0.1736 and 0.3826 for the training-mean response. All 1,558 fitting conditions contributed to both runs. These are measured RNA changes in one K562 screen. K562 appeared on the fitting side of the inherited multimodal split. [Identity transition](metabolic-v8-results/perturbation-identity.json) · [Coexpression transition](metabolic-v8-results/perturbation-coexpression.json)

## Matched local results

The three revised arms used the same 23 panels, 19,062 raw RNA inputs and 1,500 student updates each. Both latent-training routes used an independently fitted 800-step teacher. Each arm covered all 2,414 fitting RNA profiles. Evaluation shares each source's deterministic 64-target panel and its complete development donor set. Values are Spearman means across measured targets and then across each endpoint's sources.

| Arm | Abundance | Chronos | Protein | PRISM |
| --- | ---: | ---: | ---: | ---: |
| Tuned raw RNA Ridge | 0.230 | 0.182 | 0.417 | 0.061 |
| Target-conditioned non-latent | 0.048 | −0.003 | 0.399 | 0.061 |
| MetaQuery-JEPA | 0.023 | 0.006 | 0.399 | 0.066 |
| Perturbation-first MetaQuery-JEPA | 0.023 | 0.005 | 0.400 | 0.065 |

The perturbation-first and direct JEPA routes were nearly tied. The strongest result was protein prediction with explicit cis RNA. Withheld dependency labels and the fully read RNA input did not rescue dependency or abundance. For ProCan the local models had no gene anchors on the run's source-specific UniProt panel, and its score remained near zero while same-panel Ridge reached 0.423. Across observed validation values the teacher's MSE of 1.139 rose to 1.147 under same-assay donor mismatch. That indicates a small amount of donor-specific signal with the current masking task. Raw Ridge's CCLE abundance score was 0.413 overall and 0.197 within lineage, using qualifying strata. DepMap was 0.182 overall and 0.109 within lineage. These results are conditional on a single seed and the inherited development splits. [Matched comparison and parameter counts](metabolic-v8-results/matched-comparison.json) · [Ridge lineage metrics](metabolic-v8-results/raw-ridge.json)

The nested historical PDC000180 probe used 131 support and 37 query donors across 96 proteins. On frozen MetaQuery-JEPA features the score was 0.405 for raw cis, 0.454 for gene tokens, 0.374 for latent tokens and 0.547 for gene plus latent. Combining the matched direct arm's gene tokens with its untrained latent encoder gave 0.577. Combining the perturbation-first arm's gene and latent tokens gave 0.568. Tuned whole RNA Ridge reached 0.602 on the same donors. Penalties were tuned on support donors only. The untrained-latent control and whole-RNA Ridge limit what can be attributed to learned metabolic states. [JEPA transfer](metabolic-v8-results/jepa-transfer.json) · [Direct and untrained-latent control](metabolic-v8-results/direct-transfer.json) · [Perturbation-first transfer](metabolic-v8-results/perturb-first-transfer.json)

![Held-target RNA response learning curves and historical frozen protein transfer](metabolic-v8-results/functional-and-transfer.png)

## Reproduction

The local proof runs use width 64, 32 latent slots, two gene reads, two latent blocks and 19,062 observed-or-missing inputs. The revised student has 7,594,946 instantiated parameters and the training-only teacher has 5,073,025. Source-specific target embeddings account for 4,933,824 parameters of the query module, a remaining capacity imbalance. The timed Apple MPS forward/backward step used a genuine CCLE batch of eight with 40 query targets. It took 0.134 seconds at the median and reported 2,371 MiB of driver allocation after the step. This short profile excludes the teacher and upstream feature extraction. The two-profile CPU cache rehearsals completed for both official encoders. Source tables and checkpoints stay in the git-ignored `artifacts/v8` directory. The local suite passed 133 tests with 10 skipped. [Measured MPS profile](metabolic-v8-results/mps-profile.json) · [BulkFormer cache check](metabolic-v8-results/bulkformer-cache-probe.json) · [BulkRNABert cache check](metabolic-v8-results/bulkrnabert-cache-probe.json)

```bash
old=artifacts/v71/prepared-v2
root=/path/to/existing/project
raw=artifacts/v8/raw
assays=artifacts/v8/assays
python -m metacompass.v8_data --prepared "$old" --raw "$raw" --original "$root" --out "$assays"
python -m metacompass.v8_perturb prepare --input "$raw/replogle-author-raw-bulk.h5ad" \
  --axis "$old/manifest.json" --annotation "$root/data/raw/compass_gene_map.csv" --out artifacts/v8/perturb \
  --target-column gene_transcript --control non-targeting --cell-count-column num_cells_filtered \
  --replogle-author-averages
python -m metacompass.v8_perturb train --input artifacts/v8/perturb/conditions.npz \
  --out artifacts/v8/perturb/coexpression --device mps --updates 1600 --rna-reference "$old"
python -m metacompass.v8_train --prepared "$old" --gem "$root/data/v3" --added "$assays" \
  --out artifacts/v8/jepa-expanded --mode jepa --device mps --width 64 --heads 4 --latents 32 \
  --blocks 2 --batch 8 --targets 40 --teacher-updates 800 --updates 1500 --eval-every 500 --eval-targets 64
```

For the matched direct arm use `--mode direct`. For the perturbation-first arm supply the trained perturbation checkpoint through `--initialize`. The local comparison uses raw full-panel features. Passing `--context` binds a full frozen context cache. Passing `--inline-weights` binds the official checkpoint and the selected adaptation mode. Keep a complete source native RNA axis when preparing a new cached data pack.

The Slurm wrapper expects a private shared directory with `repo`, `prepared`, `assays`, `gem`, `packages`, the pinned BulkFormer source in `BulkFormer` and the release bundle in `weights`. The GPU wrapper records the allocated hardware. The following is the reproducible frozen feature route. The actual v8 evaluations above run locally.

```bash
export V8_HOME="$HOME/metacompass-v8"
cd "$V8_HOME"
mkdir -p logs
cache=$(sbatch --parsable -p h800_batch --output=logs/encode-%j.log repo/scripts/v8_train.sbatch \
  encode --weights "$V8_HOME/weights" --out "$V8_HOME/context" --batch 2 --projection 48)
fit=$(sbatch --parsable -p h800_batch --dependency="afterok:${cache%%;*}" --output=logs/fit-%j.log \
  repo/scripts/v8_train.sbatch train --context "$V8_HOME/context" --out "$V8_HOME/runs/jepa" \
  --width 192 --heads 6 --latents 96 --blocks 4 --batch 12 --updates 1800)
squeue -j "${cache%%;*},${fit%%;*}"
sacct -j "${cache%%;*},${fit%%;*}" --format=JobID,State,Elapsed,MaxRSS,ExitCode
```

For interrupted student jobs add `--resume` to the same arguments. Full upstream training, multi-seed confirmation, calibrated uncertainty, complete chemical-response training and unseen-lipid evaluation remain open.
