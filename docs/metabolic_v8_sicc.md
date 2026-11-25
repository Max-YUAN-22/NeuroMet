# MetaCOMPASS v8 H800 training and perturbation follow-up

The expanded formal comparison and later architecture search use the separate [H800 search workflow](metabolic_v8_search.md).

This follow-up starts from the PR #23 local prototype. The H800 runs use the inherited donor-disjoint development protocol. The previously scored cohorts and the reserved CPTAC protein study are outside the new training selection.

## Official BulkFormer in the student

The student invokes the official native forward pass with the 19,973-gene input axis and the pinned Latest checkpoint. It aligns native gene embeddings back to the 19,062-position model input and takes a reproducible 768-to-96 projection. The expression embedding and gene observation mask remain separate. Four rank-8 adapters in the last two Performer blocks update jointly with the student. The frozen teacher is available during training. The student's inputs at inference remain RNA and the requested target descriptors. [BulkFormer source revision](https://github.com/KangBoming/BulkFormer/tree/cec8b90587691341f44e9ac6b46ce18c82c60bcd)

| H800 batch | Median student optimizer step | Profiles/s | Peak allocated | Peak reserved |
| --- | ---: | ---: | ---: | ---: |
| 2 | 0.159 s | 12.61 | 5.87 GiB | 6.63 GiB |
| 4 | 0.295 s | 13.56 | 10.73 GiB | 11.61 GiB |
| 8 | 0.572 s | 13.98 | 20.43 GiB | 22.59 GiB |

Job `28790` profiled a 192-wide student with 128 latent slots, four latent blocks, 192 targets per batch and BF16 autocast. It used 154,551,299 released parameters plus 49,152 adapter parameters and measured nonzero gradients in all four adapter output projections. This short profile used the student optimizer and a real CCLE batch. The formal multimodal training loop adds teacher alignment and periodic full development scoring. Two native BF16 eval passes on the same input differed by 0.00214 feature RMSE, so the profile establishes numerical repeatability only to that observed precision. The frozen cache independently extracted all 3,231 inherited RNA profiles in 234 seconds. It retains 16,881 matched gene positions at 96 features per gene. [H800 profile](metabolic-v8-results/sicc/h800-profile.json) · [Frozen cache receipt](metabolic-v8-results/sicc/h800-cache.json)

The first inline joint fit starts on the 20 inherited panels and 2,414 fitting profiles. The first scheduler segment and its continuation share a 5,600-update schedule and resume optimizer state. Development evaluation runs every 400 updates. After 2,800 updates the fit can stop after three evaluations without a meaningful improvement. Selection takes the mean of task-level Spearman scores, with equal panel weight within each task. This allocation can be extended after reviewing the curves. The full model, direct model and perturbation initialization use the same width, query heads, BulkFormer checkpoint, LoRA layers, and train/development panels for the expanded comparison. `--matched-sampling` separates teacher token sampling from student batch and target draws.

Job `28798` completed 800 joint student updates and visited all 2,414 fitting profiles. It processed 13.70 profiles per second in the optimization loop with 20.46 GiB peak allocated. At the first checkpoint the four initially zero LoRA output matrices had norms of 0.01245, 0.18413, 0.02592 and 0.16796 for the layer 10 query, layer 10 value, layer 11 query and layer 11 value, respectively. The loss moved from 0.6573 at 400 updates to 0.6248 at 800. Continuation jobs `28803` and `28797` share the original optimizer schedule.

| Inherited panels at 800 H800 student updates | Protein Spearman | Abundance Spearman | Dependency Spearman | Profiles/s |
| --- | ---: | ---: | ---: | ---: |
| BulkFormer + MetaQuery-JEPA (`28798`) | 0.4098 | 0.0397 | 0.0085 | 13.70 |
| BulkFormer + direct, no latent state (`28800`) | 0.4115 | 0.0467 | 0.0099 | 14.87 |

Both jobs used the same inherited panels, official weights, development target panels, learning-rate schedule and seed. Legacy teacher draws share the sampling generator in this early pair, so batch sequences can differ. The early point estimates favor the direct arm on this one seed. The expanded three-arm run still needs the added assay and Tahoe inputs on SICC. [Joint learning curve](metabolic-v8-results/sicc/core-jepa-learning.json) · [Direct learning curve](metabolic-v8-results/sicc/core-direct-learning.json)

Job `28803` restored the full model at 800 updates and completed 1,600. Its development Spearman reached 0.0946 for abundance and 0.0242 for dependency, with protein at 0.4015. Follow-up jobs `28797` and `28804` both completed normally. The original early-stopping rule ended JEPA at 4,400 and Direct at 5,200. Both covered 2,414 fitting RNA profiles. The new 23-panel comparison uses a full fixed 5,600-update schedule for all three arms.

| Inherited panels, common 4,400-update checkpoint | Protein Spearman | Abundance Spearman | Dependency Spearman |
| --- | ---: | ---: | ---: |
| BulkFormer + MetaQuery-JEPA | 0.4020 | 0.1086 | 0.0442 |
| BulkFormer + Direct | 0.4056 | 0.1372 | 0.0396 |

Direct had the higher metabolite-abundance point estimate, and JEPA had the higher dependency point estimate. The comparison uses one seed and inherited panels. The expanded comparison binds its student sampling separately from the teacher. [Final inherited JEPA curve](metabolic-v8-results/sicc/core-jepa-learning.json) · [Final inherited Direct curve](metabolic-v8-results/sicc/core-direct-learning.json)

## Added functional panels

| Panel | Fitting donors | Development donors | Supported targets | Exact gene anchors |
| --- | ---: | ---: | ---: | ---: |
| ProCan DIA | 402 | 139 | 6,263 | 5,055 |
| CCLE TMT | 217 | 65 | 11,588 | 10,615 |
| PRISM extended primary | 546 | 172 | 6,789 | 4,302 |

The panels bind their canonical row mappings to the inherited corpus manifest. ProCan uses unambiguous UniProt-to-symbol assignments from the deposited TMT annotation. PRISM uses exact reported target symbols. PRISM remains a viability endpoint. The three panels are prepared locally and require the authorized private SICC inputs for a joint GPU fit. [Assay coverage](metabolic-v8-results/sicc/assay-coverage.json)

## Tahoe vehicle matching and measured response learning

The author release for plates 1, 3 and 7 supplied 13,693 eligible single-compound observations with dose metadata. Of these, 13,425 had a same-Cellosaurus, same-plate DMSO reference with at least 30 vehicle cells and all selected control features. The 147 reference contexts had a median of 1,857 vehicle cells. Labels are the published linear-normalized treatment-minus-vehicle means. The first training run used 10,409 fitting conditions across 38 lines and 3,016 held conditions across 11 lines. It used 183 compounds, two doses, 1,717 control genes and 512 output genes selected by fitting-fold variance. The holdout tests new cell lines for known compound-dose combinations. The observations are aggregate condition profiles. [Tahoe response release](https://huggingface.co/datasets/tahoebio/tahoe-de-rhaister/tree/c7963cf334bec0683225d41c9586d900ca6303a2) · [Tahoe source metadata](https://huggingface.co/datasets/tahoebio/Tahoe-100M/tree/349e2a55f5538a3e73b32a06c6bdd8e9e87011e8) · [Matching receipt](metabolic-v8-results/sicc/tahoe-coverage.json)

After 2,500 updates the neural residual predicted held-line responses with RMSE 0.06226 and mean cosine 0.4877. The training-only compound-dose mean reached RMSE 0.06182 and cosine 0.5039. The zero-change baseline had RMSE 0.06905 and cosine zero. The neural residual's held-line cosine after subtracting the compound-dose mean was 0.0111. The transfer split excludes 11 Tahoe lines linked to held downstream DepMap donors and one line without an unambiguous alias. It retains 7,390 fitting conditions from 27 lines, and 6,035 held conditions from 22 lines. The perturbation checkpoint carries the downstream corpus digest for use in the matched comparison. [Tahoe learning curves](metabolic-v8-results/sicc/tahoe-learning.json) · [Transfer split](metabolic-v8-results/sicc/tahoe-transfer-coverage.json)

On that transfer split, the 3,200-update neural residual reached RMSE 0.05903 and mean cosine 0.4724. The fitting compound-dose mean reached 0.05891 and 0.4760. Under the same split, a ridge residual on 16 whitened control RNA principal components reached 0.05851 and 0.4865. Its penalty was selected with ten fitting lines reserved for inner selection. A paired line-level bootstrap for the change in equal-line-weight MSE gave an interval of −0.0000623 to −0.0000328. This shows the control contains some usable context for these plates and known treatments. [Transfer training curve](metabolic-v8-results/sicc/tahoe-transfer-learning.json) · [Conditional ridge baseline](metabolic-v8-results/sicc/tahoe-transfer-ridge.json)

## Replogle error diagnosis

The author K562 screen yields 1,558 fitting and 414 held targets against one pooled control context. The held set has a median of 121 treated cells per target. The mean response reduces MSE by 2.98% against zero change. Its RMSE rises from 0.30413 for targets with at least 100 cells to 0.49968 below 100 cells. This association is compatible with sampling noise and differences in response amplitude or guide efficacy. The available aggregate counts cannot separate those effects. [Author archive](https://doi.org/10.25452/figshare.plus.20029387) · [Diagnostic data](metabolic-v8-results/sicc/replogle-diagnostic.json)

The revised check adds a shrunken response from 32 neighboring fitting targets to the fitting mean. Neighbors use training-only RNA coexpression and shared Human-GEM modules. Neighbor count and shrinkage were selected on an inner split of fitting targets. On the fixed held targets it achieved RMSE 0.38102 versus 0.38263 for the fitting mean and 0.38312 for the prior neural transition. The paired target-resampling interval for the MSE difference versus the mean was −0.00226 to −0.00032. The interval describes this one screen. [Nested-fit results](metabolic-v8-results/sicc/replogle-diagnostic.json) · [Prior neural transition](metabolic-v8-results/perturbation-coexpression.json)

The released STATE Tahoe configuration uses sets of 512 individual cells, a learned residual, four transformer layers and an energy-distance objective over cell sets. GEARS uses fitted coexpression for its output gene graph and a Gene Ontology graph for extrapolation to held perturbations. The pooled Replogle archive offers no individual-cell distributions or batch-specific control sets for recreating STATE's distributional objective. Rotating among held perturbation identities with one shared background also gives no training signal for a cell-context interaction. These protocol differences motivate the measured-mean baseline and the shrinkage test. [STATE Tahoe configuration](https://github.com/ArcInstitute/state/blob/9bbfe78a434a55205e4de834e1ea99f85f7a3add/src/state/configs/model/tahoe_best.yaml) · [STATE transition code](https://github.com/ArcInstitute/state/blob/9bbfe78a434a55205e4de834e1ea99f85f7a3add/src/state/tx/models/state_transition.py) · [GEARS methods](https://www.nature.com/articles/s41587-023-01905-6) · [Replogle mean and linear benchmarks](https://www.nature.com/articles/s41592-025-02772-6)

## Expanded H800 comparison configuration

All three arms share these training arguments and evaluate at the same update numbers. Give each arm a private output directory. The Tahoe checkpoint must carry the matching downstream donor exclusion digest. The added assay directory must contain the coverage ledger and all three joined matrices.

```bash
stage="${V8_HOME:-$HOME/metacompass-v8}"
common=(--inline-weights "$stage/weights" --context-projection 96 --matched-sampling
  --width 192 --heads 6 --latents 128 --blocks 4 --batch 8 --targets 192
  --updates 5600 --schedule-updates 5600 --minimum-updates 2800 --patience 3
  --eval-every 400 --eval-targets 128 --teacher-updates 800 --lr .00035 --seed 3019 --resume)
runner="$stage/repo/scripts/v8_train.sbatch"
sbatch -p h800_batch --time=01:35:00 --output="$stage/logs/expanded-jepa-%j.log" "$runner" train "${common[@]}" --mode jepa --out "$stage/runs/expanded-jepa-3019"
sbatch -p h800_batch --time=01:35:00 --output="$stage/logs/expanded-direct-%j.log" "$runner" train "${common[@]}" --mode direct --out "$stage/runs/expanded-direct-3019"
sbatch -p h800_batch --time=01:35:00 --output="$stage/logs/expanded-tahoe-%j.log" "$runner" train "${common[@]}" --mode jepa --initialize "$stage/runs/tahoe/perturbation.pt" --out "$stage/runs/expanded-tahoe-3019"
```

SICC allowed two active or queued H800 jobs for the current account. Submit the remaining arm as a slot opens. To use a short first window, lower `--updates` while retaining `--schedule-updates`. The next job can resume the same arm and increase `--updates`.
