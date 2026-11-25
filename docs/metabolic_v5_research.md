# MetaCOMPASS v5 biochemistry-aware metabolic representation research

Run date 2026-11-20. This work starts from the open v4 branch at `42eb626` and is implemented on `research/metabolic-foundation-v5`.

## Conclusion

V5 replaces the capped reaction neighborhood with end-to-end trainable gene, reaction, and metabolite states over the full Human-GEM network. The model uses GPR rules, compartment-specific metabolite species, stoichiometric ports, reaction direction, and a metabolite query head. It trains on study-ranked CAMP and CCLE pairs, while retaining a matched Ridge residual anchor.

The full graph is trainable, but the experiments do not show a stable predictive contribution from its biochemical topology. On six locked CAMP cohorts, the three-seed real-graph model averages 0.0732 full-panel and 0.0890 graph-mapped study-median Spearman. Ridge averages 0.0713 and 0.0856. The small point differences have study-level paired bootstrap intervals spanning zero. Real, typed-port-shuffled, randomized, GPR-shuffled, GPR-removed, generic, and RNA-only models cluster closely. The best external point estimate is the v4 RNA-initialized model at 0.0754 full-panel, with uncertainty that includes Ridge.

Extending supervised fitting from 8 to 24 epochs increased the real-graph development estimate from 0.02607 to 0.02728. A randomized graph reached 0.02747 under the same 24-epoch protocol. The v4 RNA-initialized RNA-only model reached 0.02848. These later development results have no corresponding locked external evaluation.

The evidence supports the value of paired metabolomics labels for a study-aware predictor. It does not establish that Human-GEM connectivity improves prediction or that RNA-derived states are measured metabolic flux.

## Research questions

The v3/v4 results left several competing explanations. The v3 local channels were weak relative to the global RNA representation, and a real graph did not outperform degree-matched controls on the retrospective UnitedMet benchmark. V4 increased graph coverage and separated assay-local and global features, but its real-graph gains over Ridge and randomized controls remained uncertain. A CCLE-trained paired adapter had the strongest retrospective UnitedMet point estimate, though it still lacked a new-cohort evaluation. The v4 findings and prior comparisons are preserved in [the v4 report](metabolic_v4_research.md).

V5 tested four explanations.

| Hypothesis | V5 test | Result |
|---|---|---|
| Cropping removed useful chemistry | Compile all Human-GEM reactions and species without the v3 cap | Full graph is differentiable, with no detectable transfer advantage over matched topologies |
| GPR and reaction ports contribute beyond RNA | Compare real, port-rewired, GPR-permuted, no-GPR, randomized, and generic controls | Development and external estimates are tightly clustered |
| The shared RNA representation needs direct metabolite supervision | Fine-tune a shared encoder against study-ranked paired outcomes and compare RNA-only, untrained, and v4-initialized controls | Small development improvements, with v4 initialization strongest by point estimate |
| More optimization steps were needed | Repeat the four main development modes through 24 epochs | Real and randomized graphs improve similarly, while RNA-only does not improve |

## Data and evaluation

Transcriptomes are ranked within each sample, making inputs less sensitive to monotone platform-scale transformations. Metabolite values are ranked within the source study, and CCLE values within lineage. The model predicts these relative ranks, not absolute concentrations. Missing labels are masked. Intensities from different assay platforms are never concatenated as a common numeric scale.

Target identity uses the available Metabolon identifiers, validated chemical identifiers, and unique name mappings. Ambiguous records retain cohort-local identities. The supervised panel contains 1,257 target identities. Of these, 486 meet the training support rule of at least eight measurements across at least two sources, and 253 of those supported targets map to Human-GEM.

| Split | Cohorts | Eligible samples | Use |
|---|---|---:|---|
| Development | CAMP PRAD, ICC, DLBCL, BRCA1 | 300 | Four leave-one-study-out folds |
| Development | CCLE non-Lung | 727 | Paired training and Ridge/RF fitting |
| Locked external | CAMP COAD, HCC, HurthleCC, OV, PDAC, ccRCC1 | 223 | Scored after model, epochs, inputs, and forecast hashes were locked |
| Excluded | CAMP BRCA2 | 0 eligible of 18 candidates | All candidates were excluded for donor overlap with the RNA pretraining cohort |
| Reserved | CAMP GBM and CCLE Lung | Not scored | GBM cross-release donor identity remains unresolved. CCLE Lung outcomes were not opened |

The audited development split manifest is included in [the confirmation artifacts](metabolic-v5-results/development-confirmatory/sample_manifest.json). Its hash is in the selection and lock records. CAMP external assay-availability masks were visible during the initial data audit. Numeric external outcomes were kept behind the scoring stage until the input manifest matched and the 70 config, selection, pretraining, checkpoint, random-forest, and forecast file hashes had been verified. The previously observed UnitedMet results remain retrospective and were not used for v5 selection.

The primary metric is the median per-metabolite Spearman within each study, followed by an equal-weight mean across studies. The full panel includes every training-supported target. The mapped panel additionally requires a Human-GEM mapping. Confidence intervals use 300 paired resamples of samples within each study. They describe resampling uncertainty for the observed cohorts and do not estimate variation across future studies.

## Model and training

The biochemical encoder in [the v5 model](../models/metabolic_v5.py) holds trainable states for genes, 12,748 reactions, and 8,374 compartment-specific species. It parses Boolean GPR rules, projects expression-conditioned gene evidence to reactions, and exchanges reaction and metabolite states across 54,325 substrate/product ports. Port coefficients encode stoichiometry. Reaction bounds supply direction masks. Two exchange blocks update reaction and metabolite states. The metabolite query head combines a global RNA representation with mapped local metabolite states. The full real-graph checkpoint has 824,418 parameters, including the frozen RNA observed-weight matrix. Training and scoring are in [v5_experiment.py](../metacompass/v5_experiment.py), data assembly in [v5_data.py](../metacompass/v5_data.py), and RNA pretraining in [v5_pretraining.py](../metacompass/v5_pretraining.py).

The RNA encoder is a 48-dimensional residual encoder. V5 pretraining masks 30% of measured genes and reconstructs within-sample expression ranks. It uses 8,234 fitting and 619 validation profiles over 3,793 genes, with 552,481 RNA encoder parameters. The three-seed 8-epoch pretraining validation loss fell from a mean of 0.07134 at epoch 1 to 0.00895 at epoch 8. A 24-epoch extension reached 0.00619, with the seed-specific best checkpoints at epochs 24, 24, and 23. RNA reconstruction continued to improve while metabolite transfer did not consistently improve.

Supervised fitting uses equal source updates, batches of eight, three updates per source per epoch, and seeds 3019, 7133, and 9419. The objective combines Huber error on a cross-fitted Ridge residual, a within-source correlation term, and pairwise rank loss. The Ridge anchor is refit from development labels for each locked forecast. A paired-shuffle control permutes target rows within source groups. Since its Ridge anchor is shuffled too, this control measures dependence of the full pipeline on correct pairings. It does not isolate neural representation learning from the Ridge anchor.

The graph ablations use matched data, seeds, model dimensions, optimizer, and development-selected epoch budgets. Typed port rewiring preserves port role and reaction class strata. GPR shuffling permutes genes within occurrence-degree strata. The no-GPR model removes Boolean gene-reaction assignments. The generic model uses anonymous input slots. RNA-only and v4-pretrained controls remove graph-based prediction paths.

## Development results

The 8-epoch, three-seed confirmation reports the mean leave-one-CAMP-study-out Spearman at each mode's development-selected epoch. Ridge alpha 256 was selected in the same folds. The random forest baseline uses the same split and target support.

| Model | Epoch | Full panel | Mapped panel |
|---|---:|---:|---:|
| Ridge, alpha 256 | — | 0.02612 | 0.01739 |
| Random forest | — | 0.00537 | 0.01428 |
| Real Human-GEM | 8 | 0.02607 | 0.01961 |
| Typed ports shuffled | 8 | 0.02618 | 0.01959 |
| GPR shuffled | 8 | 0.02604 | 0.01962 |
| No GPR | 8 | 0.02600 | 0.01962 |
| Randomized graph | 8 | 0.02613 | 0.01967 |
| Generic graph | 8 | 0.02612 | 0.01933 |
| RNA-only, v5 initialization | 8 | 0.02638 | 0.01837 |
| RNA-only, v4 initialization | 8 | 0.02743 | 0.01929 |
| Real graph, untrained RNA | 6 | 0.02638 | 0.01744 |
| RNA-only, untrained RNA | 3 | 0.02621 | 0.01847 |
| Pair-shuffled pipeline | 1 | -0.00398 | -0.00032 |

Most graph and trained-RNA modes selected the terminal 8-epoch budget. That observation motivated the fixed four-mode, 24-epoch development-only extension.

| 24-epoch development candidate | Selected epoch | Full panel | Mapped panel |
|---|---:|---:|---:|
| Real Human-GEM | 24 | 0.02728 | 0.02008 |
| Randomized graph | 24 | 0.02747 | 0.02012 |
| RNA-only, v5 initialization | 6 | 0.02621 | 0.01799 |
| RNA-only, v4 initialization | 19 | 0.02848 | 0.02457 |
| Ridge, alpha 256 | — | 0.02612 | 0.01739 |

The real graph's 24-epoch estimate is 0.00019 below the randomized graph. The v4-initialized RNA-only candidate is highest on these repeatedly used development folds. The 24-epoch experiment was launched after the initial external score was produced. It used development labels only and has not been externally evaluated. The locked 8-epoch external table below therefore applies to that earlier, fully frozen candidate set.

Full per-epoch scores, target-level Spearman values, Ridge selection, random-forest results, and 24-epoch curves are preserved under [the result bundle](metabolic-v5-results/). Earlier one-seed screening runs are included under `metabolic-v5-results/screens/` and are marked exploratory in their selection records.

## Locked external results

Six CAMP studies contributed 223 identity-audited samples. Each neural result is shown as the mean of its six study medians, with standard deviation across the three seed-specific macro scores. Ridge and random forest have one fit per lock. The mapped panel is predefined from the Human-GEM registry.

| Model | Full panel | Mapped panel |
|---|---:|---:|
| RNA Ridge | 0.0713 | 0.0856 |
| Random forest | 0.0475 | 0.0608 |
| Real Human-GEM | 0.0732 ± 0.0009 | 0.0890 ± 0.0007 |
| Typed ports shuffled | 0.0731 ± 0.0006 | 0.0888 ± 0.0006 |
| GPR shuffled | 0.0731 ± 0.0008 | 0.0889 ± 0.0006 |
| No GPR | 0.0732 ± 0.0010 | 0.0887 ± 0.0008 |
| Randomized graph | 0.0731 ± 0.0006 | 0.0889 ± 0.0007 |
| Generic graph | 0.0736 ± 0.0005 | 0.0875 ± 0.0005 |
| RNA-only, v5 initialization | 0.0728 ± 0.0002 | 0.0888 ± 0.0009 |
| RNA-only, v4 initialization | 0.0754 ± 0.0035 | 0.0887 ± 0.0031 |
| Real graph, untrained RNA | 0.0735 ± 0.0031 | 0.0885 ± 0.0016 |
| RNA-only, untrained RNA | 0.0723 ± 0.0020 | 0.0877 ± 0.0017 |
| Pair-shuffled pipeline | -0.0064 ± 0.0113 | -0.0045 ± 0.0029 |

The results cover 1,417 full-panel and 908 mapped-panel study-target scores across the six cohorts. The full per-study table includes the sample count, scored target count, and study median for every model. The per-metabolite file includes canonical name, identity key, measurement support, and Spearman. Paired bootstrap output includes both comparisons to Ridge and matched real-graph contrasts.

| Study | Samples | Ridge | Real graph | Randomized graph | RNA-only v5 | RNA-only v4 |
|---|---:|---:|---:|---:|---:|---:|
| COAD | 37 | 0.0993 | 0.1060 | 0.1062 | 0.1033 | 0.1075 |
| HCC | 54 | 0.1224 | 0.1189 | 0.1185 | 0.1187 | 0.1278 |
| HurthleCC | 28 | 0.0701 | 0.0713 | 0.0713 | 0.0708 | 0.0683 |
| OV | 45 | 0.0374 | 0.0412 | 0.0412 | 0.0392 | 0.0445 |
| PDAC | 27 | 0.0585 | 0.0635 | 0.0635 | 0.0672 | 0.0683 |
| ccRCC1 | 32 | 0.0400 | 0.0384 | 0.0378 | 0.0379 | 0.0359 |

Across full-panel study medians, real graph exceeds Ridge by 0.00194 and v4-initialized RNA-only exceeds Ridge by 0.00412. The 95% within-study bootstrap interval includes zero for all 18 seed-by-study comparisons for each three-seed candidate versus Ridge. Ten of 18 pair-shuffled versus Ridge full-panel intervals fall below zero. Intervals do not account for between-study uncertainty or multiple comparisons.

## Biological structure and interpretation

The predeclared graph contrasts directly address the central hypothesis. On external full panels, real graph averages 0.07321, randomized graph 0.07307, and generic graph 0.07358. On mapped panels, they average 0.08900, 0.08892, and 0.08752. The real-versus-randomized point difference is 0.00014 full-panel and 0.00007 mapped. For every real-versus-topology or RNA comparator, all 18 study-by-seed intervals cross zero on both panels. Real graph exceeds the pair-shuffled pipeline in 11 of 18 full-panel and 10 of 18 mapped-panel intervals. The real graph is not consistently the top structure. Matched paired bootstrap intervals for topology and GPR contrasts are available in `metabolic-v5-results/external/paired_bootstrap.csv`.

The representation has learnable states and finite gradients on the biochemical path, as tested in `tests/test_metabolic_v5.py`. That establishes implementation-level trainability. The predictive ablations do not show that the curated reaction topology contributes beyond RNA features, source pairing, or generic model structure. Metabolite abundance ranks cannot identify reaction flux or causal biochemical mechanisms.

The pairing control is intentionally interpreted at the whole-pipeline level. It shuffles the Ridge anchor along with neural supervision, so its performance loss confirms the need for sample correspondence in this pipeline. It cannot attribute the difference specifically to learned neural representations. The v4 paired-adapter result remains retrospective and uncertain, and is not promoted as an independently validated mechanism.

No published predictor is reported as a numeric comparator here because the available external papers use different cohorts, analyte panels, split protocols, and input access. The matched Ridge, random forest, RNA-only, v4-initialized, graph, and pairing controls use the same v5 cohorts and fixed evaluation path. The historical UnitedMet and v4 comparisons are documented separately and remain retrospective.

## Scoring audit and limitations

The first post-lock score attempt returned an empty macro because the scorer treated flattened `model__study` archive keys as model names. It did not yield valid results. The key parsing was corrected, a regression test was added, and the scores reported here come from a full rerun against the same hashed forecasts. Canonical metabolite names and paired graph-control intervals were added to that rerun. No weights, configuration, or locked prediction bytes changed.

The current external evidence is limited to six CAMP cohorts and 223 eligible samples. BRCA2 was fully excluded after the donor audit. CAMP GBM was not scored because donor linkage across releases remains unresolved. CCLE Lung stayed unopened. External assay masks were partly visible during the initial audit, numeric outcomes were not available to model selection, and all numeric CAMP external values were scored only after the lock. The development folds and historical UnitedMet scores have been repeatedly observed. The 24-epoch supervised candidates remain development-only.

The median Spearman results concern study-ranked abundance proxies. They are not absolute concentration predictions. The external confidence intervals resample patients within each observed study. Six cohorts do not provide a precise estimate of future-cohort variance.

## Reproduction and artifacts

The run used Python 3.12, PyTorch 2.10.0, and CPU training. MPS was unavailable in the active v5 environment. CUDA was not used. Prepare the processed Human-GEM, CAMP, CCLE, and leakage-audited RNA corpus using the v3 benchmark and training instructions before running the commands. Fresh output directories are required for the RNA pretraining commands.

```bash
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export VECLIB_MAXIMUM_THREADS=2

python -m metacompass.v5_pretraining --output artifacts/metabolic-v5/pretraining
python -m metacompass.v5_pretraining \
  --config configs/metabolic_v5_pretraining_24.json \
  --output artifacts/metabolic-v5/pretraining-24

python -m metacompass.v5_experiment \
  --data data/v3 \
  --v4-pretraining docs/metabolic-v5-results/pretraining-v4 \
  develop \
  --output artifacts/metabolic-v5/development-confirmatory \
  --modes real ports_shuffled gpr_shuffled no_gpr randomized generic \
    rna_only rna_v4_pretrained real_untrained_rna rna_untrained paired_shuffled \
  --seeds 3019 7133 9419 \
  --epochs 8

python -m metacompass.v5_experiment \
  --data data/v3 \
  --v4-pretraining docs/metabolic-v5-results/pretraining-v4 \
  lock \
  --development artifacts/metabolic-v5/development-confirmatory \
  --output artifacts/metabolic-v5/locked

python -m metacompass.v5_experiment \
  --data data/v3 \
  --v4-pretraining docs/metabolic-v5-results/pretraining-v4 \
  score \
  --lock-dir artifacts/metabolic-v5/locked \
  --output artifacts/metabolic-v5/external

python -m metacompass.v5_experiment \
  --data data/v3 \
  --v4-pretraining docs/metabolic-v5-results/pretraining-v4 \
  develop \
  --output artifacts/metabolic-v5/development-24epoch \
  --modes real randomized rna_only rna_v4_pretrained \
  --seeds 3019 7133 9419 \
  --epochs 24 \
  --skip-random-forest

python -m pytest -q
```

The [result bundle](metabolic-v5-results/) contains the exact lock, 32 MB forecast archive for 35 predictors across six studies, per-study and per-metabolite outputs, 300-resample paired intervals, development and pretraining curves, identity-audited sample manifests, and checkpoint hashes. Its [artifact digest list](metabolic-v5-results/artifact_sha256.txt) records each included file. The bundle includes all three locked real-graph model checkpoints, v4 RNA initialization checkpoints, and 8- and 24-epoch RNA pretraining checkpoints. The other locked ablation checkpoint hashes and random-forest model hash are recorded in `locked/lock.json`; their regenerated weights remain in the ignored local `artifacts/metabolic-v5/` directory. External outcome hashes and score-file hashes are in `external/score_manifest.json`.

Key references include [UnitedMet](https://doi.org/10.1038/s43018-025-00943-0), [CAMP](https://doi.org/10.1038/s42255-023-00817-8), [Human1](https://doi.org/10.1126/scisignal.aaz1482), and [Human-GEM v2.1.1](https://github.com/SysBioChalmers/Human-GEM/releases/tag/v2.1.1).
