# MetaCOMPASS v7.1 full-resolution metabolic post-training

v7.1 retains the v7 physical network and the pinned BulkRNABert upstream. It adds sample-dependent biochemical routing, a compartment-aware cofactor bus, bidirectional hierarchy, CPTAC enzyme calibration, and two supervised development endpoints. The evaluation uses previously acquired research material. All scores in this report are development or historical transfer results.

## What the existing v7 pilot established

The v7 comparison used 48 fitting and 16 development donors, seed 3019, with the same typed CCLE and Chronos identities across tasks. The masked Smooth L1 objectives were added. AdamW used learning rate 0.0015, weight decay 0.015, batch size four and gradient clipping at 2. Eight epochs produced 96 updates. The panel had 28 abundance targets, including 20 GEM-mapped and eight unsupported targets, and 32 dependency targets. The true graph ended with training loss 0.433, down from 0.817 at the first epoch. There was no validation loss trajectory or weight-drift test.

Both frozen models used the same upstream transcriptome and the same GEM-aligned `[B,2870,256]` contexts, with 2,670 exact vocabulary matches. The readouts differed. The frozen non-graph arm used a pooled abundance head and a direct gene dependency head. The graph arm used mapped species for abundance and routed reaction states back to genes for dependency, without a direct gene skip. Raw Ridge used wider RNA features. The true graph scored 0.313 on abundance and 0.012 on dependency, compared with 0.204 and 0.010 for rewiring, 0.387 and 0.009 for Ridge, and 0.390 and 0.106 for frozen non-graph RNA. These differences do not isolate topology or establish convergence.

The v7 expressive configuration used width 128, message width 64, six blocks and FFN width 256. Its biochemical blocks had 1,182,720 parameters. It already had separate static identities and zero-preserving dynamic features, four typed sparse routes, 146 subsystems and eight concepts. Its bounded hierarchy projected back into local states. The biochemical gates operated after receiver aggregation. The specific changes in v7.1 address the missing edge-level interactions and direct dependency skip while extending the existing hierarchy. [v7 prototype and source inventory](metabolic_v7_prototype.md) · [Archived v7 results](metabolic-v7-prototype-results.json)

## Architecture and numerical contracts

- **Chemistry.** The physical `S` and bounds retain all 12,748 reactions and 8,374 compartment-specific species. The neural routes preserve forward consumption, forward production, reverse consumption and reverse production, using `log1p(abs(S))` before receiver normalization. For each typed edge the gate is `0.25 + 0.75 * mean(source_factor * destination_factor)`. The factors are sigmoid projections of endpoint dynamics, separate static identities and reaction availability. The sparse implementation distributes the exact rank-factor product over sparse matrix multiplications. It never materializes a wide per-edge feature tensor.
- **Enzymes.** A gene tower produces a contextual state and a separate scalar. Stage A supervises the scalar directly as standardized relative protein signal and learns a cis contextual correction. The exact GPR tree computes min for AND and max for OR on interval endpoints. A missing input supplies `[0,1]`. An explicit KO supplies `[0,0]`, removes that gene's dynamic input, and eliminates outgoing reaction evidence when the full GPR resolves to zero. A zero TPM alone remains a measured RNA entry. Availability is a relative latent covariate.
- **Cofactors.** Core routes cofactors through four separately projected directional lanes. Cofactor species interact only within their family and compartment, or across compartments with a signed transport route for the same parent. Lane contributions are available for inspection. A bounded, incidence-masked residual writes back to reactions and the original cofactor species axes receive their bus states. This lets cofactor-only reactions receive context. The cofactor states and routing weights are neural features.
- **Hierarchy.** Reaction and ordinary metabolite states pool into the release-derived subsystems, then into eight curated broad concepts. Concept attention writes back to subsystems and bounded multiplicative updates modulate the original local states. With zero gene dynamics, the gene, reaction, species, bus, subsystem and concept dynamics stay zero even when static identities and domain IDs vary.
- **Observation heads.** Abundance has a direct contextual anchor shared by the matched non-graph arm. Confirmed analytes can additionally read their compartment-aware species states. Ambiguous and unmapped analytes use the anchor. Dependency predictions expose the direct contextual target gene and the graph residual as separate outputs. Their component scores are readout diagnostics from the joint fit. The optional virtual KO recomputes the full graph under fixed frozen transcriptome context. Its result is a model contrast. It contributes no supervised KO term in this run. The exchange head retains eligible Human-GEM reaction ports. The historical 11-line NCI-60 join remains outside training until the RNA/flux cultures can be verified.
- **Controls.** Lite uses `d=96, m=32, L=2` with attenuated currency inputs. Core uses `128,48,3` with bus and hierarchy. Strong uses `192,64,4`. The matched non-graph arm has Core width, the same calibrated tower and the same direct head initialization. Core rewiring permutes ordinary species among identical compartment and four-role degree signatures, preserving reaction degrees, species degrees, physical S, GPR, bus, hierarchy and parameter count. Its result estimates the contribution of ordinary ports conditional on the rest of the architecture.

## Cohorts and evaluation

The prepared corpus comprises 3,231 distinct RNA profiles and 3,222 canonical donors. DepMap has 907 eligible donors with 706 fitting and 201 development rows, using released PatientID aliases for grouping. The prepared CCLE profiles overlap 526 DepMap ModelIDs. The shared donor fold is assigned before all endpoint fits. Abundance uses native values from CCLE (553 fit / 174 development), DLBCL (47 / 15) and FUSCC (206 / 52). Among 1,211 fit-supported analytes, 323 have confirmed singleton chemical identity, 42 have ambiguous or discordant evidence, and 846 are unmapped or unresolved. The pooled cross-source support rule accepts 188 targets. Per-source masks retain eligible study-specific targets. The microarray and iPOP plasma outcomes stay outside this pooled experiment. No previously opened external test cohorts were promoted to blind use.

CPTAC expanded from the 94-case anchor to 1,635 cases across 16 calibration studies, with 1,296 fitting and 339 development cases. PDC000180 and any matched donors in other assays are reserved before Stage A. The separate Stage C protein probe uses fresh fits on a donor support subset of this historical held domain and scores its separate query donors. A second transfer track reserves a deterministic subset of CRISPR gene-level endpoints before Stage B, then fits separate linear probes on fitting lines and scores development lines. Protein and dependency labels reserved for these probes cannot enter the representation fit. Preprocessing statistics and downstream target scaling are fitted within the training fold. Endpoint scores average per-target Spearman for targets with at least eight observed query donors. Development selection averages the abundance source macro and dependency macro equally. [Aggregate coverage and eligibility](metabolic-v71-results/coverage.json)

The site audit identified 104 currency and cofactor species and 119 reactions that lose every ordinary port in Core. Human-GEM contains both annotated members of NAD/NADH in six compartments, NADP/NADPH in seven, FAD/FADH2 in four, FMN/FMNH2 in one and ubiquinone/ubiquinol in three. The graph inventory records missing partners at the compartment level. [Cofactor and accelerator inventory](metabolic-v71-results/hardware.json)

Source-specific Ridge used an inner donor holdout to select the expression transformation and penalty. It reached 0.432 on CCLE, 0.057 on DLBCL, 0.227 on FUSCC and 0.174 on DepMap using the larger bulk-aligned gene axis. GEM-only Ridge reached 0.426, 0.058, 0.225 and 0.169 respectively. The target-specific mean baseline had zero within-target rank correlation in this single-source dependency evaluation. [Ridge results and support](metabolic-v71-results/ridge.json)

BulkRNABert remains the practical primary upstream at revision `4ee84d56647299e0b0143a6f1b91d9905209f6df`. BulkFormer Latest covers 2,865 GEM genes by axis and had better effective coverage in the original CPTAC/CCLE examples. Its 154.55M-parameter CPU pilot took 21.0 seconds for two profiles and had 2,593 MiB observed process RSS. The original 24-donor probe did not establish transferable signal gains. It remains an alternate upstream for a separately matched feature-cache run. No new BulkFormer fitting was used for selection. The CRISPR baselines are gene mean and raw RNA Ridge. DeepMeta's published model also consumes a perturbation signature, so it cannot be replayed as a same-input model without changing its input contract. [BulkRNABert checkpoint](https://huggingface.co/InstaDeepAI/BulkRNABert/tree/4ee84d56647299e0b0143a6f1b91d9905209f6df) · [DeepMeta implementation](https://github.com/XSLiuLab/DeepMeta)

## Core post-training and transfer

Stage A made 380 AdamW updates with masked Smooth L1 on measured relative protein and a half-weighted auxiliary loss on the availability scalar. The 2,902 sample visits covered every one of the 1,296 fit donors. Development protein Spearman rose from 0.389 at step 95 to 0.424 at step 380. Stage B froze the calibrated gene tower, alternated source-specific masked abundance and dependency batches, and used warm-up followed by cosine decay. The 2,200 updates included 8,692 abundance and 8,728 dependency visits. All 806 eligible abundance fit donors and 706 dependency fit donors contributed. [Stage A learning curve](metabolic-v71-results/core/calibration.json) · [Stage B learning curve](metabolic-v71-results/core/posttraining.json)

| Metric | Step 300 | Step 1,200 | Step 2,200 |
| --- | ---: | ---: | ---: |
| Training loss | 0.411 | 0.372 | 0.352 |
| Development abundance macro Spearman | 0.123 | 0.161 | 0.165 |
| Development dependency macro Spearman | 0.083 | 0.111 | 0.112 |

The selected Core checkpoint scored 0.3375 on CCLE, 0.0175 on DLBCL, 0.1397 on FUSCC and 0.1119 on DepMap. It fell below raw Ridge in every source. The dependency direct component alone scored 0.1159, and the graph component alone scored 0.0255. The abundance graph increment was positive on CCLE and negative on DLBCL and FUSCC. Development performance moved little between steps 1,200 and 2,200 despite a decreasing training loss.

| Matched development arm | Abundance macro | Dependency macro | Stage B updates |
| --- | ---: | ---: | ---: |
| Bulk-aligned raw Ridge | 0.2386 | 0.1741 | closed-form fit |
| GEM-only raw Ridge | 0.2363 | 0.1693 | closed-form fit |
| Frozen non-graph | 0.1708 | 0.1225 | 2,200 |
| True GEM Lite | 0.1676 | 0.1132 | 2,200 |
| True GEM Core | 0.1649 | 0.1119 | 2,200 |
| Ordinary-port rewired Core | 0.1636 | 0.1128 | 2,200 |

The rewiring changed 24,068 typed ordinary ports with unchanged degrees and physical checksum. Core's joint development difference versus rewiring was +0.0002, with a paired donor-bootstrap interval of [−0.0030, +0.0033]. Against the matched non-graph arm the difference was −0.0083 [−0.0117, −0.0047]. These intervals reuse a single fitted seed and characterize uncertainty across the observed development donors. The median graph-to-direct prediction standard-deviation ratio was 0.77 for dependency and 0.82–1.23 across mapped abundance sources. The graph contributes material variation to the predictions. Its variation did not improve the primary development scores overall. [Paired contrasts and branch diagnostics](metabolic-v71-results/paired-contrasts.json)

The dependency-only Core used the same 1,100 dependency updates, sample order, initial calibration and per-dependency learning-rate schedule as joint Core. It scored 0.1179 at the matched final update versus 0.1119 for joint Core, with a best development score of 0.1184 at update 900. This suggests modest interference from joint training for this seed. It does not account for the gap to the same-split dependency Ridge score of 0.1741. [Dependency-only curve](metabolic-v71-results/dependency-only/posttraining.json)

![Development learning curves for protein, abundance and dependency](metabolic-v71-results/learning-curves.png)

The frozen gene-context probe scored 0.520 against 0.388 for cis RNA in the historical PDC000180 held domain, using 131 support and 37 query donors. For 262 withheld CRISPR targets, the corresponding scores were 0.088 and 0.037 across 201 query donors. Adding reaction embeddings gave 0.412 and 0.060, respectively. These probes use newly fitted heads. Gene vectors were frozen through Stage B, so the gene-only gains reflect the combination of pretrained RNA and gene calibration. [Independent-label frozen probes](metabolic-v71-results/core/transfer.json)

On the identical frozen probe protocol, reaction-only features went from 0.403 before Stage B to 0.342 after Stage B in the held protein domain. They went from 0.068 to 0.047 on withheld CRISPR targets. The gene-only scores were numerically identical across the two checkpoints. The measured transferable signal in this experiment resides mainly in the calibrated gene tower, with no improvement from the learned reaction features over the calibration-only checkpoint. [Calibration-only frozen probes](metabolic-v71-results/core/transfer-stage-a.json)

The Core SICC allocation finished Stages A–C in 6 minutes 18 seconds. Stage B reported 227 seconds of update time, 64 seconds of input fetch and 4,547 MiB peak CUDA allocation. The local head-free export passed full-graph CPU reload, finite-state and sample-independence checks. [Core run and checkpoint receipt](metabolic-v71-results/core/run.json)

## Compute and reproducibility

The full RNA cache wrote 3,231 GEM-aligned context tensors. The production job completed the remaining 3,215 rows in 315.9 seconds on RTX 2080 Ti with 441 MiB peak allocated device memory. A pinned FP32 replay of compact versus original masked attention agreed within 0.000018 on 267 selected positions. [Production cache receipt](metabolic-v71-results/cache-sicc.json)

The M5 MacBook Air has 24 GB unified memory and a working MPS backend. A full Core forward/backward benchmark at batch eight, with a synthetic contextual tensor and actual graph, took 2.46–2.68 seconds after warm-up using indexed routing. The MPS driver held approximately 12.3 GiB after the run. This implies approximately 1.5–1.7 hours of update time for 2,200 steps at that batch size, excluding validation and input preparation. The native PyTorch MPS BulkRNABert extraction trial had produced zero rows when stopped after roughly six minutes. The CPU extraction worked with lower throughput.

SICC accepts SSH and Slurm. The A100 probe queued for resources and was withdrawn to free a job submission slot. The completed H800 probe returned an 81,559 MiB GPU. A general `gpu_batch` probe returned an 11,264 MiB RTX 2080 Ti. Its FP16 extraction smoke wrote 16 sample contexts in 2.34 seconds using 211 MiB peak allocated CUDA memory. The H800 profiler used actual cached contexts, batch eight and a synthetic optimization objective. It measured 67.6, 44.2 and 31.3 samples/s for Lite, Core and Strong, and peak CUDA allocation of 1,985, 5,095 and 9,818 MiB. The Core median time to fetch and stage a cached input batch was 28 ms. A single Core sparse route took 0.254 ms in the isolated benchmark. With a precomputed wild-type state, exact virtual KO took 32.9 ms for one target and 65.7 ms for two targets across the batch. Strong was profiled as a capacity option. The matched development results did not support scaling capacity as the immediate follow-up. [Hardware and timing receipt](metabolic-v71-results/hardware.json) · [University of Macau SICC](https://skliotsc.um.edu.mo/_super-intelligent-computing-center/)

The Slurm scripts request one accelerator. Run the setup on the login node or use a compatible offline wheelhouse. The compute-node PyTorch package query failed, while the login-node package installation succeeded with the explicit CUDA wheel version.

```bash
root=/path/to/existing/project-data
upstream=/path/to/pinned-bulkrnabert
chronos=/path/to/DepMap-24Q2/CRISPRGeneEffect.csv
out=artifacts/v71/prepared
python -m metacompass.v71_data --root "$root" --upstream "$upstream" --chronos "$chronos" --out "$out"
python -m metacompass.v71_baseline --prepared "$out" --out artifacts/v71/ridge.json
```

Create a private SICC run folder with `repo`, `prepared`, `upstream`, `gem`, `logs` and `runs`. Stage the repository, generated arrays, pinned tokenizer/model files and the public graph inputs `processed/{network_registry.json,network_axes.json,stoichiometry.npz}` and `source/human-gem/Human-GEM.xml`. Use `umask 077` and limit the folder to your account. Slurm scripts default to `$HOME/metacompass-v71`. Use `V71_HOME` to set a different shared location.

```bash
cd "$HOME/metacompass-v71"
umask 077
mkdir -p packages logs
python3 -m pip install --target "$PWD/packages" --index-url https://download.pytorch.org/whl/cu126 'torch==2.7.1+cu126'
python3 -m pip install --target "$PWD/packages" transformers==4.57.6 safetensors==0.6.2 \
  numpy==2.2.6 scipy==1.15.3 pandas==2.2.3 scikit-learn==1.7.2 openpyxl==3.1.5
sinfo -N -o '%P %N %t %G'
cache=$(sbatch --parsable -p gpu_batch --time=00:45:00 --output=logs/cache-%j.log \
  repo/scripts/v71_cache.sbatch 4 --precision float16)
fit=$(sbatch --parsable -p h800_batch --time=02:00:00 --dependency="afterok:${cache%%;*}" \
  --output=logs/core-%j.log repo/scripts/v71_train.sbatch core --b-updates 2200 \
  --eval-every 300 --batch 8 --eval-batch 12)
squeue -j "${cache%%;*},${fit%%;*}"
sacct -j "${cache%%;*},${fit%%;*}" --format=JobID,State,Elapsed,MaxRSS,ExitCode
# Run this after the Core allocation has finished.
sbatch -p h800_batch --output=logs/controls-%j.log repo/scripts/v71_controls.sbatch
sbatch -p h800_batch --output=logs/lite-%j.log repo/scripts/v71_train.sbatch lite \
  --b-updates 2200 --eval-every 300 --batch 8 --eval-batch 12 --skip-transfer
sbatch -p h800_batch --output=logs/dependency-only-%j.log repo/scripts/v71_train.sbatch core \
  --stage B --out "$PWD/runs/core-dependency-only" --calibration "$PWD/runs/core/calibrated_gene.pt" \
  --tasks dependency --b-updates 1100 --warmup-updates 37.5 --eval-every 150 --batch 8 --eval-batch 12
```

Resubmit a cache job with the same inputs, precision and output to resume its row ledger. For an interrupted fit, resubmit the same config and arguments with `--resume`. Each stage directory retains `best.pt` and `resume.pt`. The head-free `representation.pt` includes the backbone, fitted normalizer, graph fingerprint and exact upstream identifiers. `metacompass.v71_checkpoint.FrozenV71` checks the topology and vocabulary and accepts uncentred frozen contextual embeddings. Stage C uses freshly fitted probes without modifying the backbone. Use `--stage C --transfer-from-stage A` for the calibration-only reference. The GitHub change includes code, tests and aggregate results. The local test suite returned 128 passed and 10 skipped.
