# Reproducing v6 training

Both 32-epoch pretraining runs finished on the local Mac using Apple MPS. The 6.63M- and 22.22M-parameter denoisers each completed 2,880 optimizer steps. Their timed epoch loops took 64 and 155 seconds, respectively, excluding checkpoint writes. Peak reported process RSS for the larger run was 965 MB. The GPU driver reported up to 1.12 GB at epoch boundaries. CPU and MPS also ran the paired development fits. These measurements support local execution for this corpus. SICC is a prepared single-GPU option for replay or larger follow-up work. Cluster availability, CUDA performance and site permissions require verification on SICC. [Learning curves and run records](metabolic-v6-results/pretraining/README.md)

## Prepare a local research checkout

Use Python 3.12 and the repository root as the working directory. Use fresh output directories for independent runs. The v3 benchmark prepares the public Human-GEM, CAMP and CCLE releases. The inherited RNA preparation also uses the documented TCGA RNA and phenotype downloads, CPTAC archives, identity tables and metabolic gene registry. A checkout with these prepared inputs can start directly at the v6 commands below. [V3 public benchmark inputs](metabolic_v3_benchmark.md) · [Inherited RNA corpus](metabolic_v3_training.md) · [TCGA and CPTAC inputs](stage-a-foundation.md)

On a new local checkout with the inherited source data ready, the preparation sequence is:

```bash
python -m scripts.metabolic_v3 download --include-extensions
python -m scripts.metabolic_v3 prepare
python -m scripts.metabolic_v3 audit_extensions
python -m data_pipeline.v3_foundation_data --output artifacts/metabolic-v3-training/corpus
```

Prepare the added paired cohorts and the pretraining matrix. Run the GDC download in a fresh checkout or restore the originally captured metadata to `data/v6/gdc`. The GDC API is live and can change release. The published GBM identity record identifies the exact metadata used locally. Write a regenerated identity audit to a separate output for comparison.

```bash
mkdir -p artifacts/metabolic-v6
python -m metacompass.v6_corpus --download
bash scripts/v6_pretrain_download.sh
python -m metacompass.v6_pretrain_corpus
bash scripts/v6/gdc_metadata.sh
python -m metacompass.v6_gbm --out artifacts/metabolic-v6/gbm_identity_replay.json
```

Inspect the expanded paired-corpus registry for the per-source joins and assay units. On this release, the seven fitting sources total 1,318 donors before any development fold is removed. The pretraining split supplies 23,018 RNA training profiles. [Paired-corpus inventory](metabolic-v6-results/corpus_inventory.md) · [RNA preparation and provenance](metabolic-v6-results/pretraining/README.md)

## Repeat the measured local experiments

These commands replay the two RNA models and full-corpus candidate screens. The small encoder uses the default configuration. Set `PYTORCH_ENABLE_MPS_FALLBACK=0` before starting Python to expose unsupported MPS operations. CPU is a supported alternative and can produce numerically different weights.

```bash
export PYTORCH_ENABLE_MPS_FALLBACK=0
python -m metacompass.v6_pretrain --device mps --output artifacts/metabolic-v6/pretraining
python -m metacompass.v6_pretrain --device mps --config configs/metabolic_v6_pretrain_wide.json \
  --output artifacts/metabolic-v6/pretraining-wide
python -m metacompass.v6_experiment develop --device cpu --balance --epochs 48 \
  --modes gem joint-gem --out artifacts/metabolic-v6/full-screen
python -m metacompass.v6_experiment develop --device mps --balance --epochs 32 --modes pre-joint-gem \
  --pretrained artifacts/metabolic-v6/pretraining-wide/encoder.pt --out artifacts/metabolic-v6/full-prewide
python -m metacompass.v6_experiment develop --device cpu --balance --epochs 32 \
  --modes joint-gem --seeds 7133 9419 --out artifacts/metabolic-v6/full-confirm
```

The development-, frozen-probe- and exercise-evaluation commands live with the method records. The clinical protocol defines the point at which the forecast bundle must be frozen. The published version's lock and scores are archival. Use a separate checkout for an end-to-end replay. [Baseline and OOF commands](metabolic-v6-results/baselines/methods.md) · [Frozen and exercise probes](metabolic-v6-results/pretraining/README.md) · [Clinical evaluation protocol](metabolic-v6-results/protocol.md)

## Replay the final comparison

Use a disposable copy of the checkout with its own writable results directory. Preserve the published lock before generating a new replay. The original local research checkout already contains the scored run. In the disposable copy, run the corpus, pretraining and development commands above, the baseline development, baseline forecast and OOF commands in the baseline methods, and the frozen-probe development and forecast commands. The final selection also requires the following two confirmation seeds using the wide encoder.

```bash
python -m metacompass.v6_experiment develop --device mps --balance --epochs 32 \
  --modes pre-joint-gem --seeds 7133 9419 \
  --pretrained artifacts/metabolic-v6/pretraining-wide/encoder.pt \
  --out artifacts/metabolic-v6/full-prewide-confirm
mkdir -p artifacts/metabolic-v6/original-record
mv docs/metabolic-v6-results/lock.json artifacts/metabolic-v6/original-record/lock.json
cp docs/metabolic-v6-results/selection.json artifacts/metabolic-v6/original-record/selection.json
python -m metacompass.v6_select --candidates joint-gem pre-joint-gem \
  --folders artifacts/metabolic-v6/full-screen artifacts/metabolic-v6/full-confirm \
            artifacts/metabolic-v6/full-prewide artifacts/metabolic-v6/full-prewide-confirm \
  --pretrained artifacts/metabolic-v6/pretraining-wide/encoder.pt
python -m scripts.v6_final_fit --device mps
python -m metacompass.v6_evaluation lock
python -m metacompass.v6_evaluation score
python -m scripts.v6_compare_history
python -m scripts.v6_training_summary
MPLBACKEND=Agg python -m scripts.v6_figure
```

The original run selected the pretrained joint model at epoch 20. The evaluation reconstructs every study, input and support axis and checks the fitting and comparator digests. The score tables, training receipts and figure are written under `docs/metabolic-v6-results/`. The forecast bundle and training checkpoints stay in `artifacts/metabolic-v6/`. A replay generates a new lock and reads outcomes already scored in the original experiment. The inference guide exports the three resulting models for CPU use. [Inference guide](metabolic_v6_inference.md)

## Prepare SICC when additional compute is needed

On the SICC login node inspect the site's current partition policy, association, software and storage. Choose a writable project directory visible to compute nodes. Use the site's documented quota command for that directory. Set `V6_REPO` to its absolute path in both the Mac terminal and the SICC login shell. Set `V6_REMOTE` on the Mac to your configured SSH destination.

```bash
sinfo -o '%P %a %l %G %c %m'
scontrol show partition gpu-l40s
sacctmgr show associations where user="$USER" format=Account,Partition,QOS
command -v python3.12
command -v module && module avail
mkdir -p "$V6_REPO"
df -h "$V6_REPO"
```

On the Mac, synchronize code and prepared training inputs into the chosen directory. The staging script includes the original CCLE CSV required by the training loader, complete pretraining arrays and checkpoint input manifests. The loader selects the 727 non-Lung development donors from that CSV. It stages converted CAMP outcome arrays only for the four development cohorts. The public mixed-sheet workbooks supply the analyte annotations. Fitting code reads the annotation sheet. The training jobs require no internet download.

```bash
rsync -aR --exclude='__pycache__/' configs data_pipeline metacompass models scripts tests pyproject.toml \
  "$V6_REMOTE:$V6_REPO/"
bash scripts/v6/sync_training_inputs.sh "$V6_REMOTE:$V6_REPO/"
```

To initialize from the existing Mac-trained wide encoder, also synchronize this checkpoint. Use its run receipt to compare SHA-256 on the two machines if exact weight identity matters.

```bash
rsync -aR artifacts/metabolic-v6/pretraining-wide/encoder.pt artifacts/metabolic-v6/pretraining-wide/pretrain_run.json \
  "$V6_REMOTE:$V6_REPO/"
```

On SICC, select the site's Python 3.12 module if required. Set `TORCH_INDEX_URL` to its supported PyTorch CUDA wheel index for the installed driver, or install the pinned packages from its offline wheel mirror. Obtain each value from the cluster environment. The following installs require user-level access only.

```bash
cd "$V6_REPO"
python3.12 -m venv .venv
export V6_REPO V6_PYTHON="$V6_REPO/.venv/bin/python"
"$V6_PYTHON" -m pip install 'torch==2.10.0' --index-url "${TORCH_INDEX_URL:?set the CUDA wheel index}"
"$V6_PYTHON" -m pip install 'numpy==2.5.5' 'pandas==2.2.3' 'scipy==1.18.1' \
  'scikit-learn==1.8.0' 'openpyxl==3.1.5' 'networkx==3.7' 'requests==2.34.2' 'PyYAML==6.0.3'
"$V6_PYTHON" -m pip check
"$V6_PYTHON" -m metacompass.v6_experiment --help
"$V6_PYTHON" -m metacompass.v6_pretrain --help
```

## Submit, recover and collect

From the SICC checkout choose the verified partition, adding the site's account or QoS flag to the Bash array when needed. The job requests one GPU, six CPU threads, 32 GB host RAM and twelve hours. Adjust the GRES flag only if the site's configuration requires it. GPU availability and device name are checked inside the allocation. This example trains the wide encoder, then launches four-fold paired development using that run's selected checkpoint. A failed pretraining job cannot trigger the dependent fit.

```bash
run=artifacts/metabolic-v6/sicc-wide
mkdir -p "$run/logs"
submit=(sbatch --parsable -p gpu-l40s --output="$V6_REPO/$run/logs/slurm-%j.out")
pre=(pretrain --config configs/metabolic_v6_pretrain_wide.json --output "$run/pretrain")
dev=(develop --modes pre-joint-gem --balance --epochs 32 --pretrained "$run/pretrain/encoder.pt" --out "$run/develop")
pre_job=$("${submit[@]}" scripts/v6/train.sbatch "${pre[@]}")
pre_job=${pre_job%%;*}
dev_job=$("${submit[@]}" --dependency="afterok:$pre_job" scripts/v6/train.sbatch "${dev[@]}")
dev_job=${dev_job%%;*}
squeue -j "$pre_job,$dev_job"
sacct -j "$pre_job,$dev_job" --format=JobID,State,Elapsed,MaxRSS,ExitCode
```

Pretraining saves `resume.pt` at the end of each completed epoch. Development saves one optimizer/model/RNG checkpoint per fold, mode and seed every four epochs and at the final epoch. Recreate the same shell arrays above after reconnecting. For interrupted pretraining, resume once a checkpoint exists and submit a development job depending on the replacement job ID. For an interrupted development fit with a completed encoder, submit the development command directly with `--resume`. Preserve the device type, code, data, seed, model configuration and output path across retries. New trials use separate run directories. If pretraining stops before the first checkpoint, start it in a fresh run directory.

```bash
# Interrupted pretraining with an existing resume.pt
pre_job=$("${submit[@]}" scripts/v6/train.sbatch "${pre[@]}" --resume)
pre_job=${pre_job%%;*}
dev_job=$("${submit[@]}" --dependency="afterok:$pre_job" scripts/v6/train.sbatch "${dev[@]}" --resume)
# Alternatively, if only the development job was interrupted
# "${submit[@]}" scripts/v6/train.sbatch "${dev[@]}" --resume
```

An isolated local staging check verified all prepared RNA hashes, loaded 1,318 paired training donors, built seven RNA-only queries, and aligned 19,210 genes for the whole-transcriptome comparator. Small CPU interruption tests reproduced the final pretraining and supervised weights exactly. The supervised forecasts also matched exactly. These checks exercised local CPU paths. CUDA and Slurm still require a site-side run.

The pretraining folder contains the selected `encoder.pt`, resumable `resume.pt`, epoch curve and run receipt. Each completed supervised trial produces a `.pt` checkpoint, `.csv` learning curve, `.npz` forecasts and `.json` input/coverage record. Slurm output is under `logs/`. On the Mac, collect the run with:

```bash
mkdir -p artifacts/metabolic-v6/sicc-collected/wide
rsync -a "$V6_REMOTE:$V6_REPO/artifacts/metabolic-v6/sicc-wide/" artifacts/metabolic-v6/sicc-collected/wide/
```
