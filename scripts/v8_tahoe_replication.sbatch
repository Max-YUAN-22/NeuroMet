#!/usr/bin/env bash
#SBATCH --job-name=mc-v8-tahoe14
#SBATCH --partition=a100_batch
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:35:00
set -euo pipefail
umask 077
stage="${V8_HOME:-$HOME/metacompass-v8}"
input="$stage/search-inputs/tahoe"
output="$stage/runs/tahoe14-standalone-3019"
export PYTHONPATH="$stage/packages-v8:$stage/packages:$stage/BulkFormer/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
(cd "$input" && sha256sum --strict -c SHA256SUMS)
exec 9>"$stage/runs/tahoe14-standalone.lock"
flock -n 9
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
cd "$stage/search-repo"
python3 -m metacompass.v8_tahoe_matched train --input "$input/conditions.npz" --out "$output" \
  --device cuda --seed 3019 --batch 32 --updates 3200 --width 192 --heads 6 --latents 128 --blocks 4
