#!/usr/bin/env bash
#SBATCH --job-name=mc71-fit
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=10:00:00
set -euo pipefail
stage="${V71_HOME:-$HOME/metacompass-v71}"
cd "$stage/repo"
export PYTHONPATH="$stage/packages${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-6}"
config="${1:?pass core, lite, non_graph, rewired or strong}"
shift
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python3 -m metacompass.v71_train --prepared "$stage/prepared" --cache "$stage/context" \
    --gem "$stage/gem" --out "$stage/runs/$config" --device cuda --config "$config" "$@"
