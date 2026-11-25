#!/usr/bin/env bash
#SBATCH --job-name=mc71-profile
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=24G
#SBATCH --time=00:25:00
set -euo pipefail
stage="${V71_HOME:-$HOME/metacompass-v71}"
cd "$stage/repo"
export PYTHONPATH="$stage/packages${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$stage/runs"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python3 -m metacompass.v71_profile --prepared "$stage/prepared" \
    --gem "$stage/gem" --device cuda --out "$stage/runs/profile-$SLURM_JOB_ID.json" "$@"
