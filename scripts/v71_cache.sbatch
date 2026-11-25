#!/usr/bin/env bash
#SBATCH --job-name=mc71-cache
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=01:30:00
set -euo pipefail
stage="${V71_HOME:-$HOME/metacompass-v71}"
cd "$stage/repo"
export PYTHONPATH="$stage/packages${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python3 -m metacompass.v71_encode --prepared "$stage/prepared" \
    --upstream "$stage/upstream" --out "$stage/context" --device cuda --batch "${1:-4}" "${@:2}"
