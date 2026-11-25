#!/usr/bin/env bash
#SBATCH --job-name=mc71-controls
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=02:00:00
set -euo pipefail
stage="${V71_HOME:-$HOME/metacompass-v71}"
export PYTHONPATH="$stage/packages${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-6}"
cd "$stage/repo"
for mode in non_graph rewired; do
    bash scripts/v71_train.sbatch "$mode" --stage B --calibration "$stage/runs/core/calibrated_gene.pt" \
        --b-updates 2200 --eval-every 300 --batch 8 --eval-batch 12 "$@"
done
python3 -m metacompass.v71_compare --prepared "$stage/prepared" --cache "$stage/context" \
    --gem "$stage/gem" --runs "$stage/runs" --out "$stage/runs/paired-contrasts.json"
