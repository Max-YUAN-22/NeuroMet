#!/usr/bin/env bash
#SBATCH --job-name=mc-skip-control
#SBATCH --partition=gpu_batch
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=00:34:00
set -euo pipefail
umask 077
repo="$PWD"
legacy="$HOME/metacompass-v8"
project="$legacy/performance-first"
export PYTHONPATH="$legacy/packages-v8:$legacy/packages:$repo"
export METACOMPASS_BASE_SHA
METACOMPASS_BASE_SHA=$(cat "$repo/base.sha")
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
sha256sum --quiet -c files.sha256
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
init="$project/runs/programhub-metabolic-program-confirm-3019-full/pretrain/best.pt"
for variant in full skip-dropout; do
    python3 -m metacompass.metabolic_program_train posttrain \
        --release "$project/data" --scope "$project/scope" --gem "$legacy/gem" \
        --architecture programhub --seed 3019 --arm full --regime multi \
        --model-config "$repo/configs/metabolic-program-$variant.json" --updates 4000 \
        --schedule-updates 12000 --eval-every 500 --init "$init" \
        --out "$project/runs/diagnostic-skip-$variant-3019/multi/posttrain"
done
