#!/usr/bin/env bash
#SBATCH --job-name=mc-program-development
#SBATCH --partition=cpu_batch
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=00:30:00
set -euo pipefail
umask 077
repo="$PWD"
legacy="$HOME/metacompass-v8"
project="$legacy/performance-first"
config=${1:-metabolic-program-full}
seed=${2:-3019}
export PYTHONPATH="$legacy/packages-v8:$legacy/packages:$repo"
export METACOMPASS_BASE_SHA
METACOMPASS_BASE_SHA=$(cat "$repo/base.sha")
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4

for arch in programhub omniple; do
    run="$project/runs/$arch-$config-$seed-full"
    for regime in met multi; do
        if [[ "$regime" == met ]]; then
            updates=2000
            schedule=6000
            interval=250
        else
            updates=4000
            schedule=12000
            interval=500
        fi
        test -s "$run/$regime/posttrain/state.pt"
        test -s "$run/$regime/posttrain/best.pt"
        python3 -m metacompass.metabolic_program_train posttrain \
            --release "$project/data" --scope "$project/scope" --gem "$legacy/gem" \
            --architecture "$arch" --seed "$seed" --arm full --regime "$regime" \
            --model-config "$repo/configs/$config.json" --device cpu --updates "$updates" \
            --schedule-updates "$schedule" --eval-every "$interval" \
            --init "$run/$regime/p0-initializer.pt" --out "$run/$regime/posttrain" --report-historical
    done
done
