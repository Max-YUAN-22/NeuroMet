#!/usr/bin/env bash
#SBATCH --job-name=mc-round2-grid
#SBATCH --partition=v100_batch
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=44G
#SBATCH --time=03:15:00
set -euo pipefail
seed=$1
mode=${2:-residual}
trials=()
case "$mode" in
    residual)
        for outer in 0 1 2; do
            for arms in 2 3; do
                trials+=("$outer:$arms:$seed:$seed:met:metabolic-program-full")
            done
        done
        ;;
    diagnostics)
        for outer in 0 1 2; do
            trials+=("$outer:2:$seed:$seed:multi:metabolic-program-full")
        done
        ;;
    partitions)
        for outer in 0 1 2; do
            trials+=("$outer:2:$seed:9041:met:metabolic-program-full")
        done
        ;;
    capacity)
        for config in metabolic-program-full metabolic-program-round2-medium metabolic-program-round2-large metabolic-program-round2-no-identity; do
            for outer in 0 1 2; do
                trials+=("$outer:2:$seed:$seed:met:$config")
            done
        done
        ;;
    *) exit 2 ;;
esac
exec /bin/bash scripts/metabolic_residual_cv.sbatch "$mode" "${trials[@]}"
