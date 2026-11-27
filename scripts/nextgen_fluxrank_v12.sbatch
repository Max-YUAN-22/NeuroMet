#!/usr/bin/env bash
#SBATCH --job-name=nextgen-fluxrank-v12
#SBATCH --partition=h800_batch
#SBATCH --array=0-26%3
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=nextgen-fluxrank-v12-%A_%a.log
set -euo pipefail
umask 077
repo=${MC_NEXTGEN_SOURCE:-"${SLURM_SUBMIT_DIR:-$PWD}"}
source "$repo/scripts/nextgen_sicc_common.sh"
nextgen_init "${1:-}"
nextgen_v12_args
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
exec "$python" -m metacompass.nextgen_benchmark "${fit_args[@]}" --model fluxrank --device cuda \
    --arms ranknet fluxrank --seeds 3019 3027 3041 --ensemble-scale rank --out "$out/fluxrank/v12"
