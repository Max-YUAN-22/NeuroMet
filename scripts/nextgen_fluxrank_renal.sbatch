#!/usr/bin/env bash
#SBATCH --job-name=nextgen-fluxrank-renal
#SBATCH --partition=a100_batch
#SBATCH --array=0-7%2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=nextgen-fluxrank-renal-%A_%a.log
set -euo pipefail
umask 077
repo=${MC_NEXTGEN_SOURCE:-"${SLURM_SUBMIT_DIR:-$PWD}"}
source "$repo/scripts/nextgen_sicc_common.sh"
nextgen_init "${1:-}"
nextgen_renal_args
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
exec "$python" -m metacompass.nextgen_benchmark "${fit_args[@]}" --model fluxrank --device cuda \
    --seeds 3019 3027 3041 --ensemble-scale rank --out "$out/fluxrank/renal"
