#!/usr/bin/env bash
#SBATCH --job-name=nextgen-adaptive-metaridge
#SBATCH --array=0-7%2
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=nextgen-adaptive-metaridge-%A_%a.log
set -euo pipefail
umask 077
repo=${MC_NEXTGEN_SOURCE:-"${SLURM_SUBMIT_DIR:-$PWD}"}
source "$repo/scripts/nextgen_sicc_common.sh"
nextgen_init "${1:-}"
benchmark=${2:?Choose renal or v12}
alignment=${3:-inductive}
case "$benchmark" in
    renal) nextgen_renal_args ;;
    v12) nextgen_v12_args ;;
    *) echo "Choose renal or v12" >&2; exit 2 ;;
esac
case "$alignment" in
    inductive|quantile) ;;
    *) echo "Choose inductive or quantile" >&2; exit 2 ;;
esac
exec "$python" -m metacompass.nextgen_benchmark "${fit_args[@]}" --model adaptive --device cpu \
    --alignment "$alignment" --out "$out/adaptive-$alignment/$benchmark"
