#!/usr/bin/env bash
#SBATCH --job-name=mc-program-series
#SBATCH --partition=v100_batch
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=01:15:00
set -euo pipefail
umask 077
arch=$1
shift
test "$#" -gt 0
for trial in "$@"; do
    IFS=: read -r seed arm config <<< "$trial"
    if [[ -z "$seed" || -z "$arm" || -z "$config" ]]; then
        printf 'Expected seed:arm:config, received %s\n' "$trial" >&2
        exit 2
    fi
    printf 'Starting %s %s\n' "$arch" "$trial"
    bash scripts/metabolic_program.sbatch "$arch" "$seed" "$arm" "$config"
done
