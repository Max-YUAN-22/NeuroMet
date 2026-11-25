#!/usr/bin/env bash
#SBATCH --job-name=metacompass-v7-profile
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=mc-v7-profile-%j.log

set -euo pipefail
: "${V7_REPO:?Set V7_REPO to the staged checkout with Human-GEM inputs}"
cd "$V7_REPO"
capacity="${1:-expressive}"
batch="${2:-4}"
output="artifacts/metabolic-v7/profile-${SLURM_JOB_ID}.json"
precision_args=()
if [[ "${3:-fp32}" == bf16 ]]; then
  precision_args+=(--bf16)
fi
"${V7_PYTHON:-python3.12}" -m scripts.v7_prototype profile --device cuda --backend sparse \
  --capacity "$capacity" --batch-size "$batch" --threads "$SLURM_CPUS_PER_TASK" --warmup 3 --steps 6 --out "$output" "${precision_args[@]}"
