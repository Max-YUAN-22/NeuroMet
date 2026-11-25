#!/usr/bin/env bash
#SBATCH --job-name=mc-component
#SBATCH --partition=gpu_batch
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=38G
#SBATCH --time=02:40:00
set -euo pipefail
# Same support-only early selection and exposure ceiling in each arm.
outer=${1:-0}
seed=${2:-3019}
trials=()
for route in no-skip no-programs no-descriptors raw-only; do
  trials+=("$outer:2:$seed:$seed:met:metabolic-program-$route")
done
exec /bin/bash scripts/metabolic_residual_cv.sbatch component-ablation "${trials[@]}"
