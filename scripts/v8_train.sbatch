#!/usr/bin/env bash
#SBATCH --job-name=mc-v8
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=56G
#SBATCH --time=12:00:00
set -euo pipefail
stage="${V8_HOME:-$HOME/metacompass-v8}"
export PYTHONPATH="$stage/packages-v8:$stage/packages:$stage/BulkFormer/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export PYTHONUNBUFFERED=1
kind="${1:?specify profile, encode, train, perturb, tahoe, or baseline}"
shift
cd "$stage/repo"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
case "$kind" in
  profile) python3 -m metacompass.v8_profile --prepared "$stage/prepared" --gem "$stage/gem" --weights "$stage/weights" "$@" ;;
  encode) python3 -m metacompass.v8_upstream --prepared "$stage/prepared" --device cuda "$@" ;;
  train) python3 -m metacompass.v8_train --prepared "$stage/prepared" --added "$stage/assays" \
         --gem "$stage/gem" --device cuda "$@" ;;
  perturb) python3 -m metacompass.v8_perturb train --device cuda "$@" ;;
  tahoe) python3 -m metacompass.v8_tahoe_matched train --device cuda "$@" ;;
  baseline) python3 -m metacompass.v8_baseline --prepared "$stage/prepared" --added "$stage/assays" "$@" ;;
  *) exit 2 ;;
esac
