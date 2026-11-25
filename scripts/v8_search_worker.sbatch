#!/usr/bin/env bash
#SBATCH --job-name=mc-v8-hpo
#SBATCH --partition=h800_batch
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=72G
#SBATCH --time=12:00:00
set -euo pipefail
umask 077
stage="${V8_HOME:-$HOME/metacompass-v8}"
root="$stage/search"
if test -e "$root/PAUSED"; then
  printf 'HPO worker paused before acquiring a trial\n'
  exit 0
fi
export PYTHONPATH="$stage/packages-v8:$stage/packages:$stage/BulkFormer/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
(cd "$stage/search-inputs/tahoe" && sha256sum --strict -c SHA256SUMS)
(cd "$stage/expanded-inputs" && sha256sum --strict -c SHA256SUMS)
cd "$stage/search-repo"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
before=$(python3 -m metacompass.v8_search pending --root "$root")
python3 -m metacompass.v8_search worker --stage "$stage" --root "$root" --scope core --minutes 710
after=$(python3 -m metacompass.v8_search pending --root "$root")
# Queue one native continuation only when this cohort made terminal progress.
if test ! -e "$root/PAUSED" && (( after > 0 && after < before )); then
  sbatch --parsable --dependency="afterok:$SLURM_JOB_ID" \
    --output="$stage/logs/search-dispatch-%j.log" "$stage/search-repo/scripts/v8_submit_search.sbatch"
fi
