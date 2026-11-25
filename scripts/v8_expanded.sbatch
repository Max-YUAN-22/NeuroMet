#!/usr/bin/env bash
#SBATCH --job-name=mc-v8-expanded
#SBATCH --partition=h800_batch
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
set -euo pipefail
umask 077
stage="${V8_HOME:-$HOME/metacompass-v8}"
inputs="$stage/expanded-inputs"
export PYTHONPATH="$stage/packages-v8:$stage/packages:$stage/BulkFormer/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
(cd "$inputs" && sha256sum --strict -c SHA256SUMS)
test -z "$(find "$inputs" -perm /077 -print -quit)"
exec 9>"$stage/runs/expanded.lock"
flock -n 9
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
cd "$stage/expanded-repo"

common=(--prepared "$stage/prepared" --gem "$stage/gem" --added "$inputs/assays"
  --inline-weights "$stage/weights" --context-projection 96 --adaptation lora
  --device cuda --matched-sampling --width 192 --heads 6 --latents 128 --blocks 4
  --batch 8 --targets 192 --updates 5600 --schedule-updates 5600 --eval-every 400
  --eval-targets 128 --teacher-updates 800 --lr .00035 --seed 3019 --resume)
run_arm() {
  local name="$1" mode="$2" output
  shift 2
  output="$stage/runs/expanded-$name-3019"
  if test -s "$output/representation.pt" && python3 -c \
    'import json,sys; exit(json.load(open(sys.argv[1]))["student"][-1]["step"] != 5600)' "$output/learning.json"; then
    printf 'Complete arm %s\n' "$name"
    return
  fi
  python3 -m metacompass.v8_train "${common[@]}" --mode "$mode" --out "$output" "$@"
}
run_arm direct direct
run_arm jepa jepa
run_arm tahoe jepa --initialize "$inputs/perturb/tahoe/perturbation.pt"

if test ! -e "$stage/search/PAUSED" && test -s "$stage/search/plan.json" \
  && test -f "$stage/search-repo/scripts/v8_submit_search.sbatch"; then
  sbatch --parsable --dependency="afterok:$SLURM_JOB_ID" \
    --output="$stage/logs/search-dispatch-%j.log" "$stage/search-repo/scripts/v8_submit_search.sbatch"
fi
