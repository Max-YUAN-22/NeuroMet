#!/usr/bin/env bash
#SBATCH --job-name=mc-v8-expanded-segment
#SBATCH --partition=h800_batch
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:16:00
set -euo pipefail
umask 077
stage="${V8_HOME:-$HOME/metacompass-v8}"
inputs="$stage/expanded-inputs"
arm="${1:?expected direct, jepa or tahoe}"
updates="${2:?expected a multiple of 400 through 5600}"
[[ "$updates" =~ ^[0-9]+$ ]] && (( updates>0 && updates<=5600 && updates%400==0 ))
case "$arm" in
  direct) mode=direct; initialization=() ;;
  jepa) mode=jepa; initialization=() ;;
  tahoe) mode=jepa; initialization=(--initialize "$inputs/perturb/tahoe/perturbation.pt") ;;
  *) exit 2 ;;
esac
export PYTHONPATH="$stage/packages-v8:$stage/packages:$stage/BulkFormer/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
(cd "$inputs" && sha256sum --strict -c SHA256SUMS)
test -z "$(find "$inputs" -perm /077 -print -quit)"
exec 9>"$stage/runs/expanded.lock"
if ! flock -n 9; then
  printf 'Expanded study is already running under another allocation\n'
  exit 0
fi
output="$stage/runs/expanded-$arm-3019"
if test -s "$output/representation.pt" && python3 -c \
  'import json,sys; exit(json.load(open(sys.argv[1]))["student"][-1]["step"] < int(sys.argv[2]))' "$output/learning.json" "$updates"; then
  printf 'Requested checkpoint already available for %s\n' "$arm"
  exit 0
fi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
cd "$stage/expanded-repo"
python3 -m metacompass.v8_train \
  --prepared "$stage/prepared" --gem "$stage/gem" --added "$inputs/assays" \
  --inline-weights "$stage/weights" --context-projection 96 --adaptation lora \
  --device cuda --matched-sampling --width 192 --heads 6 --latents 128 --blocks 4 \
  --batch 8 --targets 192 --updates "$updates" --schedule-updates 5600 --eval-every 400 \
  --eval-targets 128 --teacher-updates 800 --lr .00035 --seed 3019 --resume \
  --mode "$mode" --out "$output" "${initialization[@]}"
