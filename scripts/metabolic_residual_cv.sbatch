#!/usr/bin/env bash
#SBATCH --job-name=mc-residual-cv
#SBATCH --partition=v100_batch
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=38G
#SBATCH --time=03:20:00
set -euo pipefail
umask 077
slot=$1
shift
root="$HOME/metacompass-v8"
exp="$root/performance-first/round2"
repo="$PWD"
sha256sum --quiet -c files.sha256
export PYTHONPATH="$root/packages-v8:$root/packages:$repo"
export METACOMPASS_BASE_SHA
METACOMPASS_BASE_SHA=$(cat base.sha)
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
release=("$root/performance-first/data" "$root/performance-first/scope" "$root/gem")
common=(--release "${release[0]}" --scope "${release[1]}" --gem "${release[2]}")
if [[ "$slot" == capacity && "${1##*:}" != "metabolic-program-full" ]]; then
  # An older queued Slurm grid may still use the first configuration list.
  IFS=: read -r _ _ capacity_seed capacity_partition _ _ <<< "$1"
  small=()
  for outer in 0 1 2; do
    small+=("$outer:2:$capacity_seed:$capacity_partition:met:metabolic-program-full")
  done
  set -- "${small[@]}" "$@"
fi
for trial in "$@"; do
  IFS=: read -r outer arms seed partition modality config <<< "$trial"
  for ((arm=0; arm<arms; arm++)); do
    out="$exp/runs/$slot/$trial/$arm"
    mkdir -p "$out"
    exec 9>"$out/write.lock"
    flock -n 9
    if [[ -s "$out/residual/residual.json" ]]; then
      python3 -m metacompass.metabolic_resume_check residual "$out"
      printf 'Verified completed arm %s/%s\n' "$trial" "$arm"
      flock -u 9
      continue
    fi
    flags=("${common[@]}" --architecture "${MC_ROUND2_ARCH:-programhub}" --seed "$seed" --arm "$arm"
           --nested "$outer" "$arms" "$arm" "$partition" --fixed-checkpoint
           --model-config "configs/$config.json")
    updates=${MC_ROUND2_SUP:-1200}
    budget=1800
    if [[ "$slot" == "capacity" || "$slot" == "component-ablation" ]]; then
       flags+=(--encoder-validation)
    fi
    p0=${MC_ROUND2_P0:-600}
    if [[ -s "$out/pretrain/learning.json" ]] &&
       python3 -m metacompass.metabolic_resume_check pretrain "$out/pretrain" --updates "$p0"; then
       printf 'Reusing verified pretrain %s/%s\n' "$trial" "$arm"
    else
       python3 -m metacompass.metabolic_program_train pretrain "${flags[@]}" --regime met \
          --updates "$p0" --schedule-updates 1200 --eval-every 200 --out "$out/pretrain"
    fi
    if [[ "$modality" == multi ]]; then
       updates=$((2*updates))
       budget=$((2*budget))
    fi
    if [[ "$slot" == "capacity" || "$slot" == "component-ablation" ]]; then
       updates=${MC_CAPACITY_UPDATES:-3600}
       budget=$updates
    fi
    if [[ -s "$out/posttrain/learning.json" ]] &&
       python3 -m metacompass.metabolic_resume_check posttrain "$out/posttrain" --updates "$updates"; then
       printf 'Reusing verified posttrain %s/%s\n' "$trial" "$arm"
    else
       python3 -m metacompass.metabolic_program_train posttrain "${flags[@]}" --regime "$modality" \
           --init "$out/pretrain/best.pt" --updates "$updates" --schedule-updates "$budget" --eval-every 300 --out "$out/posttrain"
    fi
    python3 -m metacompass.metabolic_residual_cv "${common[@]}" --checkpoint "$out/posttrain/best.pt" \
       --out "$out/residual" --steps 800
    flock -u 9
  done
done
