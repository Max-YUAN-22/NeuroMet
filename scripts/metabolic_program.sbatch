#!/usr/bin/env bash
#SBATCH --job-name=mc-program-v1
#SBATCH --partition=a100_batch
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=56G
#SBATCH --time=02:40:00
set -euo pipefail
umask 077
architecture=$1
seed=$2
arm=${3:-full}
config=${4:-metabolic-program-full}
# sbatch is called in a content-addressed source snapshot.
repo="$PWD"
legacy="$HOME/metacompass-v8"
project="$legacy/performance-first"
output="$project/runs/${architecture}-${config}-${seed}-${arm}"
mkdir -p "$output"
exec 9>"$output/run.lock"
flock -n 9
cd "$repo"
sha256sum --quiet -c files.sha256
export PYTHONPATH="$legacy/packages-v8:$legacy/packages:$repo"
export METACOMPASS_BASE_SHA
METACOMPASS_BASE_SHA=$(cat base.sha)
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
base=(--release "$project/data" --scope "$project/scope" --gem "$legacy/gem" --architecture "$architecture"
      --seed "$seed" --arm "$arm" --model-config "configs/$config.json")
p0="$output/pretrain"
p0_updates=${MC_P0_UPDATES:-1200}
meta_updates=${MC_META_UPDATES:-2000}
fine_updates=${MC_FINE_UPDATES:-800}
python3 -m metacompass.metabolic_program_train pretrain "${base[@]}" --regime met --updates "$p0_updates" \
    --schedule-updates 3200 --out "$p0" --eval-every 200 --sanity
for regime in met multi; do
    target="$meta_updates"
    interval=250
    schedule=6000
    if [[ "$regime" == multi ]]; then
        target=$((target * 2))
        interval=500
        schedule=$((schedule * 2))
    fi
    # Once a downstream phase begins, its initializer is pinned. Extending
    # earlier phases requires a separate run label to branch the initializer.
    init="$output/$regime/p0-initializer.pt"
    mkdir -p "$output/$regime"
    if [[ ! -f "$init" ]]; then
        cp "$p0/best.pt" "$init.tmp"
        mv "$init.tmp" "$init"
    fi
    post="$output/$regime/posttrain"
    python3 -m metacompass.metabolic_program_train posttrain "${base[@]}" --regime "$regime" \
        --updates "$target" --schedule-updates "$schedule" --out "$post" --eval-every "$interval" --init "$init"
    if [[ "$arm" != full ]]; then
        init="$output/$regime/post-initializer.pt"
        if [[ ! -f "$init" ]]; then
            cp "$post/best.pt" "$init.tmp"
            mv "$init.tmp" "$init"
        fi
        python3 -m metacompass.metabolic_program_train fine-tune "${base[@]}" --regime "$regime" \
            --updates "$fine_updates" --schedule-updates 2400 --out "$output/$regime/fine-tune" \
            --eval-every 100 --init "$init"
    fi
done
