#!/usr/bin/env bash
#SBATCH --job-name=mc-target-readout
#SBATCH --partition=v100_batch
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=01:10:00
set -euo pipefail
umask 077
root="$HOME/metacompass-v8"
exp="$root/performance-first/round2"
sha256sum --quiet -c files.sha256
export PYTHONPATH="$root/packages-v8:$root/packages:$PWD"
export METACOMPASS_BASE_SHA=$(cat base.sha)
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
for spec in "$@"; do
    IFS=: read -r seed outer <<< "$spec"
    [[ "$seed" =~ ^[0-9]+$ && "$outer" =~ ^[0-2]$ ]]
    trial="$outer:2:$seed:$seed:met:metabolic-program-full"
    for arm in 0 1; do
        source="$exp/runs/residual/$trial/$arm"
        out="$exp/runs/target-heads/$trial/$arm"
        python3 -m metacompass.metabolic_resume_check residual "$source"
        mkdir -p "$out"
        exec 9>"$out/write.lock"
        flock -n 9
        if [[ ! -s "$out/residual/residual.json" ]]; then
            python3 -m metacompass.metabolic_target_residual \
                --release "$root/performance-first/data" --scope "$root/performance-first/scope" --gem "$root/gem" \
                --checkpoint "$source/posttrain/best.pt" --out "$out/residual" --device cuda
        fi
        flock -u 9
    done
done
