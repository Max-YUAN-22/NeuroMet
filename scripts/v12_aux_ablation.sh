#!/usr/bin/env bash
set -euo pipefail
umask 077

if [[ $# != 2 ]]; then
    printf '%s\n' 'Usage: bash scripts/v12_aux_ablation.sh V1.2_CORPUS RUN_DIRECTORY' >&2
    exit 2
fi

release=$1
runs=$2
python=${METACOMPASS_PYTHON:-python}
device=${METACOMPASS_V12_DEVICE:-cpu}
width=${METACOMPASS_V12_WIDTH:-32}
latents=${METACOMPASS_V12_LATENTS:-8}
heads=${METACOMPASS_V12_HEADS:-4}
blocks=${METACOMPASS_V12_BLOCKS:-2}
batch=${METACOMPASS_V12_BATCH:-4}
updates=${METACOMPASS_V12_UPDATES:-28}
teacher=${METACOMPASS_V12_TEACHER_UPDATES:-4}
targets=${METACOMPASS_V12_TARGETS:-12}
genes=${METACOMPASS_V12_GENES:-3500}
perturb_updates=${METACOMPASS_V12_PERTURB_UPDATES:-2}
seed=${METACOMPASS_V12_SEED:-3019}
eval_every=${METACOMPASS_V12_EVAL_EVERY:-$updates}
mkdir -p "$runs"

settings=(--split inner --device "$device" --width "$width" --latents "$latents" --heads "$heads" --blocks "$blocks"
          --batch "$batch" --updates "$updates" --eval-every "$eval_every" --teacher-updates "$teacher"
          --matched-sampling --seed "$seed" --eval-seed "$seed" --targets "$targets" --eval-targets "$targets"
          --selection-metric metabolism --max-genes "$genes" --separate-assays --threads 3
          --optimization configs/expanded-corpus-v11-balanced.json)
summary=(--contract "$runs/scope/contract.json" --runs "$runs" --destination "$runs/leaderboards.json")
if [[ -n ${METACOMPASS_V12_BULKFORMER_WEIGHTS:-} ]]; then
    settings+=(--inline-weights "$METACOMPASS_V12_BULKFORMER_WEIGHTS")
else
    settings+=(--eval-rows 16)
    summary+=(--pilot)
fi

"$python" -m metacompass.expanded_v12_ablation freeze --release "$release" --out "$runs/scope" \
    --seed "$seed" --targets "$targets" --max-genes "$genes"

"$python" -m metacompass.v8_tahoe_matched train --input "$release/perturbation/Tahoe_14_v12/conditions.npz" \
    --out "$runs/Tahoe" --device "$device" --width "$width" --latents "$latents" --heads "$heads" \
    --blocks "$blocks" --batch "$batch" --updates "$perturb_updates" --threads 3 --seed "$seed" > "$runs/Tahoe.log"

for arm in A B C D E F; do
    args=(--out "$runs/$arm" --mode jepa --panel-scope "$runs/scope/$arm-train.json" --evaluation-scope "$runs/scope/$arm-dev.json")
    if [[ "$arm" == F ]]; then
        args+=(--initialize "$runs/Tahoe/perturbation.pt")
    fi
    "$python" -m metacompass.v8_train --prepared "$release/prepared" --added "$release/assays" \
        "${args[@]}" "${settings[@]}" > "$runs/$arm.log"
done
"$python" -m metacompass.expanded_v12_ablation summarize "${summary[@]}"
