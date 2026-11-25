#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(dirname "$0")")"
python_bin="${PYTHON:-python}"
device="${DEVICE:-mps}"
run="${OUTPUT:-artifacts/metabolic-v3-training}"
export PYTHONUNBUFFERED=1 PYTORCH_ENABLE_MPS_FALLBACK=0

prepare() {
    "$python_bin" -m data_pipeline.v3_foundation_data --output "$run/corpus"
    "$python_bin" -m metacompass.v3_pretraining compile --device "$device" --root "$run"
}
diagnose() {
    "$python_bin" -m metacompass.v3_pretraining diagnose --device "$device" --root "$run"
}
pretrain() {
    "$python_bin" -m metacompass.v3_pretraining pretrain --device "$device" --root "$run" --width 96 --blocks 2 --epochs 3
    for seed in 3019 7133 9419; do
        for mode in real randomized generic; do
            "$python_bin" -m metacompass.v3_pretraining pretrain --device "$device" --root "$run" --graph "$mode" --seed "$seed"
        done
    done
}
develop() {
    "$python_bin" -m metacompass.v3_adaptation develop --device "$device" --root "$run" --output "$run/development"
    "$python_bin" -m metacompass.v3_refinement --root "$run" --output "$run/refinement"
    "$python_bin" -m metacompass.v3_refinement --root "$run" --config configs/metabolic_v3_local_prior.json --output "$run/local-prior"
    "$python_bin" -m metacompass.v3_decoder_search --device "$device" --root "$run" --output "$run/decoder-search"
}
evaluate() {
    "$python_bin" -m metacompass.v3_adaptation evaluate --device "$device" --root "$run" \
        --selection "$run/development" --refinement "$run/refinement" --local-selection "$run/local-prior" \
        --decoder-selection "$run/decoder-search" --output "$run/evaluation"
    "$python_bin" - "$run" <<'PY'
import sys
from pathlib import Path
from metacompass.v3_evaluation import reserve
reserve(Path("data/v3"),Path(sys.argv[1])/"extensions")
PY
}
case "${1:-all}" in
    prepare) prepare ;;
    diagnose) diagnose ;;
    pretrain) pretrain ;;
    develop) develop ;;
    evaluate) evaluate ;;
    all) prepare; diagnose; pretrain; develop; evaluate ;;
    *) printf 'Usage: %s {prepare|diagnose|pretrain|develop|evaluate|all}\n' "$0" >&2; exit 2 ;;
esac
