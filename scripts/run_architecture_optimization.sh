#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$(dirname "$0")")"
python_exe="${PYTHON:-python}"
device="${DEVICE:-mps}"
out="${OUTPUT:-artifacts/architecture-optimization}"
ref="${REFERENCE_ROOT:-artifacts/reference-architectures}"
found="${FOUNDATION_ROOT:-artifacts/generalization}"
config=configs/architecture_search.json

run_fold() {
    local fold=$1 cancer=$2
    local foundation="$found/$fold/foundation/metabolic_foundation.pt"
    if [[ ! -f "$out/$fold/selected.json" ]]; then
        "$python_exe" -m metacompass.architecture_search --device "$device" --cancer "$cancer" \
            --foundation "$foundation" --reference "$ref/$fold" --output "$out/$fold" --config "$config"
    fi
    if [[ ! -f "$out/protein-$fold/run.json" ]]; then
        "$python_exe" -m metacompass.architecture_evaluation --device "$device" --cancer "$cancer" \
            --foundation "$foundation" --reference "$ref/$fold" --search "$out/$fold" \
            --output "$out/protein-$fold" --config "$config"
    fi
}

run_clinical() {
    local destination="$out/clinical"
    if [[ ! -f "$destination/run.json" ]]; then
        "$python_exe" -m metacompass.architecture_clinical --device "$device" \
            --foundation "$found/pdac/foundation/metabolic_foundation.pt" \
            --reference "$ref/pdac" --search "$out/pdac" --output "$destination" --config "$config"
    fi
}

run_audit() {
    local foundation="$found/pdac/foundation/metabolic_foundation.pt"
    if [[ ! -f "$out/routing-development/run.json" ]]; then
        "$python_exe" -m metacompass.architecture_evaluation --device "$device" --cancer PDAC \
            --legacy-development --foundation "$foundation" --reference "$ref/pdac" \
            --search "$out/pdac" --output "$out/routing-development" --config "$config"
    fi
    if [[ ! -f "$out/routing-ici-baseline/run.json" ]]; then
        "$python_exe" -m metacompass.architecture_clinical --device "$device" --legacy \
            --foundation "$foundation" --reference "$ref/pdac" --search "$out/pdac" \
            --output "$out/routing-ici-baseline" --config "$config"
    fi
}

case "${1:-all}" in
    pdac) run_fold pdac PDAC ;;
    gbm) run_fold gbm GBM ;;
    clinical) run_clinical ;;
    audit) run_audit ;;
    all)
        run_audit
        run_fold pdac PDAC
        run_fold gbm GBM
        run_clinical
        ;;
    *) printf 'Usage: %s [pdac|gbm|clinical|audit|all]\n' "$0" >&2; exit 2 ;;
esac
