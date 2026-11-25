#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(dirname "$0")")"
python_exe="${PYTHON:-python}"
device="${DEVICE:-mps}"
out="${OUTPUT:-artifacts/capacity-pathway-routing}"
original="${ARCHIVE:-artifacts/architecture-optimization}"
ref="${REFERENCE_ROOT:-artifacts/reference-architectures}"
found="${FOUNDATION_ROOT:-artifacts/generalization}"
config=configs/capacity_revision.json

train() {
    local fold=$1 cancer=$2
    if [[ ! -f "$out/$fold/selected.json" ]]; then
        "$python_exe" -m metacompass.capacity_revision --device "$device" --cancer "$cancer" \
            --foundation "$found/$fold/foundation/metabolic_foundation.pt" --reference "$ref/$fold" \
            --output "$out/$fold" --config "$config"
    fi
}

evaluate() {
    local fold=$1 cancer=$2 mode=$3 destination=$4
    if [[ ! -f "$out/$destination/run.json" ]]; then
        "$python_exe" -m metacompass.capacity_evaluation "$mode" --device "$device" --cancer "$cancer" \
            --foundation "$found/$fold/foundation/metabolic_foundation.pt" --reference "$ref/$fold" \
            --archive "$original/$fold" --search "$out/$fold" --output "$out/$destination" --config "$config"
    fi
}

case "${1:-all}" in
    pdac) train pdac PDAC; evaluate pdac PDAC protein protein-pdac ;;
    gbm) train gbm GBM; evaluate gbm GBM protein protein-gbm ;;
    clinical-pca) evaluate pdac PDAC clinical-pca clinical-pca ;;
    clinical-native) evaluate pdac PDAC clinical-native clinical-native ;;
    archived-native) evaluate pdac PDAC archived-native archived-native ;;
    all)
        train pdac PDAC
        train gbm GBM
        evaluate pdac PDAC protein protein-pdac
        evaluate gbm GBM protein protein-gbm
        evaluate pdac PDAC clinical-pca clinical-pca
        evaluate pdac PDAC clinical-native clinical-native
        ;;
    *) printf 'Usage: %s [all|pdac|gbm|clinical-pca|clinical-native|archived-native]\n' "$0" >&2; exit 2 ;;
esac
