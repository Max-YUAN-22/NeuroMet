#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(dirname "$0")")"
p="${PYTHON:-python}"
device="${DEVICE:-mps}"
out="${OUTPUT:-artifacts/performance-sprint}"
config=configs/performance_sprint.json
refinement=configs/performance_sprint_refinement.json

neural() {
    local fold=$1 cancer=$2
    if [[ ! -f "$out/$fold/selected.json" ]]; then
        "$p" -m metacompass.sprint_training --device "$device" --cancer "$cancer" \
            --foundation "artifacts/generalization/$fold/foundation/metabolic_foundation.pt" \
            --reference "artifacts/reference-architectures/$fold" --previous "artifacts/capacity-pathway-routing/$fold" \
            --output "$out/$fold" --config "$config"
    fi
}

trans() {
    local fold=$1 cancer=$2
    if [[ ! -f "$out/trans-$fold/selected.json" ]]; then
        "$p" -m metacompass.sprint_trans --cancer "$cancer" \
            --foundation "artifacts/generalization/$fold/foundation/metabolic_foundation.pt" \
            --reference "artifacts/reference-architectures/$fold" --output "$out/trans-$fold" --config "$config"
    fi
}

tcga() {
    if [[ ! -f "$out/tcga/gbm/selected.json" ]]; then
        "$p" -m metacompass.sprint_tcga --output "$out/tcga" --config "$config"
    fi
}

refine() {
    local fold cancer
    for fold in pdac gbm; do
        if [[ "$fold" == "pdac" ]]; then cancer=PDAC; else cancer=GBM; fi
        if [[ ! -f "$out/trans-$fold-refined/selected.json" ]]; then
            "$p" -m metacompass.sprint_trans --cancer "$cancer" \
                --foundation "artifacts/generalization/$fold/foundation/metabolic_foundation.pt" \
                --reference "artifacts/reference-architectures/$fold" --output "$out/trans-$fold-refined" \
                --config "$config" --refinement "$refinement"
        fi
    done
    if [[ ! -f "$out/tcga-refined/gbm/selected.json" ]]; then
        "$p" -m metacompass.sprint_tcga --output "$out/tcga-refined" --config "$config" --refinement "$refinement"
    fi
}

finalize() {
    local fold=$1 cancer=$2
    "$p" -m metacompass.sprint_finalize --device "$device" --cancer "$cancer" \
        --foundation "artifacts/generalization/$fold/foundation/metabolic_foundation.pt" \
        --reference "artifacts/reference-architectures/$fold" --output "$out/$fold" --config "$config"
}

protein() {
    local fold=$1 cancer=$2
    if [[ ! -f "$out/protein-$fold/run.json" ]]; then
        finalize "$fold" "$cancer"
        "$p" -m metacompass.sprint_evaluation --device "$device" --cancer "$cancer" \
            --foundation "artifacts/generalization/$fold/foundation/metabolic_foundation.pt" \
            --reference "artifacts/reference-architectures/$fold" --search "$out/$fold" \
            --trans "$out/trans-$fold" --tcga "$out/tcga/$fold" \
            --old "artifacts/architecture-optimization/$fold" \
            --previous "artifacts/capacity-pathway-routing/$fold" --output "$out/protein-$fold" --config "$config"
    fi
}

clinical() {
    if [[ ! -f "$out/clinical/run.json" ]]; then
        finalize pdac PDAC
        "$p" -m metacompass.sprint_clinical --device "$device" \
          --foundation artifacts/generalization/pdac/foundation/metabolic_foundation.pt \
          --reference artifacts/reference-architectures/pdac --search "$out/pdac" \
          --old artifacts/architecture-optimization/pdac --output "$out/clinical" --config "$config"
    fi
}

case "${1:-all}" in
    neural-pdac) neural pdac PDAC ;;
    neural-gbm) neural gbm GBM ;;
    trans) trans pdac PDAC; trans gbm GBM; tcga; refine ;;
    protein-pdac) protein pdac PDAC ;;
    protein-gbm) protein gbm GBM ;;
    clinical) clinical ;;
    all)
        neural pdac PDAC
        neural gbm GBM
        trans pdac PDAC
        trans gbm GBM
        tcga
        refine
        protein pdac PDAC
        protein gbm GBM
        clinical
        ;;
    *) printf 'Usage: %s [all|neural-pdac|neural-gbm|trans|protein-pdac|protein-gbm|clinical]\n' "$0" >&2; exit 2 ;;
esac
