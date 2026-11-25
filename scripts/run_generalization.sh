#!/usr/bin/env bash
# Replay the predeclared cancer folds or clinical comparison on prepared local data.
set -euo pipefail
cd "$(dirname "$0")/.."

python_bin=${PYTHON_BIN:-python}
device=${DEVICE:-mps}
output=${GENERALIZATION_OUTPUT:-artifacts/generalization-replay}
history=${MAC_TRAINING_ARTIFACTS:-artifacts/mac-training}
export PYTORCH_ENABLE_MPS_FALLBACK=0 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

case "${1:-}" in
  protein)
    for cancer in PDAC GBM; do
      slug=$(printf '%s' "$cancer" | tr '[:upper:]' '[:lower:]')
      target="$output/$slug"
      if [[ -e "$target/foundation" ]]; then
        echo "Replay directory already exists: $target/foundation" >&2
        exit 2
      fi
      "$python_bin" main.py --mode pretrain_metabolic --device "$device" \
        --config "configs/generalization/foundation_$slug.json" \
        --rna "$target/tcga-intentionally-absent" --output "$target/foundation"
      "$python_bin" main.py --mode benchmark_cancer_protein --device "$device" --cancer "$cancer" \
        --input "$target/foundation/metabolic_foundation.pt" --output "$target/protein"
    done
    ;;
  clinical|clinical_six)
    if [[ -e "$output/$1" ]]; then
      echo "Replay directory already exists: $output/$1" >&2
      exit 2
    fi
    "$python_bin" main.py --mode train_ici_loco --device "$device" \
      --config "configs/generalization/$1.json" \
      --input "$history/stage-a-wide/metabolic_foundation.pt" \
      --protein-checkpoint "$history/stage-b-adapter/proteomic_student.pt" \
      --rna-control-checkpoint "$history/stage-b-rna_only/proteomic_student.pt" \
      --shuffle-control-checkpoint "$history/stage-b-shuffled/proteomic_student.pt" \
      --compass-feature-cache "$output/frozen-compass" --output "$output/$1"
    ;;
  *)
    echo "Usage: $0 protein|clinical|clinical_six" >&2
    exit 2
    ;;
esac
