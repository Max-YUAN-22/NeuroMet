#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python_bin=${PYTHON_BIN:-python}
device=${DEVICE:-mps}
out=${STRUCTURED_OUTPUT:-artifacts/structured-interaction-replay}
historical=${MAC_TRAINING_ARTIFACTS:-artifacts/mac-training}
foundation="$historical/stage-a-wide/metabolic_foundation.pt"
student="$historical/stage-b-adapter/proteomic_student.pt"
export PYTHONDONTWRITEBYTECODE=1 PYTORCH_ENABLE_MPS_FALLBACK=0 PYTHONUNBUFFERED=1
mkdir -p "$out"

case "${1:-}" in
  audit)
    "$python_bin" -m metacompass.audit_architecture --output "$out/architecture_trace.json"
    ;;
  tcga)
    "$python_bin" -m metacompass.structured_tcga --config configs/structured_tcga.json \
      --foundation "$foundation" --output "$out/tcga" --device "$device"
    ;;
  cptac)
    "$python_bin" -m metacompass.structured_training --config configs/structured_interaction.json \
      --foundation "$foundation" --output "$out/cptac" --device "$device"
    ;;
  joint)
    "$python_bin" -m metacompass.structured_joint --foundation "$foundation" \
      --tcga "$out/tcga" --cptac "$out/cptac" --output "$out/joint" --device "$device"
    ;;
  probe)
    "$python_bin" -m metacompass.structured_probe --foundation "$foundation" \
      --cptac "$out/cptac" --joint "$out/joint" --output "$out/probe" --device "$device"
    ;;
  clinical|independent)
    flags=()
    if [[ "$1" = independent ]]; then flags=(--independent); fi
    "$python_bin" -m metacompass.structured_clinical --config configs/structured_clinical.json \
      --foundation "$foundation" --legacy "$student" --transfer "$out/cptac" --joint "$out/joint" \
      --output "$out/$1" --device "$device" "${flags[@]}"
    ;;
  *)
    echo "Usage: $0 audit|tcga|cptac|joint|probe|clinical|independent" >&2
    exit 2
    ;;
esac
