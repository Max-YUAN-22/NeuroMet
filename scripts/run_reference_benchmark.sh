#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
py=${PYTHON_BIN:-python}
device=${DEVICE:-mps}
out=${REFERENCE_OUTPUT:-artifacts/reference-replay}
base=${GENERALIZATION_ARTIFACTS:-artifacts/generalization}
export PYTHONDONTWRITEBYTECODE=1 PYTORCH_ENABLE_MPS_FALLBACK=0 PYTHONUNBUFFERED=1
mode=${1:-}
case "$mode" in
  pdac|gbm)
    args=()
    if [[ -n "${T2P_SOURCE:-}" ]]; then args=(--author "$T2P_SOURCE"); fi
    if [[ "${RESUME:-0}" == "1" ]]; then args+=(--resume); fi
    cancer=$(printf '%s' "$mode" | tr '[:lower:]' '[:upper:]')
    "$py" -m metacompass.reference_benchmark --cancer "$cancer" --device "$device" \
      --config configs/reference_benchmark.json --foundation "$base/$mode/foundation/metabolic_foundation.pt" \
      --output "$out/$mode" "${args[@]}"
    "$py" -m metacompass.reference_probe --cancer "$cancer" --device "$device" \
      --foundation "$base/$mode/foundation/metabolic_foundation.pt" --run-directory "$out/$mode"
    if [[ -n "${T2P_SOURCE:-}" ]]; then
      "$py" -m metacompass.reference_protein_details --cancer "$cancer" --device "$device" \
        --foundation "$base/$mode/foundation/metabolic_foundation.pt" --location "$out/$mode" --author "$T2P_SOURCE"
    fi
    ;;
  clinical)
    "$py" -m metacompass.reference_clinical --fold "$out/pdac" --device "$device" \
      --foundation "$base/pdac/foundation/metabolic_foundation.pt" --output "$out/clinical"
    ;;
  *) echo "Usage: $0 pdac|gbm|clinical" >&2; exit 2 ;;
esac
