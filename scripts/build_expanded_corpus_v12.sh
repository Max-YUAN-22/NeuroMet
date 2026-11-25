#!/usr/bin/env bash
set -euo pipefail
umask 077

if [[ $# != 5 || ( "$1" != core && "$1" != academic ) ]]; then
    printf '%s\n' 'Usage: bash scripts/build_expanded_corpus_v12.sh core|academic FROZEN_V1.1 FROZEN_V1.0_CORE WORKSPACE OUTPUT' >&2
    exit 2
fi

edition=$1
parent=$2
v1=$3
work=$4
output=$5
python=${METACOMPASS_PYTHON:-python}
camp="$work/camp"
clinical="$work/cptac"
source="$work/cell_metabolites"
functional="$work/functional/verified"
flags=(--parent "$parent" --root "$work" --output "$output" --report "$output.report.json"
       --frozen-v1-evidence "$v1" --protected-appendix "$camp/protection_appendix.tsv")
if [[ "$edition" == academic ]]; then
    flags+=(--academic)
fi
if [[ -d "$work/ledger-$edition" ]]; then
    flags+=(--ledger "$work/ledger-$edition")
fi
if [[ -f "$work/tahoe-$edition/conditions.npz" ]]; then
    flags+=(--perturbation Tahoe_14_v12 "$work/tahoe-$edition/conditions.npz")
fi

packets=("$clinical"/packets/*.npz)
if [[ -d "$source/packets-$edition" ]]; then
    packets+=("$source/packets-$edition"/*.npz)
fi
assets=(--evidence BRCA1_native_microarray.private.npz "$camp/BRCA1_native_microarray.private.npz"
        --evidence BRCA1_native_microarray.json "$camp/native_view.json"
        --evidence BRCA1_native_ridge.json "$camp/native_ridge.json"
        --evidence camp_unitedmet_audit.json "$camp/audit.json"
        --evidence camp_unitedmet_exposure.private.tsv "$camp/exposure.private.tsv"
        --evidence camp_unitedmet_protection.private.tsv "$camp/protection_appendix.tsv"
        --evidence cell_metabolite_funnels.json "$source/cell_metabolite_funnels.json"
        --evidence CCLE_measured_review.private.npz "$source/CCLE_metabolomics_measured_review.npz"
        --evidence Cherkaoui_measured_review.private.npz "$source/Cherkaoui_measured_review.npz"
        --evidence AML_specimen_summary.json "$clinical/aml_specimen_summary.json"
        --evidence AML_quantification_audit.json "$clinical/aml_quantification_receipt.json"
        --evidence CPTAC_stad_renal_audit.json "$clinical/stad_and_renal_receipt.json"
        --evidence functional_v12_audit.json "$functional/functional_v12_audit.json")
for path in "$clinical"/packets/*.features.tsv "$functional"/*.npz; do
    assets+=(--evidence "$(basename "$path")" "$path")
done
for path in "$source"/packets-"$edition"/*.features.tsv; do
    if [[ -f "$path" ]]; then
        assets+=(--evidence "$(basename "$path")" "$path")
    fi
done
if [[ -f "$source/ethz_admission.json" ]]; then
    assets+=(--evidence ETH_CCL180_admission.json "$source/ethz_admission.json")
fi
if [[ -f "$work/functional/verified/ortmayr_native_exchange_receipt.json" ]]; then
    assets+=(--evidence ortmayr_native_exchange_receipt.json "$work/functional/verified/ortmayr_native_exchange_receipt.json")
fi
if [[ -f "$work/functional/fit-review/Ortmayr_exchange_rate_per_cell.npz" ]]; then
    for path in "$work"/functional/fit-review/Ortmayr_exchange_rate_per_cell.*; do
        assets+=(--evidence "$(basename "$path")" "$path")
    done
fi
"$python" -m metacompass.expanded_v12 "${flags[@]}" --packets "${packets[@]}" "${assets[@]}"
