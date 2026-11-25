#!/usr/bin/env bash
set -euo pipefail
umask 077

if [[ $# != 3 || ( "$1" != core && "$1" != academic ) ]]; then
    printf '%s\n' 'Usage: bash scripts/build_expanded_corpus_v11.sh core|academic FROZEN_V1 WORKSPACE' >&2
    exit 2
fi
edition=$1
parent=$2
work=$3
python=${METACOMPASS_PYTHON:-python}
docs=docs/expanded-corpus-v11
release="$work/MetaCOMPASS_Expanded_Corpus_v1.1"
packets=("$work"/rppa/packets/*.npz "$work"/cptac/packets/*.npz "$work"/clinical/beataml_packets/*.npz)
ledger=(--parent "$parent" --decisions "$docs/admission_decisions.json" --output "$work/ledger-$edition")
options=(--ledger "$work/ledger-$edition")
if [[ "$edition" == academic ]]; then
    release+='_Academic'
    ledger+=(--academic)
    options+=(--academic --perturbation Parse_PBMC "$work/chemical/parse_expanded/conditions.npz")
    packets+=("$work"/cell_lines/academic-packets/*.npz)
fi
"$python" -m metacompass.expanded_v11_ledger "${ledger[@]}"
"$python" -m metacompass.expanded_v11 --v1 "$parent" --root "$work" \
    --output "$release" --packets "${packets[@]}" --report "$work/release-$edition.json" \
    --perturbation CD4_Arrayed "$work/genetic/cd4_prepared/conditions.npz" \
    --perturbation GPSAdb "$work/genetic/gpsadb_v11_verified/conditions.npz" \
    --perturbation Tahoe_14_v11 "$work/tahoe-rebound-$edition/conditions.npz" \
    --evidence rppa_audit.json "$work/rppa/rppa_audit.json" \
    --evidence rppa_target_descriptors.csv "$work/rppa/target_descriptors.csv" \
    --evidence rppa_crosswalk.private.csv "$work/rppa/rppa_crosswalk.private.csv" \
    --evidence cptac_v11_audit.json "$work/cptac/clinical_receipt.json" \
    --evidence beataml_audit.json "$work/clinical/beataml_packets/beataml_audit.json" \
    --evidence gao_pdx_audit.json "$work/clinical/gao_pdx_audit.json" \
    --evidence pie_audit.json "$work/genetic/sources/pie_audit.json" \
    --evidence tahoe_v1_split_audit.json "$work/tahoe_split_audit.json" \
    --evidence sciplex2_audit.json "$work/chemical/sciplex2_review/audit.json" \
    "${options[@]}"
"$python" -m metacompass.expanded_v11_validate --root "$release" \
    --options configs/expanded-corpus-v11-balanced.json --out "$work/sampling-$edition.json"
