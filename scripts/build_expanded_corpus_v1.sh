#!/usr/bin/env bash
# Seal already verified v1 inputs into separate, immutable local release directories.
set -euo pipefail
umask 077

root=${1:?usage: build_expanded_corpus_v1.sh VERIFIED_ROOT LEGACY_PREPARED LEGACY_ASSAYS}
base=${2:?legacy prepared data directory required}
assays=${3:?legacy 23-panel additional assay directory required}
py=${MC_EXPANDED_PYTHON:-python3}
quick="$root/intake/MetaCOMPASS_Data_Expansion_Package"
private="$root/functional/verified"
tahoe="$root/functional/tahoe-core"
packets=("$root"/open-packets-v2/*.npz "$root"/cptac/skcm_rna/packets/*.npz)

"$py" -m metacompass.expanded_evidence "$root" "$root/ledger/live_evidence.json"
"$py" -m metacompass.expanded_manifest \
    --quick "$quick/02_manifests/round3/Dataset_Manifest_v3.csv" \
    --gemini "$root/intake/combined/Gemini" --evidence "$root/ledger/live_evidence.json" --out "$root/ledger"

attachments=(
    --evidence functional_audit.json "$private/functional_audit.json"
    --evidence perturbation_audit.json "$private/perturbation_audit.json"
    --evidence tahoe_expanded_split.npz "$private/tahoe_expanded_split.npz"
    --evidence cell_line_summary.json "$root/cell_lines/coverage.json"
    --evidence cell_line_source_receipts.json "$root/cell_lines/provenance.json"
    --evidence renal_camp_source_receipts.json "$root/renal_camp/source_receipts.json"
    --evidence renal_camp_audit.json "$root/renal_camp/study_audit.json"
    --evidence cptac_summary.json "$root/cptac/summary.json"
    --evidence cptac_author_matrix_summary.json "$root/cptac/author_matrix_summary.json"
    --evidence cptac_gdc_assets.json "$root/cptac/skcm_rna/gdc_verified_joins.json"
    --evidence cptac_skcm_proteomics.json "$root/cptac/skcm_proteomics/quantitative_join.json"
)
for file in "$private"/*validation.npz; do
    attachments+=(--evidence "${file##*/}" "$file")
done
for file in "$root"/cptac/panels/PDC0007*/features.tsv; do
    panel=${file%/features.tsv}
    attachments+=(--evidence "${panel##*/}.features.tsv" "$file")
done

common=(
    --base "$base" --legacy-assays "$assays" --registry "$root/legacy-registry" --ledger "$root/ledger"
    --perturbation Tahoe_14 "$tahoe/conditions.npz"
    --perturbation Replogle_RPE1 "$root/functional/replogle-rpe1/conditions.npz"
    --perturbation Replogle_K562 "$root/inherited-replogle/conditions.npz"
)
"$py" -m metacompass.expanded_corpus "${common[@]}" "${attachments[@]}" \
    --packet "${packets[@]}" --destination "$root/MetaCOMPASS_Expanded_Corpus_v1"
"$py" -m metacompass.expanded_corpus "${common[@]}" --academic \
    --packet "${packets[@]}" "$root"/academic-packets/*.npz \
    --destination "$root/MetaCOMPASS_Expanded_Corpus_v1_Academic"
