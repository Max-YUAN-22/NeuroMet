#!/usr/bin/env bash
# Send prepared inputs for single-GPU training and RNA-only forecast generation.
set -euo pipefail
if [[ $# != 1 ]]; then
    echo "Usage from repository root: bash scripts/v6/sync_training_inputs.sh DESTINATION/" >&2
    exit 2
fi
camp=data/v3/converted_extensions/camp_atlas
ccle=data/v3/converted_extensions/ccle
inputs=(
    artifacts/metabolic-v3-training/corpus
    data/v3/processed/network_registry.json
    data/v3/processed/sample_registry.local.csv
    data/v3/source/ccle/CCLE_metabolomics_20190502.csv
    "$ccle"/{gene_registry.csv,metabolite_registry.json,rna.local.npz,sample_registry.local.csv}
    "$camp"/*/{sample_registry.local.csv,rna.local.npz,gene_registry.csv,metabolite_registry.json}
    "$camp"/source_members/PreprocessedData_*.xlsx
    "$camp"/{PRAD,ICC,DLBCL,BRCA1}/metabolite.local.npz
    data/v6/{processed,pretrain,gdc}
    data/raw/compass_gene_map.csv
    data/v6/source/{fuscc,ipop}
)
for file in "${inputs[@]}"; do
    if [[ ! -r "$file" ]]; then
        echo "Missing prepared input: $file" >&2
        exit 1
    fi
done
rsync -aR -- "${inputs[@]}" "$1"
