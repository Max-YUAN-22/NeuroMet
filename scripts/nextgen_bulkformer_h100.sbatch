#!/usr/bin/env bash
#SBATCH --job-name=nextgen-bulkformer-mettoken
#SBATCH --partition=h800_batch
#SBATCH --array=0-7%1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=nextgen-bulkformer-%A_%a.log
set -euo pipefail
umask 077
repo=${MC_NEXTGEN_SOURCE:-"${SLURM_SUBMIT_DIR:-$PWD}"}
source "$repo/scripts/nextgen_sicc_common.sh"
nextgen_init "${1:-}"
benchmark=${2:?Choose renal, v12, or packet}
mode=${3:?Choose kernel, frozen, or lora}
weights=${MC_SICC_BULKFORMER_WEIGHTS:-"$legacy/weights"}
upstream=${MC_SICC_BULKFORMER_SRC:-"$legacy/BulkFormer/src"}
test -r "$weights/model.pt"
test -r "$upstream/bulkformer/inference.py"
export PYTHONPATH="$upstream:$PYTHONPATH"
case "$mode" in
    kernel|frozen|lora) ;;
    *) echo "Choose kernel, frozen, or lora" >&2; exit 2 ;;
esac
case "$benchmark" in
    renal)
        nextgen_renal_args
        target="${fit_args[2]}/${fit_args[4]}"
        : "${MC_SICC_BULKFORMER_GENE_MAP:?Set the fixed symbol-to-Ensembl mapping for renal RNA}"
        ;;
    v12)
        nextgen_v12_args
        target="outer-${fit_args[2]}/${fit_args[4]}"
        ;;
    packet)
        test "$index" -eq 0
        : "${MC_SICC_METTOKEN_FIT:?Set the authorized fitting NPZ}"
        : "${MC_SICC_METTOKEN_QUERY:?Set the RNA-only query NPZ}"
        fit_args=(packet --fit "$MC_SICC_METTOKEN_FIT" --query "$MC_SICC_METTOKEN_QUERY"
                  --strategy "${MC_SICC_METTOKEN_STRATEGY:-donor}" --registry "$registry"
                  --rna-unit "${MC_SICC_METTOKEN_RNA_UNIT:-log1p}")
        target="transfer"
        ;;
    *) echo "Choose renal, v12, or packet" >&2; exit 2 ;;
esac
if [[ -n "${MC_SICC_BULKFORMER_GENE_MAP:-}" ]]; then
    test -r "$MC_SICC_BULKFORMER_GENE_MAP"
    fit_args+=(--gene-map "$MC_SICC_BULKFORMER_GENE_MAP")
fi
if [[ -n "${MC_SICC_METTOKEN_PATHWAYS:-}" ]]; then
    test -r "$MC_SICC_METTOKEN_PATHWAYS"
    fit_args+=(--pathways "$MC_SICC_METTOKEN_PATHWAYS")
fi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
exec "$python" -m metacompass.nextgen_bulkformer_mettoken "${fit_args[@]}" --mode "$mode" \
    --weights "$weights" --device cuda --precision "${MC_SICC_METTOKEN_PRECISION:-auto}" \
    --batch "${MC_SICC_METTOKEN_BATCH:-1}" --block "${MC_SICC_METTOKEN_BLOCK:-16}" \
    --rank "${MC_SICC_METTOKEN_LORA_RANK:-8}" --last "${MC_SICC_METTOKEN_LORA_LAST:-2}" \
    --lora-targets "${MC_SICC_METTOKEN_LORA_TARGETS:-attention}" \
    --out "$out/bulkformer-$mode/$benchmark/$target"
