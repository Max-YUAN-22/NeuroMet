#!/usr/bin/env bash
# Shared input routing for the nextgen forecast jobs.
nextgen_init() {
    run_id=${1:?Provide a new run identifier}
    [[ "$run_id" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$ ]] || { echo "Invalid run identifier" >&2; exit 2; }
    : "${SLURM_ARRAY_TASK_ID:?Use the registered Slurm array}"
    index=$SLURM_ARRAY_TASK_ID
    [[ "$index" =~ ^(0|[1-9][0-9]*)$ ]] || { echo "Invalid array index" >&2; exit 2; }
    legacy=${MC_SICC_ROOT:-"$HOME/metacompass-v8"}
    project=${MC_SICC_PROJECT:-"$legacy/performance-first"}
    registry=${MC_SICC_GEM_REGISTRY:-"$legacy/gem/processed/network_registry.json"}
    out="$legacy/nextgen/runs/$run_id"
    python=${MC_NEXTGEN_PYTHON:-python3}
    cd "$repo"
    sha256sum --quiet -c files.sha256
    export METACOMPASS_BASE_SHA
    METACOMPASS_BASE_SHA=$(<base.sha)
    [[ "$METACOMPASS_BASE_SHA" =~ ^[0-9a-f]{40}$ ]] || { echo "Invalid base.sha" >&2; exit 2; }
    test -r "$registry"
    export PYTHONPATH="$legacy/packages-v8:$legacy/packages:$repo${PYTHONPATH:+:$PYTHONPATH}"
    export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
    export CUBLAS_WORKSPACE_CONFIG=:4096:8
    export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
    printf 'source=%s task=%s_%s\n' "$METACOMPASS_BASE_SHA" "${SLURM_ARRAY_JOB_ID:-unknown}" "$index"
}

nextgen_renal_args() {
    if (( index >= 8 )); then
        echo "Renal array range is 0-7" >&2
        exit 2
    fi
    local native inputs assays author_map target_map author_repo
    local -a studies=(CPTAC CPTAC_val RC18 RC20) scopes=(strict_donor paper_specimen)
    native=${MC_SICC_RENAL_ROOT:-"$project/paper-native-final"}
    inputs=${MC_SICC_RENAL_RNA:-"$native/renal-rna-final"}
    assays=${MC_SICC_RENAL_ASSAYS:-"$native/assays"}
    author_map=${MC_SICC_AUTHOR_MAP:-"$native/author_map/MasterMapping_ccRCC.csv"}
    target_map=${MC_SICC_RENAL_PRIOR:-"$native/renal-prior.json"}
    author_repo=${MC_SICC_AUTHOR_REPO:?Set MC_SICC_AUTHOR_REPO to the pinned UnitedMet code checkout}
    test -d "$inputs"
    test -d "$assays"
    test -r "$author_map"
    test -r "$target_map"
    test -r "$author_repo/Performance_Benchmarking/scripts/data_processing.py"
    export PYTHONPATH="$author_repo:$PYTHONPATH"
    fit_args=(renal --scope "${scopes[index / 4]}" --query "${studies[index % 4]}"
              --registry "$registry" --inputs "$inputs" --assays "$assays"
              --author-map "$author_map" --target-map "$target_map")
}

nextgen_v12_args() {
    local release scope target_map names count panel outer
    local -a panels
    release=${MC_SICC_V12_RELEASE:-"$project/data"}
    scope=${MC_SICC_V12_SCOPE:-"$project/scope"}
    target_map=${MC_SICC_V12_MAP:-"$project/published-benchmark/mapping/mapping.json"}
    test -r "$release/prepared/split.npz"
    test -r "$scope/contract.json"
    test -r "$target_map"
    names=$("$python" -c 'import json, sys; print(*json.load(open(sys.argv[1]))["metabolism_development_panels"])' "$scope/contract.json")
    read -ra panels <<< "$names"
    count=${#panels[@]}
    if (( count != 9 || index >= count * 3 )); then
        echo "Expected nine registered v1.2 panels and an array index from 0 to 26" >&2
        exit 2
    fi
    panel=${panels[index % count]}
    outer=$((index / count))
    fit_args=(v12 --outer "$outer" --panel "$panel" --registry "$registry" --release "$release"
              --scope "$scope" --target-map "$target_map")
}
