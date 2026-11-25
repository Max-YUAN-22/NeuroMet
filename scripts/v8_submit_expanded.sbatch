#!/usr/bin/env bash
#SBATCH --job-name=mc-v8-submit-expanded
#SBATCH --partition=cpu_batch
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:03:00
set -euo pipefail
umask 077
stage="${V8_HOME:-$HOME/metacompass-v8}"
receipt="$stage/runs/expanded-job-id"
exec 9>"$stage/runs/expanded-submit.lock"
flock -n 9
if test -s "$receipt"; then
  cat "$receipt"
  exit 0
fi
for attempt in 1 2 3; do
  if job=$(sbatch --parsable --output="$stage/logs/expanded-%j.log" "$stage/expanded-repo/scripts/v8_expanded.sbatch" 2>&1); then
    printf '%s\n' "$job" > "$receipt.tmp"
    mv "$receipt.tmp" "$receipt"
    cat "$receipt"
    exit 0
  fi
  printf '%s\n' "$job" >&2
  case "$job" in *MaxSubmitJobsPerAccount*) sleep 15 ;; *) exit 1 ;; esac
done
exit 1
