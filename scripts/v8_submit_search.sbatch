#!/usr/bin/env bash
#SBATCH --job-name=mc-v8-submit-search
#SBATCH --partition=cpu_batch
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:03:00
set -euo pipefail
umask 077
stage="${V8_HOME:-$HOME/metacompass-v8}"
if test -e "$stage/search/PAUSED"; then
  printf 'HPO submission paused\n'
  exit 0
fi
cd "$stage/search-repo"
exec 9>"$stage/search/dispatch.lock"
flock 9
if test -e "$stage/search/PAUSED"; then
  exit 0
fi
pending=$(python3 -m metacompass.v8_search pending --root "$stage/search")
if (( pending == 0 )); then
  exit 0
fi
jobs=$(squeue --noheader --me --partition=h800_batch --format=%A | sort -u | wc -l)
for (( slot=jobs; slot<2; slot++ )); do
  if test -e "$stage/search/PAUSED"; then
    break
  fi
  if job=$(sbatch --parsable --output="$stage/logs/search-%j.log" "$stage/search-repo/scripts/v8_search_worker.sbatch" 2>&1); then
    printf '%s\n' "$job" >> "$stage/search/job-ids"
    printf '%s\n' "$job"
  else
    printf '%s\n' "$job" >&2
    exit 1
  fi
done
