# Reproduce the kernel follow-up

The bundle preserves 28 research commits on top of the team's PR #26, including the original analysis plans, experiment code and tests. Use a separate checkout for a rerun. The [team summary](../README.md) covers the results.

## Restore the research checkout

Start in this `reproduce/` directory. The GitHub account used for cloning needs read access to the team's repository.

```sh
set -eu
bundle_path="$PWD/kernel-followup.bundle"
scratch_dir=$(mktemp -d)
base=5ebb8d65f0b9169f0d487d8845b8253d9538e507
head=7116b457d153b04813f6c4dd5a74d0d46d5e001c

git clone --single-branch --branch main --no-tags \
  https://github.com/Jerrist00741/MetaCOMPASS.git "$scratch_dir/upstream"
cd "$scratch_dir/upstream"
git fetch --no-tags origin refs/pull/26/head
git merge-base --is-ancestor "$base" FETCH_HEAD
git switch --detach "$base"

git bundle verify "$bundle_path"
git fetch --no-tags "$bundle_path" \
  refs/heads/research/metaridge-kernel-complementarity:refs/heads/metaridge-reproduction
git switch metaridge-reproduction
test "$(git rev-parse HEAD)" = "$head"
test "$(git rev-list --count "$base..HEAD")" = 28
```

## Run a first check

Use Python 3.12 with the dependencies in `course_benchmark/requirements.txt` and pytest. To set up a fresh environment in this checkout, run `python3.12 -m venv .venv`, `. .venv/bin/activate`, and `python -m pip install -r course_benchmark/requirements.txt pytest`.

```sh
python -m pytest -q tests/test_metabolic_kernel_complementarity.py
python -m metacompass.metabolic_kernel_complementarity \
  --out "$scratch_dir/archive.json" archive \
  docs/metabolic-performance-results/round2/nested-bulkformer.json
python - "$scratch_dir/archive.json" <<'PY'
import json
import sys
from pathlib import Path

result = json.loads(Path(sys.argv[1]).read_text())
print(f"Nonzero embedding weights: {result['nonzero_weights']}/{result['panel_folds']}")
print(f"Composite change: {result['paired_delta']['metabolism']:+.5f}")
print("95% interval: [{:+.5f}, {:+.5f}]".format(*result['paired_ci95']['metabolism']))
PY
```

The five tests pass on CPU. The archive reports 6/27 nonzero weights and a composite change of +0.00027 (95% interval −0.00139 to +0.00182). This checks the original course results. For the later Washington–Sydney analysis, open `docs/metabolic-performance-results/kernel-complementarity/README.md` in the **restored checkout** for the official data sources, frozen checkpoint and forecast/scoring commands. Re-fitting the original v1.2 model requires the team's original fit assets.
