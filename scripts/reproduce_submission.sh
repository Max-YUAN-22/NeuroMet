#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

base_python=${PYTHON312:-python3.12}
envdir=${SUBMISSION_VENV:-.venv/submission-python312}
if [[ ! -x "$envdir/bin/python" ]]; then
    "$base_python" -c 'import sys; assert sys.version_info[:2] == (3, 12), "Python 3.12 is required"'
    "$base_python" -m venv "$envdir"
fi
python="$envdir/bin/python"
"$python" -c 'import sys; assert sys.version_info[:2] == (3, 12), "Python 3.12 is required"'

if [[ "$(uname -s)" == Linux ]]; then
    "$python" -m pip --disable-pip-version-check install --index-url https://download.pytorch.org/whl/cpu \
        torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0
fi
"$python" -m pip --disable-pip-version-check install -r requirements-submission.txt
"$python" -m pip check

# Only three upstream source files are needed for the synthetic UnitedMet tests.
upstream="$envdir/unitedmet-public"
"$python" - "$upstream" <<'PY'
import hashlib
import os
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile

directory = Path(sys.argv[1]) / "Performance_Benchmarking/scripts"
directory.mkdir(parents=True, exist_ok=True)
release = "https://raw.githubusercontent.com/reznik-lab/UnitedMet/a9a5a5c3d8980eab90843d47d3e7d32948e319fc"
files = {
    "data_processing.py": "849de9e44b478e96554fafbc765655dc886aaafe2d51346e2895888d909a0740",
    "pyro_model.py": "256c605f7a11dd830c684d6430a1b50e1b2cd8155f1d5c4eeeb6e7b4e2338d75",
    "utils.py": "bfda18b31e5c8cec5a00b96dbd37441679490c33111d82d8e5e9e5524a3de597",
}
for name, expected in files.items():
    path = directory / name
    if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == expected:
        continue
    url = f"{release}/Performance_Benchmarking/scripts/{name}"
    with NamedTemporaryFile(dir=directory, delete=False) as staged:
        temp = Path(staged.name)
    try:
        subprocess.run(["curl", "-fLsS", "--retry", "3", "--max-time", "30", "-o", str(temp), url], check=True)
        if hashlib.sha256(temp.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected UnitedMet source fingerprint: {name}")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
PY

export PYTHONPATH="$upstream"
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="$envdir/matplotlib-cache" NUMBA_CACHE_DIR="$envdir/numba-cache"
"$python" - <<'PY'
import pytest

class RegressionCounts:
    def pytest_terminal_summary(self, terminalreporter):
        self.passed = len(terminalreporter.stats.get("passed", ()))

counts = RegressionCounts()
status = pytest.main(["-q", "-rs", "-p", "no:cacheprovider", "tests", "course_benchmark", "programhub_diagnosis"],
                     plugins=[counts])
if status:
    raise SystemExit(status)
if counts.passed < 292:
    raise SystemExit(f"Incomplete submission regression: {counts.passed} passed, expected at least 292")
PY
"$python" -m scripts.plot_nextgen_figures
