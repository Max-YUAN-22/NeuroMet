"""Check the supplied Quick delivery offline without mutating the source package."""
import argparse
import compileall
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def check(package):
    with tempfile.TemporaryDirectory(prefix="quick-offline-") as tmp:
        scripts = Path(tmp) / "04_scripts"
        shutil.copytree(package / "04_scripts", scripts)
        file = scripts / "tests" / "test_offline.py"
        old = '    ns = {"__name__": "t"}'
        new = '    ns = {"__name__": "t", "__file__": str(Path(__file__).resolve().parents[1] / script)}'
        source = file.read_text()
        if source.count(old) != 1:
            raise ValueError("The upstream offline loader no longer matches the audited version")
        file.write_text(source.replace(old, new))
        if not compileall.compile_dir(scripts, quiet=1):
            raise RuntimeError("Quick delivery failed compileall")
        for shell in scripts.rglob("*.sh"):
            subprocess.run(["bash", "-n", str(shell)], check=True)
        result = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests"],
                                cwd=scripts, text=True, capture_output=True, check=True)
    return {"quick_offline": result.stdout.strip(), "compileall": True, "bash_syntax": True,
            "patch": "Test bootstrap supplies the real source script path as __file__."}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("package", type=Path)
    print(json.dumps(check(p.parse_args().package), indent=2))


if __name__ == "__main__":
    main()
