"""Refit each development-selected model and control from the frozen selection."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from metacompass.v6_experiment import digest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--selection", type=Path, default=Path("docs/metabolic-v6-results/selection.json"))
    p.add_argument("--out", type=Path, default=Path("artifacts/metabolic-v6/final"))
    p.add_argument("--device", choices=["cpu","cuda","mps"], required=True)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if (args.selection.parent / "lock.json").exists() and args.out == Path("artifacts/metabolic-v6/final"):
        raise FileExistsError("Preserve the locked forecasts by refitting to a new output directory")
    selected = json.loads(args.selection.read_text())
    for mode, spec in selected["models"].items():
        cmd = [sys.executable, "-m", "metacompass.v6_experiment", "forecast", "--out", str(args.out),
               "--device", args.device, "--modes", mode, "--view", spec["view"],
               "--epochs", str(spec["epoch"]), "--seeds", *map(str, selected["seeds"])]
        if mode.startswith("pre-"):
            if digest(selected["pretrained"]) != selected["encoder_sha256"]:
                raise ValueError("Selected encoder has changed")
            cmd.extend(["--pretrained", selected["pretrained"]])
        if spec.get("width"):
            cmd.extend(["--width", str(spec["width"])])
        if spec["balance"]:
            cmd.append("--balance")
        if args.resume:
            cmd.append("--resume")
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
