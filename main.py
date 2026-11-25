"""Unified MetaCOMPASS v2.4 command-line entry point."""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=(
        "audit_data", "smoke_test", "extract_compass_pt", "verify_compass_gide", "extract_compass_rose",
        "pretrain_metabolic", "benchmark_cancer_protein", "train_proteomic_transfer", "evaluate_proteomic_transfer", "audit_protein", "train_protein", "evaluate_protein", "predict_protein", "train_ici_loco", "perturb_metabolic", "benchmark", "reproduce", "predict",
    ))
    parser.add_argument("--config", type=Path)
    parser.add_argument("--cache", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--cancer", help="Predeclared cancer fold for benchmark_cancer_protein")
    parser.add_argument("--rna", type=Path, help="RNA input for pretrain_metabolic or predict_protein")
    parser.add_argument("--metabolic-checkpoint", type=Path)
    parser.add_argument("--phase1-checkpoint", type=Path)
    parser.add_argument("--protein-checkpoint", type=Path)
    parser.add_argument("--rna-control-checkpoint", type=Path)
    parser.add_argument("--shuffle-control-checkpoint", type=Path)
    parser.add_argument("--capacity-checkpoint", type=Path)
    parser.add_argument("--compass-feature-cache", type=Path)
    parser.add_argument("--external-scores", type=Path)
    parser.add_argument("--source", action="append", default=[])
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--device", default="cpu", help="auto, cpu, mps, cuda, or cuda:<index>")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    try:
        if args.mode == "audit_data":
            from data_pipeline.source_manifest import audit

            output = args.output or ROOT / "artifacts" / "manifests"
            result = audit(args.config or ROOT / "configs" / "sources.csv", args.cache, output,
                           args.source, download=args.download)
            print(json.dumps(result["gate_0"]))
            print(output / "data_manifest.json")
            failed = [
                row["source_id"] for row in result["resources"]
                if row["source_id"] in args.source and not row["downloaded"]
            ]
            if failed:
                parser.exit(2, f"Missing requested resources: {', '.join(failed)}\n")
        elif args.mode == "smoke_test":
            import pytest

            print("Unit tests use synthetic fixtures. They produce no training results.", flush=True)
            raise SystemExit(pytest.main([str(ROOT / "tests")]))
        elif args.mode in {"extract_compass_pt", "verify_compass_gide", "extract_compass_rose"}:
            from metacompass.compass_workflow import run_compass

            run_compass(args, ROOT)
        elif args.mode == "perturb_metabolic":
            from metacompass.perturbation import analyze_perturbation

            analyze_perturbation(args, ROOT)
        elif args.mode == "train_ici_loco":
            from metacompass.clinical_research import train_clinical

            train_clinical(args, ROOT)
        elif args.mode == "benchmark_cancer_protein":
            from metacompass.cancer_generalization import run_cancer_generalization

            run_cancer_generalization(args, ROOT)
        elif args.mode in {"train_proteomic_transfer", "evaluate_proteomic_transfer"}:
            from metacompass.proteomic_transfer import train_transfer

            train_transfer(args, ROOT)
        elif args.mode == "pretrain_metabolic":
            from metacompass.foundation import train_foundation

            train_foundation(args, ROOT)
        elif args.mode in {"audit_protein", "train_protein", "evaluate_protein", "predict_protein"}:
            from metacompass.protein import run_protein

            run_protein(args, ROOT)
        else:
            parser.error(f"{args.mode} belongs to a later implementation phase. Review the Phase 0 gates in README.md.")
    except (ValueError, OSError, ImportError) as error:
        parser.exit(2, f"MetaCOMPASS: {error}\n")


if __name__ == "__main__":
    main()
