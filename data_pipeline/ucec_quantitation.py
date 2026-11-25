"""Match CPGTA UCEC values to pinned PDC CDAP reports by unique tumor aliquot."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from data_pipeline.download import file_digest
from data_pipeline.proteome_audit import bio_cases
from data_pipeline.stage_b import load_registry, read_matrix

CDAP = "https://pdc.cancer.gov/data-dictionary/CDAP_ProteinReports_description_20180914.pdf"
STUDIES = {"PDC000125": "126", "PDC000439": "126C"}
SUFFIX = " Unshared Log Ratio"


def verify_quantitation(cache, reports, manifests, registry):
    _, genes, _, _ = load_registry(registry)
    _, cases = bio_cases(cache / "cpgta_repo.zip")
    result = {}
    with ZipFile(cache / "Proteome.zip") as archive:
        for study, channel in STUDIES.items():
            manifest = json.loads((manifests / f"{study}-manifest.json").read_text())
            for row in manifest:
                report = reports / row["file_name"]
                if report.stat().st_size != int(row["file_size"]) or file_digest(report, "md5") != row["md5sum"]:
                    raise ValueError(f"Unexpected CDAP report digest: {report.name}")
            tmt = next(row for row in manifest if row["file_name"].endswith((".tmt10.tsv", ".tmt11.tsv")))
            design = next(row for row in manifest if row["file_name"].endswith(".sample.txt"))
            plex = pd.read_csv(reports / design["file_name"], sep="\t", dtype=str)
            ratios = [ratio.split("/") for field in plex["Ratios"] for ratio in field.split(",")]
            if not plex[channel].eq("POOL").all() or {denominator for _, denominator in ratios} != {channel}:
                raise ValueError(f"{study} pool/ratio design differs from publication")
            source = pd.read_csv(reports / tmt["file_name"], sep="\t", index_col="Gene")
            source = source.loc[~source.index.isin(["Mean", "Median", "StdDev"])]
            source = source.loc[~source.index.duplicated(keep=False)]
            tidy, digest = read_matrix(archive, f"{study}_pro_tumor_tidy.csv", protein=True)
            join = {patient: next(iter(cases[study][patient])) + SUFFIX for patient in tidy
                    if len(cases[study].get(patient, ())) == 1}
            if not join or len(set(join.values())) != len(join) or set(join.values()) - set(source.columns):
                raise ValueError(f"{study} missing unique CDAP protein case/aliquot link")
            matched = source.loc[:, list(join.values())]
            matched.columns = list(join)
            original, cpgta = matched.reindex(tidy.index).to_numpy(), tidy[list(join)].to_numpy()
            panel = tidy.index.isin(genes)
            same_measurement = np.isfinite(original) == np.isfinite(cpgta)
            both_measured = np.isfinite(original) & np.isfinite(cpgta)
            delta = np.abs(original - cpgta)
            within_rounding = delta <= .0051
            audited = {
                "study": study, "source_method": CDAP, "input_member_sha256": digest["sha256"], "cdap_manifest": manifest,
                "compared_cases": len(join), "compared_cpgta_genes": len(tidy),
                "reference_channel": channel, "verified_plexes": len(plex), "quantitation": SUFFIX.strip(),
                "n_pairs_measured": int(both_measured.sum()),
                "same_missingness": float(same_measurement.mean()),
                "fraction_within_two_decimal_rounding": float(within_rounding[both_measured].mean()),
                "registry_same_missingness": float(same_measurement[panel].mean()),
                "registry_fraction_within_two_decimal_rounding": float(within_rounding[panel][both_measured[panel]].mean()),
                "registry_max_delta": float(delta[panel][both_measured[panel]].max()),
            }
            exact_panel = audited["registry_same_missingness"] == 1 and audited["registry_fraction_within_two_decimal_rounding"] == 1
            audited["shared_value_scale_verified"] = exact_panel
            result[study] = audited
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--reports", required=True, type=Path)
    parser.add_argument("--manifests", required=True, type=Path)
    parser.add_argument("--registry", default=Path("configs/metabolic_pathways.json"), type=Path)
    args = parser.parse_args()
    print(json.dumps(verify_quantitation(args.cache, args.reports, args.manifests, args.registry), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
