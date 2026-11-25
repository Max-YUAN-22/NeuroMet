"""Summarize measured audit receipts as manifest dispositions."""
import argparse
import json
from pathlib import Path

from metacompass.v71_data import json_write


CAMP = dict(zip(("BRCA1", "BRCA2", "COAD", "DLBCL", "GBM", "HurthleCC", "HCC", "ICC", "OV",
                 "PDAC", "PRAD", "ccRCC1"), (f"M01{c}" for c in "abcdefghijkl"), strict=True))
CAMP.update({f"ccRCC{i}": f"CAMP-ccRCC{i}" for i in (2, 3, 4)})
UNITED = {"RC18": "M14", "RC20": "M15", "CPTAC": "UM-CPTAC-DISC", "CPTAC_val": "UM-CPTAC-VAL"}


def collect(root):
    def read(*parts):
        return json.loads(root.joinpath(*parts).read_text())

    audit = {}

    def enter(id_, state, maturity, reason, paired="", admitted=False, **info):
        audit[id_] = dict(state=state, maturity_verified=maturity, audit_reason=reason,
                          paired_profiles=paired, admitted=admitted, **info)

    for x in read("renal_camp", "study_audit.json"):
        id_ = (CAMP if x["source"] == "CAMP" else UNITED)[x["study"]]
        enter(id_, "duplicate_or_historical_holdout", "A4",
              f"Matrix-ID intersection, {x['donor_linked_pairs']} donor-linked specimens, "
              f"{x['unique_resolved_donors']} resolved donors. "
              f"All {x['v3_assay_duplicates']} previously registered under v3. {x['target_imputation']}.",
              x["paired"], verified_rna_unit=x["rna_unit"], verified_label=x["true_label_type"],
              verified_license=x["license"], release=x["release"])
    pdc = read("cptac", "summary.json")
    values = read("cptac", "author_matrix_summary.json")
    rna_path = root / "cptac/skcm_rna/gdc_verified_joins.json"
    with_rna = json.loads(rna_path.read_text())["panels"] if rna_path.exists() else {}
    for study in pdc["per_study"]:
        id_ = study["pdc_study_id"]
        selected = [row for row in values if row["pdc_study_id"] == id_]
        exact = max((row["exact_gdc_rna_label_columns"] for row in selected), default=0)
        paired_values = sum(row["finite_values_on_exact_rna_columns"] for row in selected)
        actual = max((with_rna.get(row["panel"], {}).get("paired_profiles", 0) for row in selected), default=0)
        reason = (f"{len(selected)} downloaded assay matrices, {exact} specimen-level matches to open GDC RNA files "
                  f"in the largest panel, {paired_values} author finite label entries on matches summed across panels; "
                  f"{actual} local RNA matrix pairs in the largest additionally fetched panel.")
        state = "author_matrix_donor_or_provenance_review"
        if id_ in {"PDC000534", "PDC000535"}:
            state = "duplicate_or_historical_holdout"
            reason += " Matches the historical UnitedMet CPTAC release."
        elif id_ in {"PDC000552", "PDC000553", "PDC000546", "PDC000547"}:
            reason += " GBM is held and legacy cross-modal identity overlap exists."
        elif exact == 0:
            reason += " Case-level alias lacks a unique specimen crosswalk."
        fit = [with_rna[row["panel"]] for row in selected
               if with_rna.get(row["panel"], {}).get("role") == "A5_fit"]
        if fit:
            state = "admitted_fit_partition"
            reason += " Open GDC TPM and pre-correction author label values passed the SKCM QA audit."
        enter(id_, state, "A5" if fit else "A4" if exact else "A3", reason, actual if fit else exact, bool(fit),
              verified_release=study["study_versions"], observed_fit_eligible=sum(p["labels"] for p in fit),
              doi_canonical="10.1158/2159-8290.CD-26-0302" if fit else "")
    enter("PDC000554", "partner_study_verified", "A2",
          "Actual PDC accession is AML proteome. Metabolome and lipidome are PDC000561 and PDC000562.",
          verified_source="https://pdc.cancer.gov/pdc/study/PDC000554")
    enter("PDC000750", "accession_conflict_pending", "A1",
          "Gemini used this accession for SKCM. The verified RP, HILIC and lipid studies are PDC000739–741.",
          verified_source="https://pdc.cancer.gov/pdc/study/PDC000739")
    quantitative = root / "cptac/skcm_proteomics/quantitative_join.json"
    if quantitative.is_file():
        for item in json.loads(quantitative.read_text()).values():
            enter(item["accession"], "admitted_fit_partition", "A5",
                  "Non-imputed author quantitative values linked by unique PDC and GDC biospecimen key.",
                  item["paired_profiles"], True, observed_labels=item["observed_labels"],
                  doi_canonical="10.1158/2159-8290.CD-26-0302", verified_label=item["endpoint"])
    cells = read("cell_lines", "coverage.json")["cohorts"]
    for id_, assay in (("PROCAN-DEPMAP-24Q2", "ProCan"), ("PRISM-24Q2-RECOVERY", "PRISM")):
        recovery = cells[assay]
        opened = recovery["matrix_packages"]["candidate_open"]
        cmp = recovery["matrix_packages"].get("eligible_rna_cmp_terms_pending", {})
        enter(id_, "admitted_fit_partition", "A5",
              f"{opened['profiles']} newly paired in the audited open releases with "
              f"{opened['finite_supervised_observations']} finite labels. CMP custom terms/Dataset pending on "
              f"{cmp.get('profiles',0)} additional RNA-linked profiles.",
              opened["profiles"], True, verified_license="CC-BY-4.0 for admitted RNA/assay releases",
              observed_labels=opened["finite_supervised_observations"])
    cmp = cells["ProCan"]["matrix_packages"]["eligible_rna_cmp_terms_pending"]
    enter("NEW-PROCAN-CMPRNA", "license_not_cleared", "A4",
          "Exact CMP RNA and ProCan labels staged; custom terms and release mixing policy require review.",
          cmp["profiles"])
    for id_, assay in (("CCLE-MET", "CCLE_metabolomics"), ("CHERKAOUI", "Cherkaoui"), ("CCLE-TMT", "CCLE_TMT")):
        x = cells[assay]
        enter(id_, "license_not_cleared", "A4",
              f"{x['resolved_assay_rows']} resolved assay rows, {x['candidate_assay_rows']} candidate joins. "
              "Source terms review pending. Original pre-imputation/QC-active values staged separately.",
              x["candidate_assay_rows"])
    functional = read("functional", "verified", "functional_audit.json")
    geo = functional["GEO"]
    g = geo["GSE251905"]["donor_tissue_join"]["tracers"]
    n = g["glucose"]["paired_donor_tissue_groups"]
    enter("BEZWADA", "external_functional_validation", "A4",
          f"{geo['GSE251905']['RNA_sample_records']} GEO RNA profiles; author tables support {n} "
          "unique glucose donor/tissue groups. Aliquot-level matching unresolved. CPM retained on its native axis.",
          n, verified_source="https://doi.org/10.1038/s41586-024-07812-3", tracer_joins=g)
    s = geo["GSE299102"]["patient_join"]
    enter("SCOTT", "external_functional_validation", "A4",
          f"{s['paired_donors']} tumor RNA donors have patient-linked measured isotope values across "
          f"{s['tumor_regions_with_labels']} tumor-region rows. RNA subregion missing.",
          s["paired_donors"], verified_source="https://doi.org/10.1038/s41586-025-09460-7")
    w = geo["GSE273646"]
    enter("WILLEMSEN", "external_rna_response", "A4",
          f"{w['RNA_sample_records']} exact GEO count joins in one organoid background, "
          "two replicates per condition. No co-measured metabolomics matrix or same-solvent crosswalk.",
          w["RNA_sample_records"], verified_source="https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE273646")
    for id_, source, message in (
        ("SXO-HPLM", "https://doi.org/10.1093/neuonc/noaf248", "ST004507 metabolomics and GSE312748 RNA refer to different experimental materials. Preserve explant isotope labels separately."),
        ("COURTNEY-CCRCC", "https://doi.org/10.1016/j.cmet.2018.07.020", "Published tumor isotopologues; same-specimen RNA accession and overlap with Bezwada unresolved."),
        ("FAUBERT-NSCLC", "https://doi.org/10.1016/j.cell.2017.09.019", "Published clinical isotopologues; public same-specimen RNA and Hensley donor overlap unresolved."),
        ("HENSLEY-NSCLC", "https://doi.org/10.1016/j.cell.2015.12.034", "Published clinical enrichment; molecular source crosswalk and Faubert donor overlap unresolved."),
        ("ROSSITER-HPLM", "https://pmc.ncbi.nlm.nih.gov/articles/PMC8172426/", "Author tables separate media-dependent genetic scores from RNA contrasts; actual matched condition matrix pending."),
        ("M07", "https://doi.org/10.1038/s41467-019-09695-9", "Original author XLSX inspected; metabolic parameters and glucose/lactate rates remain distinct. The original measured-label assay matrix still requires release reconstruction."),
        ("M08", "https://doi.org/10.1186/1471-2105-12-S1-S36", "Primary Metabolon study identified; direct processed matrix and cell aliases unverified."),
    ):
        enter(id_, "source_or_specimen_join_pending", "A2", message, verified_source=source)
    if "Ortmayr" in functional["cell_line_function"]:
        ab = functional["cell_line_function"]["Ortmayr"]
        enter("M07", "external_functional_validation", "A4",
              f"{ab['paired_profiles']} cross-collection RNA aliases. Author relative abundances "
              "are fitted from repeated intracellular ion intensities. Glucose/lactate rates use a separate axis.",
              ab["paired_profiles"], verified_source="https://doi.org/10.1038/s41467-019-09695-9")
    if "RPPA" in functional:
        rp = functional["RPPA"]
        enter("P01", "source_harmonized_validation", "A4",
              f"{rp['matched_case_sample_type_rows']} unique RNA–RPPA case-and-sample-type joins; "
              "source batch correction and exact vial identity require review for fitting.",
              rp["matched_case_sample_type_rows"], verified_source="https://gdc.cancer.gov/about-data/publications/pancanatlas")
    nci = functional["cell_line_function"]["NCI60_CORE"]
    enter("M06", "external_functional_validation", "A4",
          f"Robinson-formatted subset: {nci['paired_profiles']} authenticated line aliases, "
          f"{nci['finite_values']} finite rates. Exact passage equivalence unverified. Full 219-feature source pending.",
          nci["paired_profiles"], verified_source="https://doi.org/10.1126/science.1218595")
    for version in ("GDSC1", "GDSC2"):
        a = functional["cell_line_function"][version]
        academic = (root / "academic-packets" / f"{version}_AUC.json").is_file()
        enter(f"{version}-8.5", "academic_use_only", "A5" if academic else "A4",
              f"{a['rna_joined_readouts']} actual COSMIC-linked drug/model records. "
              "Separate within-release ln(IC50) and AUC. Sanger permits internal research, "
              "with commercial and redistribution restrictions.", a["paired_profiles"], academic,
              verified_source="https://depmap.sanger.ac.uk/documentation/data-usage-policy/",
              observed_endpoint_values=a["available_non_protected_values"], admission_scope="B academic-only overlay")
    enter("FUSCC-TNBC", "existing_with_held_targets", "A4",
          "Existing FUSCC abundance endpoint. Lipid outcomes from the same donors remain a held target panel.",
          258, verified_source="https://doi.org/10.1038/s41422-022-00614-0")
    rpe = read("functional", "replogle-rpe1", "conditions.json")
    enter("REPL-RPE1", "admitted_perturbation_only", "A5",
          f"{rpe['measured_noncontrol_records']} matched author conditions targeting distinct genes, "
          f"{rpe['held_targets']} held targets. Cell lineage exposure must be assessed separately for transfer.",
          rpe["measured_noncontrol_records"], True, verified_license="CC BY 4.0",
          verified_source="https://doi.org/10.25452/figshare.plus.20029387")
    enter("REPL-K562-ESS", "existing_perturbation", "A5",
          "Previously integrated. Use the shared ENSEMBL target split and preserve the original screen context.",
          verified_source="https://doi.org/10.25452/figshare.plus.20029387")
    enter("CP01", "existing_perturbation_repartitioned", "A5",
          "Reuse the 14-plate 64,018-condition archive. Regenerate the fitting gene panel with the expanded "
          "downstream crosswalk. Plate-disjoint evaluation is at vehicle-group resolution.",
          64018, True, verified_source="https://huggingface.co/datasets/tahoebio/Tahoe-100M")
    return audit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    json_write(args.output, collect(args.root))


if __name__ == "__main__":
    main()
