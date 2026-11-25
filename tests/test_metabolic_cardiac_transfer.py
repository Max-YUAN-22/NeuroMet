import gzip
import json

import numpy as np
import pytest

from data_pipeline.download import file_digest
from metacompass.metabolic_cardiac_transfer import deposited_positive_json, eligible_targets, entrez_crossrefs, registered


def test_transfer_matches_unique_refmet_and_submitted_name_with_fitting_support():
    train_names = ["D-Glucose", "Alanine", "Serine", "Cysteine", "Lactate"]
    design = {f"RM{i}": name for i, name in enumerate(train_names, start=1)}
    query_rows = [
        ("RM1", "d Glucose"), ("RM2", "Alanine"), ("RM2", "Alanine isomer"),
        ("RM3", "D-serine"), ("RM4", "Cysteine"), ("RM5", "Lactate"),
    ]

    def annotation(mode, rows):
        return [{"analysis_id": mode, "refmet_id": ref, "metabolite_name": name} for ref, name in rows]

    fit = annotation("fit", design.items())
    query = annotation("positive", query_rows) + annotation("negative", [("RM1", "D-Glucose")])
    observations = np.ones((8, len(train_names)))
    observations[0, 3] = np.nan
    observations[0, 4] = 0
    indices, targets = eligible_targets(fit, query, "fit", "positive", train_names, observations)

    np.testing.assert_array_equal(indices, [0, 4])
    assert [target["refmet"] for target in targets] == ["RM1", "RM5"]
    assert targets[0]["query_feature"] == "d Glucose"


def test_transfer_gene_map_excludes_ambiguous_and_many_to_one_cross_references(tmp_path):
    source = tmp_path / "gene_info.gz"
    with gzip.open(source, "wt") as handle:
        handle.write("#tax_id\tGeneID\tdbXrefs\n"
                     "9606\t1\tHGNC:HGNC:1|Ensembl:ENSG1\n"
                     "9606\t2\tEnsembl:ENSG2|Ensembl:ENSG8\n"
                     "9606\t3\tEnsembl:ENSG3\n"
                     "9606\t4\tEnsembl:ENSG3\n"
                     "9606\t5\tEnsembl:ENSG1\n"
                     "10116\t6\tEnsembl:ENSG4\n")

    assert entrez_crossrefs(source, {"1", "2", "3", "4", "6"}) == {"1": "ENSG1"}


def test_sydney_positive_deposit_checks_identity_and_preserves_blanks_and_zeros(tmp_path):
    path = tmp_path / "positive.json"
    record = {
        "METABOLOMICS WORKBENCH": {"STUDY_ID": "ST003104", "ANALYSIS_ID": "AN005082"},
        "MS": {"ION_MODE": "POSITIVE"},
        "SUBJECT_SAMPLE_FACTORS": [{"Sample ID": "old_1"}, {"Sample ID": "young_1"}],
        "MS_METABOLITE_DATA": {
            "Units": "abundance",
            "Data": [{"Metabolite": "2''-Deoxyadenosine", "old_1": "0", "young_1": ""}],
            "Metabolites": [{"Metabolite": "2''-Deoxyadenosine"}],
        },
    }
    path.write_text(json.dumps([record]))
    args = ("ST003104", "AN005082", "abundance", {"old_1", "young_1"}, {"2'-Deoxyadenosine"})

    frame, audit = deposited_positive_json(path, *args)
    np.testing.assert_array_equal(frame["2'-Deoxyadenosine"], [0, np.nan])
    assert audit["json_apostrophe_escapes_on_feature_axis"] == 1

    record["MS"]["ION_MODE"] = "NEGATIVE"
    path.write_text(json.dumps([record]))
    with pytest.raises(ValueError, match="identity"):
        deposited_positive_json(path, *args)


def test_paper_checkpoint_is_bound_to_the_unchanged_transfer_protocol(tmp_path):
    base = tmp_path / "metabolic-cardiac-transfer.json"
    base.write_text(json.dumps({"fit_study": "ST005210", "fit_rna_series": "GSE334029", "query_study": "ST003104",
                                "query_rna_series": "GSE263566", "minimum_observed_donors": 8,
                                "query_inputs_sha256": {}, "checkpoint": "latest"}))
    paper = tmp_path / "paper.json"
    paper.write_text(json.dumps({"base_protocol_sha256": file_digest(base), "checkpoint": "BulkFormer-147M-paper"}))
    assert registered(paper, tmp_path)["checkpoint"] == "BulkFormer-147M-paper"

    base.write_text(base.read_text() + "\n")
    with pytest.raises(ValueError, match="Source fingerprint differs"):
        registered(paper, tmp_path)
