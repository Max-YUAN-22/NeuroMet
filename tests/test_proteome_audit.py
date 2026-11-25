"""Synthetic protein inputs exercise layout and missingness parsing."""

from zipfile import ZipFile

import pytest

from data_pipeline.proteome_audit import study_matrix


def test_protein_matrix_keeps_missing_values_distinct_from_zero(tmp_path):
    with ZipFile(tmp_path / "toy.zip", "w") as archive:
        archive.writestr("toy.csv", ",case1,case2\nA,0,NA\nB,-0.4,0\n")
        ids, features, duplicate, missing = study_matrix(archive.open("toy.csv"), "toy.csv", protein=True)
        assert ids == ["case1", "case2"]
        assert features == 2
        assert duplicate == 0
        assert missing["case1"] == 0
        assert missing["case2"] == 1


def test_malformed_protein_pairing_ids_fail(tmp_path):
    with ZipFile(tmp_path / "toy.zip", "w") as archive:
        archive.writestr("toy.csv", ",case1,case1\nA,0,0\n")
        with pytest.raises(ValueError, match="duplicate"):
            study_matrix(archive.open("toy.csv"), "toy.csv", protein=True)
