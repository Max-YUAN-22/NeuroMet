import numpy as np
import pytest

from metacompass.expanded_corpus import align_expression, validate_packet
from metacompass.expanded_functional import tissue_group


def test_bulk_axis_preserves_measured_zero_and_structural_missing():
    values = np.array([[0., 7.], [np.nan, 1.]])
    expected = np.array([[3., np.nan, 0.], [1., np.nan, np.nan]], np.float32)
    np.testing.assert_array_equal(align_expression(values, ["g1.1", "g2.4"], ["g2", "g3", "g1"], "TPM"), expected)
    np.testing.assert_array_equal(align_expression(np.log2(1 + values), ["g1", "g2"], ["g2", "g3", "g1"],
                                                   "log2_TPM_plus_1"), expected)
    with pytest.raises(ValueError, match="unit"):
        align_expression(values, ["g1", "g2"], ["g1"], "log2_CPM")
    with pytest.raises(ValueError, match="repeated"):
        align_expression(values, ["g1.1", "g1.2"], ["g1"], "TPM")


def test_admission_requires_unimputed_observations_and_registered_rna():
    arr = {"profiles": np.array(["p"]), "donors": np.array(["d"]), "features": np.array(["feature"]),
           "targets": np.array([[0.]])}
    meta = {"tier": "A", "role": "fit", "task": "protein", "stage": "A5", "license_evidence": "source",
            "identity_evidence": "exact match", "imputation": "none", "measured": True, "uses_registered_rna": True}
    validate_packet(meta, arr)
    with pytest.raises(ValueError, match="measured"):
        validate_packet(meta | {"imputation": "MICE"}, arr)
    with pytest.raises(ValueError, match="registered RNA"):
        validate_packet(meta | {"uses_registered_rna": False}, arr)


def test_tracer_tissue_normalization_retains_metastasis_distinction():
    assert tissue_group("Adj_Kid") == tissue_group("Adjacent Kidney") == "adjacent_kidney"
    assert tissue_group("ccRCC_Primary") == "primary"
    assert tissue_group("ccRCC_Metastasis") == "metastasis"
    assert tissue_group("Unknown") == ""
