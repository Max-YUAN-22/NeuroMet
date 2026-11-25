import numpy as np
import pytest

from metacompass.metabolic_cmuh_geometry import RNA, alignment, paired_contrasts, u_center


def test_off_diagonal_alignment_removes_self_similarity_and_recognizes_duplicate_kernel():
    rng = np.random.default_rng(3019)
    views = {name: rng.normal(size=(12, 5)) for name in RNA}
    grams = {name: value @ value.T for name, value in views.items()}
    gram = grams["raw"]
    centered = u_center(gram)
    np.testing.assert_allclose(centered.sum(1), 0, atol=1e-12)
    np.testing.assert_array_equal(np.diag(centered), np.zeros(len(gram)))
    grams["frozen"] = 3 * gram + np.diag(np.arange(len(gram)))
    result = alignment(grams)
    assert result["frozen_alignment_with_rna"]["raw"] == pytest.approx(1)
    assert result["frozen_squared_norm_outside_rna_kernel_span"] == pytest.approx(0, abs=1e-12)


def test_paired_kernel_matches_explicit_within_donor_feature_differences():
    values = np.arange(27, dtype=float).reshape(9, 3) ** 2
    donors = np.array(["a", "b", "c", "d", "b", "c", "d", "a", "unpaired"])
    tissues = np.array(["NT", "TP", "NT", "NT", "NT", "TP", "TP", "TP", "NT"])
    counts, pairs = paired_contrasts({"raw": values @ values.T}, donors, tissues)
    difference = values[[7, 1, 5, 6]] - values[[0, 4, 2, 3]]
    assert pairs == 4
    np.testing.assert_allclose(counts["raw"], difference @ difference.T)
