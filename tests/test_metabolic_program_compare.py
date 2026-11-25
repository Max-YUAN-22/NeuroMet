from dataclasses import replace

import numpy as np
import pytest
from scipy.stats import rankdata

from metacompass.metabolic_program_compare import (
    WeightedRanks, check_pair, checked_prediction, combine_arms, donor_draws, macro,
)


def points():
    rna_rows = np.arange(8)
    truth = np.arange(8, dtype=np.float32)[:, None]
    return checked_prediction(donor=np.array([f"donor-{r}" for r in rna_rows]),
                              profile_row=rna_rows, target=np.array([6]), identity=np.array(["known"]),
                              truth=truth, predicted=truth + .25, ridge=truth,
                              supported=np.array([True]), scale=(np.array([2.]), np.array([3.]), np.array(False)))


def test_shared_study_draws_reuse_the_same_donor_counts():
    originals = {"a": np.array(["3", "1", "2"]), "b": np.array(["1", "3"])}
    draws, totals = donor_draws(originals, {"a": "study", "b": "study"}, 60, 3)
    assert totals == {"study": 3}
    np.testing.assert_array_equal(draws["a"][:, [1, 0]], draws["b"])


def test_weighted_midranks_equal_literal_repeat():
    values = np.array([[2., 3.], [2., 7.], [8., 7.], [5., 2.]])
    count = np.array([2, 0, 1, 3])
    actual = WeightedRanks(values, np.ones_like(values, bool)).normalized(np.broadcast_to(count[None, :, None], (1, 4, 2)))
    index = np.repeat(np.arange(4), count)
    literal = rankdata(values[index], axis=0)
    literal -= literal.mean(0)
    literal /= np.linalg.norm(literal, axis=0)
    for row in np.flatnonzero(count):
        np.testing.assert_allclose(actual[0, row] / np.sqrt(count[row]), literal[index == row][0])


def test_arms_reject_different_anchor_or_assay_scale():
    a = points()
    b = replace(a, predicted=a.truth - .25)
    np.testing.assert_array_equal(combine_arms([a, b], "example").predicted, a.ridge)
    with pytest.raises(ValueError, match="Ridge"):
        combine_arms([a, replace(b, ridge=b.ridge + 1)], "example")
    with pytest.raises(ValueError, match="scale"):
        check_pair(a, replace(b, scale=(np.array([3.]),) + a.scale[1:]), "example")


def test_missing_lipid_study_keeps_composite_undefined():
    out = macro({"A": .4, "L": None}, ["A", "L"],
                {"A": "abundance", "L": "lipid"}, {"abundance": .7, "lipid": .3})
    assert out["metabolite"] == .4
    assert out["lipid"] is None and out["metabolism"] is None
