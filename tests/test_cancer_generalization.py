"""Synthetic fixtures verify holdout gates and evaluation behavior."""

from types import SimpleNamespace

import numpy as np
import pytest

from metacompass.cancer_generalization import cancer_partitions, pathway_rank_inputs, vector_spearman, validate_foundation


def test_patient_grouping_excludes_dev_alias_and_expression_copy():
    samples = [f"s{i}" for i in range(12)]
    dev = [f"d{i}" for i in range(13)]
    studies = {
        "held": SimpleNamespace(patients=samples, identities={s: (s,) for s in samples}),
        "dev": SimpleNamespace(patients=dev, identities={s: (s if i else "s0",) for i, s in enumerate(dev)}),
    }
    rna = {"held": np.arange(12)[:, None], "dev": np.array([33, 2, *range(45, 56)])[:, None]}
    train, test, removed = cancer_partitions(studies, rna, ["held"], [], {"split_seed": 3, "validation_fraction": .2})
    assert len(test["held"]) == 12
    assert removed == {"held": 0, "dev": 2}
    assert min(np.r_[train["dev"]["train"], train["dev"]["validation"]]) == 2


def test_foundation_gate_rejects_patient_or_domain_exposure():
    study = {"A": SimpleNamespace(patients=["shared"])}
    state = {"sources": {"tcga": None, "counts": {"B": 10}},
             "exposed_patient_ids": [], "withhold_cptac_studies": ["A"]}
    validate_foundation(state, ["A"], [], study)
    for other in ({"exposed_patient_ids": ["shared"]}, {"sources": {"tcga": {}, "counts": {}}}):
        with pytest.raises(ValueError, match="outer exposure"):
            validate_foundation(state | other, ["A"], [], study)


def test_common_rank_support_and_same_scoring_mask_for_pathways():
    target = np.array([[1., 1, 1], [2, 2, np.nan], [3, 3, 3], [4, 4, 4]])
    predicted = np.nan_to_num(target, nan=1e6)
    scores, n = vector_spearman(target, [predicted, np.zeros_like(target)], minimum=3)
    np.testing.assert_allclose(scores, [[1, 1, 1], [0, 0, 0]])
    np.testing.assert_array_equal(n, [4, 4, 3])
    a, observed = pathway_rank_inputs(target, [predicted], np.ones((1, 3), dtype=int), .5)
    np.testing.assert_allclose(a[0], a[1])
    assert np.isnan(a[0][1, 0])
    assert observed[1, 0] == 2
