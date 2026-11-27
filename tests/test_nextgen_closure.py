import numpy as np

from course_benchmark.metrics import Panel
from metacompass.nextgen_cardiac_rebuild import EXPECTED, gate_passed
from scripts.audit_nextgen_v12 import METHODS, fold_scores, standardize


def test_fair_scoring_is_invariant_to_fold_location_and_scale():
    rng = np.random.default_rng(3019)
    labels = rng.normal(size=(30, 2))
    fold = np.repeat(np.arange(3), 10)
    values = rng.normal(size=labels.shape)
    values[:, 1] = 0.3
    predictions = {method: values * (i + fold[:, None] + 1) + 10. * (i + 1) * fold[:, None]
                   for i, method in enumerate(METHODS)}
    predictions[METHODS[-1]][0, 0] = np.nan
    panel = Panel("test", "study", "metabolite", np.arange(30).astype(str),
                  np.array(["t", "s"]), np.array([True, True]), labels, predictions)
    normalized = standardize(panel, fold).predictions
    for prediction in normalized.values():
        np.testing.assert_allclose(prediction, normalized["Ridge"], atol=1e-13)
        assert np.all(prediction[:, 1] == 0.)
        assert np.isnan(prediction[0, 0])
    macro, _ = fold_scores([(panel, fold)], boot=20)
    assert len(macro) == 2 * len(METHODS)
    assert all(row["folds"] == 3 and abs(row["paired_delta"]) < 1e-12 for row in macro)
    assert all(np.allclose(row["paired_ci95"], [0., 0.], atol=1e-12) for row in macro)


def test_cardiac_gate_checks_both_registered_support_and_archive_precision():
    panels = {
        assay: {"paired": {"macro": [{"method": "raw", "endpoint": "all", "targets": n,
                                      "observations": cells, "mean_rho": rho + 0.00003}]}}
        for assay, (n, cells, rho) in EXPECTED.items()
    }
    assert gate_passed(panels)
    panels["AN005083"]["paired"]["macro"][0]["observations"] -= 1
    assert not gate_passed(panels)
    panels["AN005083"]["paired"]["macro"][0]["observations"] += 1
    panels["AN005082"]["paired"]["macro"][0]["mean_rho"] += 0.00010
    assert not gate_passed(panels)
