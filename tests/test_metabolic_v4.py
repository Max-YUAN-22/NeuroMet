from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from metacompass.v4_ccle import rows_in_role, shuffled
from data_pipeline.download import file_digest
from data_pipeline.metabolic_v3 import json_file
from metacompass.metabolite_benchmark import STUDIES
from metacompass.v4_experiment import load_forecasts, write_forecast
from metacompass.v4_kernels import assay_ports, regression


def test_reservation_quarantines_cross_lineage_donors_and_expression_duplicates():
    samples = pd.DataFrame({
        "case": ["a", "a", "b", "c", "d", "d", "e"],
        "depmap_id": list("ABCDEFG"),
        "sample_id": list("ABCDEFG"),
        "lineage": ["Skin", "Lung", "Skin", "Lung", "Skin", "Skin", "Lung"],
        "profile": ["i", "j", "j", "k", "m", "n", "j"],
    })
    index, crossed = rows_in_role(samples)
    assert crossed == 1
    assert index.tolist() == [1, 3, 4]


def test_shuffling_preserves_joint_missingness_inside_each_reference_study():
    class Fold:
        train_studies = ("a", "b")
        group = np.array(["a", "a", "a", "b", "b", "b"])
        y = np.array([[1, 2], [2, np.nan], [3, 4], [6, 5], [7, 4], [9, np.nan]])

    original = Fold()
    control = shuffled(original, 3019)
    assert control.y is not original.y
    for study in original.train_studies:
        use = original.group == study
        assert np.array_equal(
            np.nan_to_num(original.y[use])[np.argsort(original.y[use, 0])],
            np.nan_to_num(control.y[use])[np.argsort(control.y[use, 0])],
        )


def test_port_directions_and_duplicate_compartments():
    graph = {
        "reaction_class": [[False, False, True], [False, True, False], [True, True, True]],
        "edges": [[0, 0, 0, 2.], [0, 1, 0, 1.], [1, 0, 1, 3.], [2, 0, 1, 1.]],
        "assay_links": [[0, 0], [0, 1]],
    }
    assert assay_ports(graph) == {0: [(0, 0, 2.), (1, 0, 3.), (2, 0, 1.), (2, 1, 1.)]}


def test_weighted_kernel_matches_explicit_centered_primal_fit():
    a = np.array([[1, 2], [2, 0], [4, 2], [6, -1.]])
    b = np.array([[0, 1], [2, 3.]])
    y = np.array([.3, .1, .7, .9])
    weights = np.array([.5, .5, 1.5, 1.5])
    strength = 1.3
    center = np.average(a, axis=0, weights=weights)
    mean = np.average(y, weights=weights)
    aw = (a-center) * np.sqrt(weights[:, None])
    bw = np.sqrt(weights) * (y-mean)
    coef = np.linalg.solve(aw.T@aw + strength/len(a)*np.eye(2), aw.T@bw)
    result = regression(a@a.T, b@a.T, y, strength, weights)
    assert np.allclose(result, mean + (b-center)@coef)


def test_invalid_forecast_rejected_before_a_file_is_written(tmp_path):
    path = tmp_path/"forecast.npz"
    with pytest.raises(ValueError, match="Invalid forecast"):
        write_forecast(path, {"real": np.array([[np.nan]])}, np.array([True]))
    assert not path.exists()


def test_modified_forecast_cannot_be_scored(tmp_path):
    source = tmp_path/"source"
    source.mkdir()
    config = tmp_path/"config.json"
    json_file(config, {})
    paths = {study: tmp_path/f"{study}.local.npz" for study in STUDIES}
    for path in paths.values():
        write_forecast(path, {"real": np.array([[.25]])}, np.array([True]))
    json_file(tmp_path/"lock.json", dict(config_sha256=file_digest(config), inputs={},
                                        forecasts={s: file_digest(p) for s, p in paths.items()}))
    data = SimpleNamespace(path=source)
    args = SimpleNamespace(config=config)
    assert load_forecasts(tmp_path, data, args)[STUDIES[0]]["real"].item() == .25
    write_forecast(paths[STUDIES[0]], {"real": np.array([[.75]])}, np.array([True]))
    with pytest.raises(ValueError, match="Forecast changed"):
        load_forecasts(tmp_path, data, args)
