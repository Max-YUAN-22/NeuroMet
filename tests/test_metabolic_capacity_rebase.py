from types import SimpleNamespace

import numpy as np

from metacompass.metabolic_capacity_rebase import rebase
from metacompass.metabolic_program_train import final_anchor_rows


def test_validation_donors_join_only_final_ridge_support():
    panel = SimpleNamespace(fit=[1, 5], calibration=[0, 6], encoder_dev=[2, 7], monitor=[3, 4])
    assert final_anchor_rows(panel).tolist() == [0, 1, 2, 5, 6, 7]
    assert panel.fit == [1, 5]


def test_rebase_preserves_corrections_and_missing_support(tmp_path):
    path = tmp_path / "old.npz"
    np.savez(path, rows=[5, 7], donor=["a", "b"], targets=[0, 1], identity=["known", "unknown"],
             ridge=[[2., np.nan], [0., np.nan]], pairwise_fixed=[[2.25, np.nan], [-.25, np.nan]],
             truth=[[1., 2.], [3., 4.]], absolute=[[5., 6.], [7., 8.]])
    with np.load(path, allow_pickle=False) as data:
        outcome = rebase(data, np.array([5, 7]), np.array([[1., 2.], [3., 3.5]]),
                         np.array([[4., 0.], [5., 0.]]))
    np.testing.assert_allclose(outcome["pairwise_fixed"], [[4.25, np.nan], [4.75, np.nan]])
    np.testing.assert_array_equal(outcome["absolute"], [[5., 6.], [7., 8.]])
    np.testing.assert_array_equal(outcome["truth"], [[1., 2.], [3., 3.5]])
