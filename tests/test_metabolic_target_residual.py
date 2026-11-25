from types import SimpleNamespace

import numpy as np
import torch

from metacompass.metabolic_target_residual import ConditionedHead


def test_target_slope_uses_unique_observed_calibration_donors():
    device = torch.device("cpu")
    donors = np.array(["a"] * 12 + [str(k) for k in range(12)])
    y = torch.ones((len(donors), 2))
    y[12:, 0] = torch.nan
    panel = SimpleNamespace(label="test", task="abundance", donor=donors, targets=[0, 1], y=y)
    x = torch.ones(len(donors), 2, 4)
    readout = ConditionedHead([panel], 4, device, "target_shrinkage", {}, {"test": np.ones(len(donors), bool)})
    assert torch.count_nonzero(readout(panel, x)) == 0
    readout(panel, x).sum().backward()
    assert readout.local["test"].grad.tolist() == [0, len(donors)]
