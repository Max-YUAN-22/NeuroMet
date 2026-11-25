import numpy as np
import torch

from metacompass.v6_experiment import apply_scale, batches, fit_scale, masked_loss, scored_targets
from models.metabolic_v6 import MetabolicPredictor


def test_training_mask_and_complete_source_batches():
    x = np.arange(30, dtype=np.float32).reshape(10,3)
    x[:7,2] = np.nan
    scale = fit_scale(x)
    assert scale[2].tolist() == [True, True, False]
    assert not apply_scale(x,scale)[:,2].any()
    sources = np.array(["a"]*8 + ["b"]*2)
    for balanced in (False,True):
        rows = batches(sources,3,np.random.default_rng(9),balanced)
        assert set(np.concatenate(rows)) == set(range(10))
        assert all(len(set(sources[r]))==1 for r in rows)


def test_partial_assay_objective_and_fixed_panel_scoring():
    y = torch.tensor([[.2,float("nan")],[.5,float("nan")],[.7,float("nan")],[.9,float("nan")]])
    prediction = torch.randn(4,2,requires_grad=True)
    masked_loss(prediction,y).backward()
    assert torch.isfinite(prediction.grad).all()
    assert torch.count_nonzero(prediction.grad[:,1]) == 0
    truth=np.stack([np.arange(8.),np.ones(8)],axis=1)
    assert np.allclose(scored_targets(truth,np.ones_like(truth)), [0,np.nan],equal_nan=True)


def test_joint_predictor_predicts_without_assay_input():
    ports=(np.array([0,1]),np.array([2,3]),np.ones(2,np.float32))
    model=MetabolicPredictor(5,3,ports,width=8,joint=True)
    x=torch.randn(8,5)
    pred, hidden=model(x,return_state=True)
    loss=model.cross_modal_loss(hidden,torch.rand(8,3)) + pred.square().mean()
    loss.backward()
    assert torch.count_nonzero(model.port_weight.grad)>0
    model.eval()
    torch.testing.assert_close(model(x[:1])[0],model(x)[0])
