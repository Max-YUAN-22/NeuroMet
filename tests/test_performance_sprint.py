"""Behavioral tests for the locked sprint interfaces."""
import numpy as np
import pandas as pd
import pytest
import torch

from metacompass.sprint_clinical import head_search, select_base
from metacompass.sprint_evaluation import summarize
from metacompass.sprint_training import choose, schedule_factor
from metacompass.sprint_trans import discover, fit_groupwise, predict
from models.pathway_routing import PathwayProteinHead
from models.sprint_decoder import MultiscaleProteinHead, masked_rank_loss


@pytest.mark.parametrize("device", ["mps","cpu"])
def test_rank_objective_ignores_unmeasured_proteins(device):
    if device=="mps" and not torch.backends.mps.is_available():
        pytest.skip("No MPS")
    y=torch.arange(12,dtype=torch.float32,device=device).expand(2,-1).T.clone()
    y[1,0]=torch.nan
    y[:,1]=torch.nan
    good=torch.arange(12,dtype=torch.float32,device=device).expand(2,-1).T.clone().requires_grad_()
    assert float(masked_rank_loss(good,y).detach())==pytest.approx(-1)
    assert float(masked_rank_loss(-good,y).detach())==pytest.approx(1)
    masked_rank_loss(good,y).backward()
    assert good.grad[~y.isfinite()].count_nonzero()==0


def test_trans_decoder_is_identity_at_warm_start():
    torch.manual_seed(17)
    m=torch.rand(17,7)
    old=PathwayProteinHead(12,m,3,True)
    new=MultiscaleProteinHead(12,m,3)
    new.load_state_dict(old.state_dict(),strict=False)
    x=torch.rand(2,7,12)
    for l,r in zip(old(x,None),new(x,None),strict=True):
        torch.testing.assert_close(l,r,atol=0,rtol=0)


def test_weighted_trans_model_excludes_cis_and_respects_missing_targets():
    rng=np.random.default_rng(45)
    x=rng.normal(size=(160,3)).astype(np.float32)
    y=np.full_like(x,np.nan)
    y[:,0]=x[:,1]*2
    cov=np.array([[9,0,0],[1,9,0],[0,0,9]],dtype=np.float32)
    idx=discover(cov,1)
    assert not np.any(idx==np.arange(3)[:,None])
    estimate=fit_groupwise(x,y,np.ones(len(y),dtype=np.float32),idx,[.001])[.001]
    assert np.allclose(estimate[1:],0)
    np.testing.assert_allclose(predict(x,idx,estimate)[:,0],y[:,0],rtol=.001)


def test_exact_same_warmup_and_promotion_schedule_for_budgets():
    assert 0 < schedule_factor(1,3,44) < schedule_factor(3,3,44)
    assert schedule_factor(3,3,44) > schedule_factor(16,3,44) > schedule_factor(44,3,44)
    samples=[{"score":.5,"settings":{"id":"mid","width":192}},
             {"score":.4,"settings":{"id":"wide","width":384}}]
    assert choose(samples,1)[0]["settings"]["id"]=="mid"
    assert choose(samples,1,True)[0]["settings"]["id"]=="wide"


def test_nested_clinical_choice_and_prediction_ignore_outer_labels():
    groups=np.repeat(list("ABCDE"),10)
    y=np.tile([0,1],25)
    rng=np.random.default_rng(12)
    scores=rng.normal(size=(len(y),5))
    x=rng.normal(size=(len(y),9))
    kernel=x@x.T/9
    fit=groups!="E"
    test=~fit
    cfg={"seed":35}
    base_choice,blocks,_=select_base(scores,y,groups,fit,cfg)
    baseline=np.zeros(int(test.sum()))
    def fit_model(labels):
        return head_search({"raw":kernel},["raw"],scores,labels,groups,fit,test,
                           base_choice,blocks,baseline,cfg)
    before=fit_model(y)
    y2=y.copy()
    y2[test]=1-y2[test]
    after=fit_model(y2)
    np.testing.assert_array_equal(before[0],after[0])
    assert before[1:3]==after[1:3]


def test_held_protein_summary_preserves_fixed_support_and_program_labels(tmp_path):
    target = np.arange(14, dtype=np.float32)[:, None]
    gene = np.concatenate([target, target], axis=1)
    gene[8:, 1] = np.nan
    outputs = {"sprint_locked": (gene, target), "pr14_3019": (-gene, -target),
               "pr14_7133": (-gene, -target)}
    summarize({"study": ((gene, target), outputs)}, tmp_path, {"seed": 4},
              (["G1", "G2"], ["program"]))
    details = pd.read_csv(tmp_path / "features.csv")
    chosen = details[details["method"].eq("sprint_locked")].set_index("feature")
    assert chosen.loc["program", "spearman"] == pytest.approx(1)
    assert chosen.loc["G1", "measured"] == 14
    assert np.isnan(chosen.loc["G2", "spearman"])
