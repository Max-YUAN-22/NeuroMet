import numpy as np
import pytest
import torch

from metacompass.metabolic_program_data import nested_partition
from metacompass.metabolic_residual_cv import ranking
from metacompass.metabolic_frozen_cv import mix


@pytest.mark.parametrize("n", [2,3])
def test_nested_folds_keep_repeated_donors_together_and_exclude_protected(n):
    donors=np.repeat(np.array([f"donor-{i}" for i in range(77)]), 2)
    fit=np.repeat(np.arange(77)<69,2)
    seen=np.zeros(len(donors),int)
    for outer in range(3):
        use=np.zeros(len(donors),int)
        for arm in range(n):
            support,query,calib=nested_partition(donors,fit,outer,n,arm,3019)
            assert not (support & query).any() and not (support & calib).any()
            assert set(donors[support]).isdisjoint(donors[query|calib])
            assert np.array_equal(support|query|calib, fit)
            use += calib
        assert np.array_equal(use, fit & ~query)
        seen += query
    assert np.array_equal(seen,fit)


@pytest.mark.parametrize("mode", ["pairwise","listwise"])
def test_rank_gradients_ignore_missing_ties_and_small_lists(mode):
    values = torch.tensor([[.5,2.,7.,.2],[.2,1.,5.,.3],[.3,3.,6.,.9],[.4,0.,4.,.7]],requires_grad=True)
    truth = torch.tensor([[1.,2.,1.,0.],[1.,3.,1.,0.],[2.,4.,1.,0.],[3.,5.,1.,0.]])
    valid = torch.tensor([[True,True,True,False],[True,False,True,False],
                          [True,True,True,False],[True,True,True,False]])
    loss, pairs, lists=ranking(values,truth,valid,mode)
    loss.backward()
    assert pairs==5 and lists==1
    assert torch.isfinite(values.grad).all() and torch.count_nonzero(values.grad[:,0])
    assert torch.count_nonzero(values.grad[:,1:])==0


def test_nonnegative_kernel_mixing_keeps_psd():
    x=np.arange(15.).reshape(5,3)
    k=x@x.T
    mixed,_=mix((k,k),(np.eye(len(x)),k),.5)
    assert np.linalg.eigvalsh(mixed).min() >= .49
    with pytest.raises(ValueError):
        mix((k,k),(k,k),-.01)
