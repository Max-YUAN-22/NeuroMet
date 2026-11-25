from collections import Counter
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from data_pipeline.v3_foundation_data import normalization_id
from data_pipeline.v3_network import compile_graph, typed_rewire
from metacompass.v3_adaptation import Fold, loss_fn, parameters
from models.foundation_v3 import FoundationV3, MetaboliteHead, StableLayerNorm


def example():
    net={"compartments":{"c":"cytosol","e":"extracellular"},
         "metabolites":{"a":{"compartment":"c"},"b":{"compartment":"c"},"d":{"compartment":"e"}},
         "reactions":{
             "r0":{"gpr":{"and":[{"gene":"A"},{"gene":"B"}]},
                   "reversible":True,"lower_bound":-2,"upper_bound":2,
                   "substrates":[["a",2]],"products":[["b",1]]},
             "r1":{"gpr":{"or":[{"gene":"A"},{"gene":"B"}]},
                   "reversible":False,"lower_bound":0,"upper_bound":4,
                   "substrates":[["b",1]],"products":[["d",1]]},
             "r2":{"gpr":None,"reversible":False,"lower_bound":0,"upper_bound":0,
                   "substrates":[["a",1]],"products":[["d",1]]}
         }}
    compounds=[{"id":"m0","gem_species":["a","d"]},{"id":"m1","status":"unmapped"}]
    axis={"genes":["A","B","C","D"],"ensembl":dict(zip("ABCD","ABCD",strict=True))}
    return net,compounds,axis


def build(kind="real"):
    return compile_graph(*example(),kind,17,cap=None)


def test_boolean_gates_keep_compound_direction_and_missing_support():
    graph=build()
    model=FoundationV3(graph,32,2,6)
    x=torch.tensor([[-2.,2.,0.,0.],[-2.,2.,0.,0.]])
    present=torch.tensor([[True,True,True,True],[False,True,True,True]])
    score,support=model.evaluate_gpr(x,present)
    assert score[0,0]<score[0,1]
    assert support[1].tolist()==[0,1,0]
    assert model.directions.tolist()==[[1,1],[1,0],[0,0]]
    assert dict((tuple((r,s,port)),c) for r,s,port,c in graph["edges"])[(0,0,0)]==2
    assert graph["species_compartment"][-1] != graph["species_compartment"][0]


def test_rewiring_preserves_endpoint_degrees_and_reaction_coefficient():
    edges=[[r,r,role,float(1+r)] for r in range(14) for role in (0,1)]
    types=[i%2 for i in range(14)]
    categories=[i%3 for i in range(14)]
    changed,n=typed_rewire(edges,types,categories,7)
    assert n>0 and changed!=edges
    assert Counter((r,t,types[s],v) for r,s,t,v in edges)==Counter((r,t,types[s],v) for r,s,t,v in changed)
    assert Counter((s,t,categories[r]) for r,s,t,_ in edges)==Counter((s,t,categories[r]) for r,s,t,_ in changed)


def test_gene_and_assay_decoder_budget_matches_generic():
    a,b=build(),build("generic")
    real=FoundationV3(a,32,2,6)
    other=FoundationV3(b,32,2,6)
    assert sum(p.numel() for p in real.parameters())==sum(p.numel() for p in other.parameters())
    assert {i for i,_ in a["assay_links"]}=={i for i,_ in b["assay_links"]}
    assert b["kind"]=="generic"


@pytest.mark.parametrize("device",["cpu","mps"])
def test_gradient_flows_from_masked_rna_and_measured_metabolites(device):
    if device=="mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    torch.manual_seed(17)
    cpu=FoundationV3(build(),32,2,6,dropout=0).eval()
    network=deepcopy(cpu).to(device).eval()
    head=MetaboliteHead(32,6,2,0).to(device)
    x=torch.randn(3,4)
    mask=torch.tensor([[True,True,False,True]]).expand_as(x)
    a,b=x.to(device),mask.to(device)
    z,r,m=network.node_embeddings(a,b)
    assert [z.shape[-1],r.shape[-1],m.shape[-1]]==[32,32,32]
    prediction=network.reconstruct(a,b)
    torch.testing.assert_close(prediction.detach().cpu(),cpu.reconstruct(x,mask).detach(),rtol=1e-4,atol=2e-5)
    prediction.square().mean().backward()
    assert all(p.grad is not None and p.grad.abs().sum()>0
               for p in (network.rxn_id,network.species_id,network.gene_id))
    y=head(*network.metabolite_features(a,b))
    head.zero_grad()
    y[:,0].sum().backward()
    assert head.local.grad[0].abs().sum()>0
    assert torch.equal(head.local.grad[1],torch.zeros_like(head.local.grad[1]))


def test_partial_updates_only_deep_representation_parameters():
    model=FoundationV3(build(),32,4,6)
    head=MetaboliteHead(32,6,2)
    _,p=parameters(model,head,"partial",.001)
    assert p>0 and not model.gene_id.requires_grad
    assert not model.blocks[0].direction.requires_grad
    assert model.blocks[-1].direction.requires_grad
    assert model.graph_pool.weight.requires_grad


def test_residual_loss_allows_zero_unmeasured_gradient():
    rng=torch.Generator().manual_seed(5)
    residual=torch.rand((10,2),generator=rng,requires_grad=True)
    target=torch.rand((10,2),generator=rng)
    known=torch.tensor([[True,False]]).expand_as(target)
    value=loss_fn(residual,torch.full_like(target,.5),target,[np.arange(10)],known)
    value.backward()
    # Missing labels can regularize a forecast toward zero but cannot enter the supervised term.
    grad=residual.grad.clone()
    target[:,1]=100.
    residual.grad=None
    loss_fn(residual,torch.full_like(target,.5),target,[np.arange(10)],known).backward()
    torch.testing.assert_close(grad,residual.grad)


def test_crossfit_never_uses_the_same_reference_study_targets():
    rng=np.random.default_rng(30)
    x=rng.standard_normal((18,4)).astype(np.float32)
    groups=np.repeat(["a","b"],9)
    y=rng.uniform(size=(18,1)).astype(np.float32)
    def test(z):
        return Fold.crossfit(SimpleNamespace(rna=(x,x),relative=z,train_studies=("a","b"),group=groups))
    start=test(y)
    y[:9]=10
    end=test(y)
    np.testing.assert_allclose(start[:9],end[:9])
    assert not np.allclose(start[9:],end[9:])
    assert normalization_id("c3l-00101-A")==normalization_id("C3L-00101-T")

@pytest.mark.parametrize("device",["cpu","mps"])
def test_normalization_passes_an_exact_zero_adjoint(device):
    if device=="mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    norm=StableLayerNorm(128).to(device)
    linear=torch.nn.Linear(128,123).to(device)
    torch.nn.init.zeros_(linear.weight)
    x=torch.linspace(-2.,2.,140*128,device=device).reshape(140,128).requires_grad_()
    linear(norm(x)).sum().backward()
    assert norm.weight.grad.count_nonzero().item()==0
    assert norm.bias.grad.count_nonzero().item()==0
    assert x.grad.count_nonzero().item()==0
