"""Regression checks for decoder routing and fitting boundaries."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from data_pipeline import research
from metacompass.architecture_clinical import MatchedReadout, fit_readout
from metacompass.architecture_evaluation import apply_projection, fit_projection, gene_basis
from metacompass.architecture_search import FAMILIES, candidate_plan
from models.proteomic_transfer import ProteinStudent
from models.research import HierarchicalMetabolicTower
from models.routed_metabolic import FinalFoundation, stage_a_tokens
from models.structured_interaction import StructuredStudent


@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_projection_and_heads_have_distinct_protein_gradients(device):
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("No MPS")
    torch.manual_seed(83)
    net = StructuredStudent(8,torch.eye(6),3,8,2).to(device).eval()
    raw = torch.randn(4,6,8,device=device,requires_grad=True)
    shared = net.project(net.adapt(raw))
    local = net.local_distill(shared)
    abundance,residual,program,glob = net.predict_projected(shared,0)
    values = {"abundance":abundance,"residual":residual,"program":program,"global":glob,"local":local}
    modules = {"adapter":net.adapter[1].weight,"shared":net.project.weight,"local":net.local_distill.weight,
               "program":net.contrast.weight,"global":net.distill.weight,"gene":net.gene_loadings}
    requested = [raw,*modules.values()]
    for key,value in values.items():
        grads = torch.autograd.grad(value.square().mean(),requested,retain_graph=True,allow_unused=True)
        assert grads[0].abs().sum()>0
        reachable = {g for g,t in zip(modules,grads[1:],strict=True) if t is not None and t.abs().sum()>0}
        expected = "gene" if key in {"abundance","residual"} else key
        assert reachable=={"adapter","shared",expected}
        if expected=="gene":
            assert grads[-1][int(key=="abundance")].count_nonzero()==0
        if key=="local":
            torch.testing.assert_close(value,net.protein_tokens(raw))


def test_averaging_offsets_matches_arithmetic_prediction_average():
    torch.manual_seed(32)
    net=ProteinStudent(8,torch.eye(5),3,8,2)
    raw=torch.randn(4,5,8)
    observed=net(raw,None)
    expected=[torch.stack(rows).mean(0) for rows in zip(*(net(raw,i) for i in range(3)),strict=True)]
    for a,b in zip(observed,expected,strict=True):
        torch.testing.assert_close(a,b,atol=1e-6,rtol=1e-6)


def test_mps_cached_foundation_context_and_final_layer_parity():
    if not torch.backends.mps.is_available():
        pytest.skip("No MPS")
    registry={"genes":["A","B","C"],"pathways":[{"genes":["A","B"]},{"genes":["B","C"]}],
              "enzymes":{"e1":["A"],"e2":["B","C"]}}
    model=HierarchicalMetabolicTower(registry,width=8,gene_width=4,layers=2,heads=2).to("mps").eval()
    x=torch.randn(5,3,device="mps")
    obs=torch.ones_like(x,dtype=torch.bool)
    with torch.no_grad():
        prefix=model.before_final_layer(x,obs)
        target=model.encode(x,obs)
    block=FinalFoundation(model).eval()
    extra=torch.rand(5,3,2,device="mps")
    result=stage_a_tokens(block,prefix,extra)
    torch.testing.assert_close(result[:,:2,:8],target,atol=2e-5,rtol=2e-5)
    torch.testing.assert_close(result[...,8:],extra)
    result[:,:2,:8].square().mean().backward()
    assert any(p.grad is not None for p in block.parameters())
    assert all(p.grad is None for p in model.parameters())


def test_hpo_candidates_contain_a_locked_freeze_contrast():
    cfg=json.loads((Path(__file__).resolve().parents[1]/"configs/architecture_search.json").read_text())
    rows=candidate_plan(cfg)
    assert len(rows)==20
    assert {r["family"] for r in rows}==set(FAMILIES)
    for family in FAMILIES:
        contrast=[r for r in rows if r["family"]==family and r["id"] in cfg["lockstep_foundation_arms"]]
        assert {r["foundation"] for r in contrast}=={"frozen","partial","staged"}
        assert len({json.dumps({k:v for k,v in x.items() if k not in {"id","foundation"}}) for x in contrast})==1


def test_pca_and_gene_contrasts_respect_axes():
    torch.manual_seed(42)
    fit=torch.randn(12,5,24)
    test=torch.randn(5,5,24)
    p=fit_projection(fit,8,21)
    assert apply_projection(test,p,8).shape==(5,5,8)
    mask=torch.tensor([[1.,0,1,0],[0,1,1,0]])
    basis=gene_basis(mask,4,42)
    assert basis.shape==(2,4,4)
    assert not basis[~mask.bool()].any()
    torch.testing.assert_close(basis.sum(1)[:,1:],torch.zeros(2,3),atol=1e-6,rtol=0)


def test_fitting_ignores_held_response_labels():
    torch.manual_seed(4)
    base=torch.randn(24)
    x=torch.randn(24,5,8)
    groups=np.repeat(["A","B","T"],8)
    y=np.tile([0,1],12)
    fit=(np.arange(24)%8<5) & (groups!="T")
    test=groups=="T"
    dev=~(fit|test)
    cfg={"threads":2,"readout_width":4,"structured_head_width":5,"selection_seed":97,
         "lr":.001,"weight_decay":.01,"min_delta":1e-5,"min_epochs":2,"epochs":3,
         "patience":2,"residual_l2":.05,"schedule":{"factor":.5,"patience":1,"min_lr":1e-7}}
    first=fit_readout(base,x,y,groups,fit,dev,test,cfg,"cpu",10)
    y[test]=1-y[test]
    second=fit_readout(base,x,y,groups,fit,dev,test,cfg,"cpu",10)
    np.testing.assert_array_equal(first[0],second[0])
    assert first[1]==second[1]
    head=MatchedReadout(4,5,5)
    torch.testing.assert_close(head(base,torch.randn(24,5,4)),base,atol=0,rtol=0)


def test_pair_assembly_omits_held_proteins(monkeypatch, tmp_path):
    class FakeArchive:
        def __init__(self,path):
            self.name=path.name
        def __enter__(self):
            return self
        def __exit__(self,*_):
            pass

    calls=[]
    def read(archive,name,protein):
        calls.append((archive.name,name,protein))
        return pd.DataFrame({"case":[1.]},index=["gene"]), None

    monkeypatch.setattr(research,"ZipFile",FakeArchive)
    monkeypatch.setattr(research,"read_matrix",read)
    study={n:SimpleNamespace(patients=["case"],report={x:{"source_member":n} for x in ("rna","protein")})
           for n in ("fit","hold")}
    out=research.read_pairs(tmp_path,study,["gene"],rna_only={"hold"})
    assert out["hold"][1] is None
    assert out["fit"][1].shape==(1,1)
    assert ("Proteome.zip","hold",True) not in calls
