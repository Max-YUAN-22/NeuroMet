import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from data_pipeline.download import file_digest
from metacompass.v8_perturb import collect_counts
from metacompass.v8_optimization import TrainingOptions, internal_donor_mask, sample_batch, sample_targets
from metacompass.v8_search import ARMS, compatible, make_plan
from metacompass.v8_tahoe_matched import offsets, transfer_holdout, treatment
from metacompass.v8_train import fold_seed, loss, selection_scores
from metacompass.v8_upstream import LoRA, projection_matrix, transcribe
from models.metabolic_v8 import Cross, MetaQuery, PrivilegedTeacher, V8Config


def spec():
    return V8Config(width=16,latents=6,heads=4,gene_reads=2,latent_blocks=2)


def test_target_chunk_retrieval_preserves_full_attention_and_gradients():
    torch.manual_seed(1)
    branch=Cross(16,4)
    tokens=torch.randn(2,11,16,requires_grad=True)
    query=torch.randn(2,7,16)
    valid=torch.ones(2,11,dtype=torch.bool)
    valid[0,2]=False
    full=branch(query,tokens,valid)
    kv=branch.key_value(tokens)
    pieces=torch.cat([branch(q,available=valid,kv=kv) for q in query.split(2,1)],dim=1)
    torch.testing.assert_close(full,pieces,atol=1e-6,rtol=1e-5)
    (gradient,)=torch.autograd.grad(full.square().sum(),tokens)
    assert torch.count_nonzero(gradient[:, -1])>0
    assert torch.count_nonzero(gradient[0,2])==0


def test_unseen_query_is_independent_of_private_target_id():
    model=MetaQuery(12,8,2,5,spec(),descriptors=3)
    ix=torch.tensor([1,3])
    same_gene=torch.tensor([[4],[4]])
    drug=torch.tensor([4,4])
    condition=torch.tensor([0])
    unseen=torch.tensor([False,False])
    chemical=torch.tensor([[1.,0.,1.],[1.,0.,1.]])
    q=model.query(ix,drug,condition,model.gene.identities,same_gene,unseen,chemical)
    torch.testing.assert_close(q[:,0],q[:,1])
    q1=model.query(ix,drug,condition,model.gene.identities,same_gene,unseen,chemical*0.)
    assert not torch.allclose(q,q1)


def test_latent_loss_reaches_full_genes_and_never_requires_teacher_gradients():
    model=MetaQuery(14,7,2,5,spec())
    teacher=PrivilegedTeacher(7,2,spec())
    log=torch.rand(3,14)
    valid=torch.ones_like(log,dtype=torch.bool)
    gene,latent=model.representations(log,log,log,valid,None)
    q=torch.randn(3,5,16)
    y,sigma=model.retrieve(q,gene,latent,valid,route="latent")
    targets=torch.arange(7)[None].expand(3,-1)
    source=torch.zeros_like(targets)
    values=torch.randn(3,7)
    have=values>0
    with torch.no_grad():
        privileged=teacher.encode(targets,values,source,have)
    alignment=1-torch.nn.functional.cosine_similarity(model.aligned(latent),privileged).mean()
    (loss(y,sigma,torch.randn_like(y))+alignment).backward()
    assert model.states.queries.grad.abs().sum()>0
    assert model.gene.expression[0].weight.grad.abs().sum()>0
    assert model.signed_weights.weight.grad is None
    assert all(p.grad is None for p in teacher.parameters())


def test_integer_count_recovery_and_masks():
    raw=np.array([[1.5,2.],[3.,4.],[8.,8.]])
    group=np.array([0,0,-1])
    counts=collect_counts(raw,group,1,np.array([2,1,8]))
    np.testing.assert_array_equal(counts.toarray(),[[6,8]])
    with pytest.raises(ValueError,match="integer counts"):
        collect_counts(raw,group,1)


def test_bulkformer_unit_contract_and_lora():
    v=transcribe(np.array([[2.,np.nan]]),("a","b"),("c","b","a"))
    np.testing.assert_allclose(v,[[-10.,-10.,2*np.log(2)]])
    base=nn.Linear(7,5)
    wrapper=LoRA(base,2)
    x=torch.rand(3,7)
    torch.testing.assert_close(wrapper(x),base(x),rtol=0,atol=0)
    wrapper(x).square().sum().backward()
    assert base.weight.grad is None
    assert wrapper.out_projection.weight.grad.count_nonzero()>0


def test_bulkformer_projection_is_seeded_and_float32():
    p=projection_matrix(8,4,torch.device("cpu"))
    assert p.shape==(8,4) and p.dtype==torch.float32
    torch.testing.assert_close(p,projection_matrix(8,4,torch.device("cpu")),rtol=0,atol=0)
    with pytest.raises(ValueError,match="Projection width"):
        projection_matrix(8,9,torch.device("cpu"))


def test_tahoe_treatment_matching_and_centering():
    assert treatment("[('compound', 0.05, 'uM')]")==("compound",.05)
    assert treatment("[('DMSO_TF', 0.05, 'uM')]") is None
    assert treatment("[('compound', 0.05, 'nM')]") is None
    assert treatment("[('compound', 0.05, 'uM'), ('other', 0.05, 'uM')]") is None
    y=np.array([[1.],[3.],[5.],[20.],[100.],[300.]],np.float32)
    compound=np.array(["a","a","a","a","a","a"])
    dose=np.array([.05,.05,.05,5.,.05,5.])
    line=np.array(["X","X","Y","Y","Z","Z"])
    held=np.array([False,False,False,False,True,True])
    np.testing.assert_allclose(offsets(y,compound,dose,line,held).ravel(),[5.,5.,2.,2.,3.,20.])


def test_tahoe_transfer_holdout_matches_alternate_cell_line_from_same_donor(tmp_path,monkeypatch):
    models=tmp_path/"Model.csv"
    models.write_text("ModelID,PatientID,RRID\nACH-000001,PT-1,CVCL_0001\n"
                      "ACH-000002,PT-1,CVCL_0002\nACH-000003,PT-2,CVCL_0003\n")
    split=tmp_path/"split.npz"
    np.savez(split,held=np.array([True]),donor=np.array([hashlib.sha256(b"depmap/PT-1").hexdigest()]))
    receipt=tmp_path/"manifest.json"
    receipt.write_text(json.dumps({"sha256":{"split.npz":file_digest(split)}}))
    published=pd.DataFrame({"Cell_ID_DepMap":["ACH-000002"],"Cell_ID_Cellosaur":["CVCL_0002"]})
    monkeypatch.setattr(pd,"read_parquet",lambda *args, **kwargs:published)
    identities,held,unresolved=transfer_holdout({"CVCL_0002","CVCL_0003","CVCL_0004"},receipt,
                                               tmp_path/"tahoe.parquet",models)
    assert identities["CVCL_0002"]=="depmap/PT-1"
    assert held=={"CVCL_0002"} and unresolved=={"CVCL_0004"}


def test_search_core_arms_have_balanced_compatible_budget():
    plan=make_plan()
    assert plan['core_counts']==dict.fromkeys(ARMS,63)
    assert len({trial['id'] for trial in plan['trials']})==len(plan['trials'])
    assert all(compatible(trial['configuration']) and trial['split']=='inner' for trial in plan['trials'])
    assert all(not compatible(trial['configuration']) for trial in plan['rejected_by_compatibility'])
    assert make_plan(10000)['core_reference_gpu_hours']>plan['core_reference_gpu_hours']


def test_inner_split_keeps_out_outer_and_groups_duplicate_donors():
    donors=np.array([f'donor-{i//2}' for i in range(400)])
    outer=np.arange(len(donors))<30
    inner=internal_donor_mask(donors,outer)
    assert inner.any() and not (inner & outer).any()
    np.testing.assert_array_equal(inner[::2],inner[1::2])


def test_balanced_assay_batches_preserve_donors_and_sample_observed_targets():
    protein = SimpleNamespace(label="protein", global_rows=np.arange(8), train=np.arange(8))
    phosphosite = SimpleNamespace(label="phosphosite", global_rows=np.arange(8), train=np.arange(2, 8))
    study = SimpleNamespace(prepared=SimpleNamespace(donors=np.repeat(["A", "B", "C", "D"], 2)),
                            slices=[protein, phosphosite])
    tasks = {"protein": [protein], "phosphosite": [phosphosite]}
    options = TrainingOptions(sampling="task-assay-balanced", donor_balanced=True, observed_targets_only=True)
    rng, queues = np.random.default_rng(7), {}
    for step in range(6):
        panel, positions = sample_batch(study, tasks, queues, rng, options, step, 5)
        assert panel is (protein if step % 2 == 0 else phosphosite)
        donors = study.prepared.donors[panel.global_rows[positions]]
        assert len(set(donors)) == len(positions)
        assert set(positions) <= set(panel.train)
    labels = np.array([[np.nan, 0., np.nan], [1., np.nan, np.nan]])
    np.testing.assert_array_equal(sample_targets(np.arange(3), labels, [0], 3, rng, True), [1])


def test_balanced_point_loss_weights_donors_equally_with_missing_targets():
    predicted = torch.zeros((2, 2))
    measured = torch.tensor([[0., 0.], [2., torch.nan]])
    assert loss(predicted, predicted, measured, balanced=True).item() == pytest.approx(.75)
    assert loss(predicted, predicted, measured).item() == pytest.approx(.5)


def test_metabolism_selection_requires_both_primary_endpoints():
    first = selection_scores({"abundance": .2, "lipid": .4, "protein": .99})
    assert first["metabolism"] == pytest.approx(.26)
    assert first["overall"] > first["metabolism"]
    assert selection_scores({"abundance": .4, "lipid": float("nan")})["metabolism"] is None
    assert fold_seed(3019, "metabolite_A") == fold_seed(3019, "metabolite_A")
    assert fold_seed(3019, "metabolite_A") != fold_seed(3019, "metabolite_B")


def test_train_options_warmup_and_schedulers():
    schedule=TrainingOptions(warmup_ratio=.05,scheduler='linear')
    assert schedule.lr_factor(0,100)==pytest.approx(.2)
    assert schedule.lr_factor(5,100)==1.
    assert schedule.lr_factor(100,100)==.25
    assert TrainingOptions(warmup_ratio=0.,scheduler='constant').lr_factor(20,100)==1.
