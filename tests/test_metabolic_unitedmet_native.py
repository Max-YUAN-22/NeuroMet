import hashlib
import json

import numpy as np
import pytest

from metacompass.metabolic_unitedmet_native import (
    RENAL, SCOPES, fit_unitedmet, get_raw_assay, native_rows,
)


def test_strict_sensitivity_excludes_unknown_and_shared_donors():
    packets={k:{"donor":np.array([k,""]), "sample":np.array([k+"1",k+"2"])} for k in RENAL}
    packets["RC20"]["donor"][1]="RC18"
    assert all(selector.all() for selector in native_rows(packets,"RC18","paper_specimen").values())
    assert all(selector.tolist()==[True,False]
               for selector in native_rows(packets,"RC18","strict_donor").values())


def test_assay_alignment_respects_frozen_target_order(tmp_path):
    p=tmp_path/"ref.csv"
    p.write_text("MetabID,x,y\nm1,1,2\nm2,3,4\n")
    enc=lambda s:hashlib.sha256(s.encode()).hexdigest()
    packet={"sample":np.array([enc("r2"),enc("r1")]),"target_axis":np.array(["y","x","absent"]),
            "assay_header_member":np.array([True,True,False])}
    result=get_raw_assay(p,packet,{"r1":"m1","r2":"m2"})
    np.testing.assert_equal(result,np.array([[4.,3.,np.nan],[2.,1.,np.nan]]))


def test_official_svi_blind_rotation_retains_nonleading_support():
    pytest.importorskip("pyro")
    pytest.importorskip("Performance_Benchmarking.scripts.pyro_model")
    rng=np.random.default_rng(13)
    packets={k:{"x":rng.random((12,7)), "sample":np.arange(12),
                "target_axis":np.array(["other", "shared", "exclusive"]),
                "assay_header_member":np.array([k!="RC18", True, k=="RC18"])} for k in RENAL}
    y={k:np.column_stack((rng.random((12,2)),np.full(12,np.nan))) for k in RENAL if k!="RC18"}
    settings={"latent_dimension":4,"max_steps":4,"learning_rate":.001,"seed":42,"posterior_draws":8}
    pred,receipt=fit_unitedmet(packets,y,"RC18",settings)
    assert receipt["query_observed_feature_terms"]==0
    assert pred.shape==(12,3)
    assert np.isfinite(pred[:,1]).all() and np.isnan(pred[:,[0,2]]).all()
    y["RC18"]=np.ones((12,3))
    with pytest.raises(ValueError,match="exactly the three reference assays"):
        fit_unitedmet(packets,y,"RC18",settings)


def test_sealed_comparison_runs_end_to_end_on_synthetic_only(tmp_path):
    pytest.importorskip("pyro")
    pytest.importorskip("Performance_Benchmarking.scripts.pyro_model")
    from types import SimpleNamespace
    import pandas as pd
    from threadpoolctl import threadpool_limits
    from metacompass.metabolic_unitedmet_native import run_prediction, run_score

    rng=np.random.default_rng(84)
    n=12
    genes=np.array([f"g{i}" for i in range(12)])
    targets=np.array(["x","y","z"])
    packets,aliases={},{}
    for j,(study,suffix) in enumerate(RENAL.items()):
        ids=np.array([f"{study}-{i}" for i in range(n)])
        aliases[study]={s:s+"-M" for s in ids}
        packets[study]={"x":rng.random((n,len(genes))),"genes":genes,"sample":np.array([
            hashlib.sha256(k.encode()).hexdigest() for k in ids]),"donor":ids,
            "target_axis":targets,"assay_header_member":np.ones(len(targets),bool)}
        raw=pd.DataFrame(rng.random((n,len(targets))),index=list(aliases[study].values()),columns=targets)
        path=tmp_path/f"matched_Harmonized_{suffix}.csv"
        raw.to_csv(path)
    prior=tmp_path/"gpr.json"
    prior.write_text(json.dumps({"gene_axis":genes.tolist(),"target_axis":targets.tolist(),
        "targets":[{"target":v,"direct":[0,1],"reaction":[2,3],"pathway":[4,5]} for v in targets],
        "gpr_trees":[[] for _ in targets],"degree":{i:10 for i in range(len(genes))}}))
    plan_path=tmp_path/"plan.json"
    plan={"rotations":{k:[s for s in RENAL if s!=k] for k in RENAL},
        "settings":{k:{"latent_dimension":2,"learning_rate":.001,"max_steps":2,"seed":42,"posterior_draws":5} for k in RENAL},
        "bootstrap_draws":12}
    plan_path.write_text(json.dumps(plan))
    args=SimpleNamespace(assays=tmp_path,prior=prior,outputs=tmp_path/"outputs",
        plan=plan_path,scope="paper_specimen")
    with threadpool_limits(1):
        args.query="CPTAC"
        run_prediction(args,plan,packets,aliases)
        with pytest.raises(FileNotFoundError):
            run_score(args,plan,packets,aliases)
        for args.scope in SCOPES:
            for args.query in RENAL:
                if args.scope=="paper_specimen" and args.query=="CPTAC":
                    continue
                run_prediction(args,plan,packets,aliases)
        run_score(args,plan,packets,aliases)
    result=json.loads((args.outputs/args.scope/"scored-once.json").read_text())
    assert set(result)==set(RENAL)
    assert set(result["RC18"]["common_support"]["methods"])=={
        "ridge","unitedmet","metaridge_rna","v1_pathway","hierarchical"}


def test_gaze_assessment_reads_only_selected_rows(tmp_path):
    from metacompass.metabolic_gaze_final import assessment_rows
    path=tmp_path/"assessment.npz"
    data=np.arange(120,dtype=np.float32).reshape(20,6)
    np.savez_compressed(path,targets=data)
    picked=np.array([1,3,8,15])
    np.testing.assert_equal(assessment_rows(path,picked),data[picked])
    with pytest.raises(ValueError,match="strictly increasing"):
        assessment_rows(path,np.array([3,1]))
