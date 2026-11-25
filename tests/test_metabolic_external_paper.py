import json

import numpy as np
import pytest

from data_pipeline.download import file_digest
from metacompass.metabolic_gpr_v2 import logic
from metacompass.metabolic_paper_evaluate import authorize, exact_roles, ridge_rna_inputs, score, verify_bundle
from metacompass.metabolic_paper_gpr import predict_frozen


def test_authorization_matches_scope_role_and_checksum(tmp_path):
    config, receipt, query = [tmp_path / file for file in ("config", "receipt", "query")]
    config.write_text("frozen recipe")
    query.write_text("RNA input")
    with pytest.raises(ValueError, match="locked"):
        authorize(config, None, "lane", "RC18")
    receipt.write_text(json.dumps({"frozen_config_sha256":file_digest(config),
        "authorized_evaluations":[["lane","RC18"]],"project_authorization_ref":"fixture",
        "input_sha256":{"query_rna":file_digest(query)}}))
    with pytest.raises(ValueError, match="named task"):
        authorize(config, receipt, "lane", "RC20")
    approved = authorize(config, receipt, "lane", "RC18")
    verify_bundle(query, approved, "query_rna")
    query.write_text("modified input")
    with pytest.raises(ValueError, match="differs"):
        verify_bundle(query, approved, "query_rna")


def test_grouped_roles_reject_unresolved_and_overlaps():
    exact_roles(["a", "a"], ["b"], ["c"])
    with pytest.raises(ValueError, match="overlap"):
        exact_roles(["a"], ["b"], ["a"])
    with pytest.raises(ValueError, match="unresolved"):
        exact_roles(["a"], ["b"], ["  unknown  "])


def test_ridge_transform_preserves_native_tpm_input():
    extra={"genes":np.array(["g"]),"rna_units":np.array("TPM")}
    a=extra|{"x":np.array([[3.]]),"donor":["a"],"sample":["a1"]}
    b=extra|{"x":np.array([[2.]]),"donor":["b"],"sample":["b1"]}
    ar,br=ridge_rna_inputs(a,b)
    assert ar["x"][0,0] == pytest.approx(np.log(4.))
    assert br["x"][0,0] == pytest.approx(np.log(3.))
    assert a["x"][0,0] == 3.


def test_rule_retains_complex_and_isozyme_structure():
    tree={"or":[{"and":[{"gene":"g1"},{"gene":"g2"}]},{"gene":"g3"}]}
    data={"g1":np.array([1.,4.]),"g2":np.array([3.,2.]),"g3":np.array([2.,1.])}
    np.testing.assert_equal(logic(tree,data),[2.,2.])
    assert logic(tree,{"g1":data["g1"]}) is None


def test_scoring_common_support_and_absolute_unit_gate():
    axis={"sample":np.array([f"s{i}" for i in range(12)]),"donor":np.array([f"d{i}" for i in range(12)]),
          "study":np.repeat("s",12),"targets":np.array(["canonical"])}
    y=np.arange(12.,dtype=float)[:,None]
    z=y.copy()
    z[:2] = np.nan
    pred=axis|{"ridge":y/2.,"candidate":z}
    truth=axis|{"y":y}
    results=score(pred,truth,boot=32,rank_only=False)["s"]["methods"]
    assert results["ridge"]["observations"] == results["candidate"]["observations"] == 10
    assert results["candidate"]["per_target"][0]["r2"] == 1.
    assert score(pred,truth,boot=32)["s"]["methods"]["ridge"]["per_target"][0]["r2"] is None
    with pytest.raises(ValueError,match="coordinates"):
        score(pred,truth|{"donor":truth["donor"][::-1]})


def test_frozen_prediction_refuses_fitting_donors(tmp_path):
    model=tmp_path/"model.npz"
    np.savez(model,fitting_donors=np.array(["train"]))
    with pytest.raises(ValueError,match="fitting donor"):
        predict_frozen(model,{"donor":["train"]})
