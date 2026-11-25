"""Identity, preprocessing and label isolation tests for v3."""
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import load_npz

from data_pipeline.human_gem import export_matrix, gpr
from data_pipeline.metabolic_v3 import align, case_id, eligible_tumor, harmonize_met, read_matrix
from data_pipeline.metabolic_v3_extensions import declared_orientation
from metacompass.metabolite_benchmark import Data, expression_view, percentiles, rank_skill, scored, verify_split


def test_author_pairing_uses_explicit_ids_instead_of_matrix_order():
    mapping=pd.DataFrame({"RNAID":["x2","x1"],"MetabID":["y1","y2"]})
    rna=pd.DataFrame({"gene":[1,2]},index=["x1","x2"])
    met=pd.DataFrame({"assay":[3,4]},index=["y1","y2"])
    a,b=align(mapping,rna,met)
    assert a.iloc[:,0].tolist()==[2,1]
    assert b.iloc[:,0].tolist()==[3,4]
    with pytest.raises(ValueError,match="reused"):
        align(pd.concat([mapping,mapping.iloc[:1]]),rna,met)


def test_matrix_quarantines_duplicate_gene_labels_and_rejects_bad_tpm(tmp_path):
    matrix=tmp_path/"rna.csv"
    matrix.write_text("sample,ENSG00000000001.2,ENSG00000000001.7,G2\nx,2,3,4\n")
    read,duplicate=read_matrix(matrix,rna=True)
    assert list(read.columns)==["G2"]
    assert duplicate==["ENSG00000000001"]
    matrix.write_text("sample,G2\nx,-2\n")
    with pytest.raises(ValueError,match="Invalid assay values"):
        read_matrix(matrix,rna=True)


def test_tumor_eligibility_and_donor_namespaces():
    units=pd.DataFrame({"TN":["Normal","Tumor","Tumor","Tumor"],
                        "Histology":["Clear Cell","Chromophobe","Clear Cell",None],
                        "sub_dir":["RC18","RC18","RC20","CPTAC"]})
    assert eligible_tumor(units).tolist()==[False,False,True,True]
    assert case_id("C3L-00001-T")==case_id("C3L-00001-A")
    assert case_id("MSKC-00001")=="MSKC-00001"


def test_split_requires_disjoint_specimen_donor_and_expression_profiles():
    units=pd.DataFrame({"sample_id":["a","b"],"case":["same","same"],
                        "profile":["xa","xb"],"study":["RC18","RC20"]})
    with pytest.raises(ValueError,match="overlapping on case"):
        verify_split(SimpleNamespace(samples=units),np.array([0]),np.array([1]))
    units["case"]=["1","2"]
    units["profile"]=["exact","exact"]
    with pytest.raises(ValueError,match="overlapping on profile"):
        verify_split(SimpleNamespace(samples=units),np.array([0]),np.array([1]))


def test_label_preprocessing_never_visits_held_study_and_preserves_missing():
    a=np.array([[1.],[5.],[np.nan],[8.],[5.],[4.],[2.],[9.]])
    b=np.arange(8, dtype=float)[:,None]
    def only_reference(study):
        return {"CPTAC":a,"RC20":b}[study]
    targets,allowed,_=Data.training(SimpleNamespace(measured=only_reference),["CPTAC","RC20"])
    assert allowed.tolist()==[True]
    assert np.isnan(targets[2,0])
    assert targets[1,0]==targets[4,0]
    np.testing.assert_allclose(targets[:8],percentiles(a),equal_nan=True)


def test_query_rna_cannot_change_train_gene_selection_normalization_or_pca():
    x=np.arange(40,dtype=np.float32).reshape(8,5)
    reg={"pathways":[{"genes":["A","B"]}]}
    fit=np.arange(6)
    query=np.r_[6,7]
    def view(values):
        d=SimpleNamespace(x=values,genes=list("ABCDE"))
        return expression_view(d,fit,query,reg,None)
    before, genes=view(x)
    altered=x.copy()
    altered[query]=1e7
    after, genes2=view(altered)
    assert genes==genes2
    for key in before:
        np.testing.assert_allclose(before[key][0],after[key][0])


def test_assay_unit_guard_and_rank_only_evaluation(tmp_path):
    y=np.arange(10,dtype=float)[:,None]
    data=SimpleNamespace(path=tmp_path,samples=pd.DataFrame({"study":["CPTAC"]*len(y),
                           "metabolite_unit":["mixed_concentration_scales"]*len(y)}),selected=np.ones(len(y),bool),
                         names=["met"],met_ids=["id"])
    np.savez(tmp_path/"met_CPTAC.npz",y=y,observed=np.isfinite(y))
    with pytest.raises(ValueError,match="Unsupported metabolite units"):
        Data.measured(data,"CPTAC")
    pred=percentiles(y)
    score=scored(y,pred,np.array([True]),data,"CPTAC","method","inductive")
    assert score.loc[0,"spearman"]==pytest.approx(1.)
    assert score.loc[0,"percentile_rmse"]==0.
    assert np.isnan(score.loc[0,"native_rmse"])
    assert rank_skill(y,np.zeros_like(y)).item()==0.


def test_fbc_keeps_and_or_and_signed_stoichiometry(tmp_path):
    node=ET.fromstring('''<fbc:and xmlns:fbc="http://www.sbml.org/sbml/level3/version1/fbc/version2">
      <fbc:geneProductRef fbc:geneProduct="a"/><fbc:or><fbc:geneProductRef fbc:geneProduct="b"/>
      <fbc:geneProductRef fbc:geneProduct="c"/></fbc:or></fbc:and>''')
    expected={"and":[{"gene":"A"},{"or":[{"gene":"B"},{"gene":"C"}]}]}
    assert gpr(node,dict(a="A",b="B",c="C"))==expected
    graph={"metabolites":{"s_c":{},"s_e":{}},"reactions":{"r":{"substrates":[["s_c",2]],
        "products":[["s_e",1]],"reversible":True,"gpr":expected}}}
    axes=export_matrix(graph,tmp_path)
    assert axes["species"]==["s_c","s_e"]
    np.testing.assert_array_equal(load_npz(tmp_path/"stoichiometry.npz").toarray(),[[-2],[1]])


def test_compartment_aliases_are_allowed_but_conflicting_chemical_ids_are_not():
    graph={"one":[("one_c",{"metKEGGID":"C00001"}),("one_e",{"metKEGGID":"C00001"})]}
    by_name={"water":{"one"}}
    assert harmonize_met("Water",graph,by_name)["gem_species"]==["one_c","one_e"]
    refs={"metKEGGID":{"C00001"},"metHMDBID":{"HMDB0000001"}}
    xref={("metKEGGID","C00001"):{"one"},("metHMDBID","HMDB0000001"):{"other"}}
    assert harmonize_met("Water",graph,by_name,refs,xref)["status"]=="ambiguous"


def test_camp_uses_documented_sample_axis():
    d=pd.DataFrame({"s1":[1],"s2":[5]},index=["met"])
    assert list(declared_orientation(d,{"s1","s2"}).index)==["s1","s2"]
    with pytest.raises(ValueError,match="distinguish"):
        declared_orientation(d,{"unknown"})
