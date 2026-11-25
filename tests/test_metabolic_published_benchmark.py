import numpy as np

from metacompass.metabolic_gpr_benchmark import degree_control, select
from metacompass.metabolic_gpr_mapping import KNOWN, index_compounds, resolve
from metacompass.metabolic_published_compare import shared
from metacompass.metabolic_published_gaze import aliases


def test_exact_name_and_formula_keep_stereochemistry_and_fail_conflicting_xref():
    source = {
        "L_c": {"name":"L-lactate", "formula":"C3H5O3", "metsNoComp":"L", "metHMDBID":"HMDB0001"},
        "L_m": {"name":"L-lactate", "formula":"C3H5O3", "metsNoComp":"L", "metHMDBID":"HMDB0001"},
        "D_c": {"name":"D-lactate", "formula":"C3H5O3", "metsNoComp":"D", "metHMDBID":"HMDB0002"},
    }
    _, ids, names = index_compounds(source)
    assert resolve({"Standardized.name":"L-lactate", "Formula":"C3 H5 O3"}, KNOWN, ids, names)[0] == "L"
    assert resolve({"Standardized.name":"lactate", "Formula":"C3H5O3"}, KNOWN, ids, names)[0] is None
    assert resolve({"Standardized.name":"L-lactate", "Formula":"C3H5O3", "HMDB":"HMDB0002"},
                   KNOWN, ids, names)[0] is None


def test_random_control_uses_fold_visible_genes_and_matching_degrees():
    degree = {0:1, 1:2, 2:3, 3:1, 4:2, 5:3}
    control = degree_control([[0,1,2]], degree, 19, candidates=[0,1,3,4,5])[0]
    assert control == [3,4]
    assert sorted(degree[i] for i in control) == [1,2]


def test_selection_ties_choose_zero_and_common_mask_applies_to_ridge():
    scores = [np.zeros((3, 2)) for _ in range(3)]
    np.testing.assert_array_equal(select(scores, True), [0,0])
    v = np.ones((3, 2))
    a = np.array([[1.,np.nan],[2.,np.nan],[3.,np.nan]])
    result = shared({"p":{"a":a,"b":v,"ridge":v}}, ["a","b"])["p"]
    assert np.isnan(result["ridge"][:,1]).all()


def test_tcga_case_alias_extracted_from_aliquot():
    assert "tcga-ab-1234" in aliases("prefix:TCGA-AB-1234-01A")
