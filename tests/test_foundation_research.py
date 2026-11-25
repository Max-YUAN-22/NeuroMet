"""Synthetic fixtures for metabolic architecture and patient grouping."""

import gzip

import numpy as np
import pytest
import torch

from data_pipeline.research import patient_id, read_tcga
from metacompass.foundation import inputs, partitions
from models.research import HierarchicalMetabolicTower


REGISTRY = {"genes": ["A", "B", "C"], "ensembl": {"A": "ENSG1", "B": "ENSG2", "C": "ENSG3"},
            "pathways": [{"genes": ["A", "B"]}, {"genes": ["B", "C"]}],
            "enzymes": {"1.1.1.1": ["A", "C"]}}


def test_masked_gene_never_enters_pathway():
    torch.manual_seed(42)
    model = HierarchicalMetabolicTower(REGISTRY, width=8, gene_width=4, layers=1, heads=2).eval()
    measured = torch.tensor([[True, True, False]])
    hidden = torch.tensor([[True, False, False]])
    a = model(torch.tensor([[1., 3., 0.]]), measured, hidden)
    b = model(torch.tensor([[222., 3., 999.]]), measured, hidden)
    assert a[0].shape == (1, 3) and a[1].shape == (1, 2, 8)
    torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_tcga_reduces_aliquots_and_excludes_held_out_cases(tmp_path):
    source = tmp_path / "rna.gz"
    with gzip.open(source, "wt") as handle:
        handle.write("gene\tTCGA-AA-AAAA-01B\tTCGA-AA-AAAA-01A\tTCGA-AA-BBBB-01A\tTCGA-AA-CCCC-11A\n")
        for i in range(1, 4):
            values = np.log2(np.array([22., i, 100., 400.]) + .001)
            handle.write(f"ENSG{i}.1\t" + "\t".join(map(str, values)) + "\n")
    x, cases, audit = read_tcga(source, REGISTRY, {"TCGA-AA-BBBB"})
    assert cases == ["TCGA-AA-AAAA"]
    assert audit["same_case_primary_columns_removed"] == audit["shared_cptac_cases_excluded"] == 1
    np.testing.assert_allclose(x, [[1, 2, 3]], atol=1e-6)
    assert patient_id("tcga-aa-aaaa-01A") == cases[0]


def test_rna_missingness_and_splits_are_explicit():
    x, mask = inputs([[np.nan, 0, 1]], torch.zeros(3), torch.ones(3))
    torch.testing.assert_close(x, torch.tensor([[0., 0., 1.]]))
    assert mask.tolist() == [[False, True, True]]
    a, b = partitions(np.array(["one", "one", "two", "two"]), .25, 13)
    assert not set(a).intersection(b)
    assert len(a) == len(b) == 2
    with pytest.raises(ValueError, match="nonempty"):
        partitions(np.array(["one", "two"]), .25, 13)
