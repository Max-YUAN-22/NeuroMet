"""Synthetic tests for strict initialization and matching safeguards."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from metacompass.clinical_research import external_scores, validate_cohorts
from models.clinical_research import ClinicalResidual


@pytest.mark.parametrize("use_interaction", [True, False])
def test_residual_is_exactly_zero_before_training(use_interaction):
    torch.manual_seed(701)
    head = ClinicalResidual(8, width=8, heads=2, interaction=use_interaction, prior=torch.zeros(4, 3))
    base = torch.tensor([-.7, .3])
    immune, metabolic = torch.randn(2, 4, 32), torch.randn(2, 3, 8)
    prediction, met, interaction = head(base, immune, metabolic)
    assert torch.equal(prediction, base)
    assert torch.equal(met, torch.zeros_like(base))
    assert torch.equal(interaction, torch.zeros_like(base))
    prediction.sum().backward()
    assert head.alpha_metabolic.grad != 0
    if use_interaction:
        assert head.alpha_interaction.grad != 0


def test_exact_duplicate_expression_detected_across_studies():
    cohorts = {name: SimpleNamespace(patients=[name], metabolic_rna=np.array([[1., np.nan]]))
               for name in ("a", "b")}
    with pytest.raises(ValueError, match="Exact duplicate"):
        validate_cohorts(cohorts)


def test_external_scores_require_both_sample_alignment_and_held_out_declaration(tmp_path):
    path = tmp_path / "equiv.tsv"
    matrix = pd.DataFrame({"model":["IRnet","IRnet"], "version":["v1","v1"], "cohort":["x","x"],
                           "sample":["two","one"], "score":[.8,.2], "exposure":["held_out"]*2,
                           "provenance":["run fingerprint"]*2})
    cohorts = {"x": SimpleNamespace(compass_rna=pd.DataFrame(index=["one","two"]))}
    matrix.to_csv(path, sep="\t", index=False)
    np.testing.assert_allclose(external_scores(path, cohorts)["IRnet","x"][0], [.2,.8])
    matrix["exposure"] = "overlap"
    matrix.to_csv(path, sep="\t", index=False)
    with pytest.raises(ValueError, match="provenance"):
        external_scores(path, cohorts)
