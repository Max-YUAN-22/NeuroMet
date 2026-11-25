import gzip

import numpy as np
import pytest

from metacompass.metabolic_heart_kernel import deposited_outcomes, gene_lengths
from scripts.metabolic_heart_fold_audit import diagnostics


def test_gene_length_prefers_exact_versions_and_rejects_ambiguous_fallback(tmp_path):
    def exon(gene, version, start, stop):
        return f'1\tannotation\texon\t{start}\t{stop}\t.\t+\t.\tgene_id "{gene}"; gene_version "{version}";\n'

    path = tmp_path / "annotation.gtf.gz"
    with gzip.open(path, "wt") as handle:
        handle.write(exon("ENSG00001", 1, 1, 7) + exon("ENSG00001", 1, 4, 10)
                     + exon("ENSG00002", 1, 4, 10) + exon("ENSG00002", 2, 4, 14)
                     + exon("ENSG00003_PAR_Y", 1, 1, 2))
    requested = {"ENSG00001.2", "ENSG00002.2", "ENSG00002.3", "ENSG00003.1_PAR_Y"}
    assert gene_lengths(path, requested) == {"ENSG00002.2": 11, "ENSG00003.1_PAR_Y": 2}
    assert gene_lengths(path, requested, True) == {
        "ENSG00001.2": 10, "ENSG00002.2": 11, "ENSG00003.1_PAR_Y": 2,
    }


def test_negative_deposit_uses_documented_normalized_ratio_and_preserves_zero(tmp_path):
    path = tmp_path / "negative.txt"
    registered = "Peak area ratio to class internal standard, scaled to pooled QC mean = 1"
    measured = "Peak area ratio to internal standard, scaled to pooled QC mean = 1"
    comments = (
        "MS:MS_COMMENTS\tpeak areas normalized to the internal standard (4-nitrobenzoic acid)\n"
        "MS:MS_COMMENTS\tand scaled per metabolite so the pooled-QC mean = 1\n"
    )
    text = (
        "#METABOLOMICS WORKBENCH STUDY_ID:ST005210 ANALYSIS_ID:AN008899\n"
        f"{comments}MS_METABOLITE_DATA:UNITS\t{measured}\n"
        "MS_METABOLITE_DATA_START\n"
        "Samples\tD01A\tD02A\nFactors\tTissue:EAT\tTissue:EAT\n"
        "Feature\t0\t\nMS_METABOLITE_DATA_END\n#END\n"
    )
    path.write_text(text)
    args = (path, "ST005210", "AN008899", registered, {"D01A", "D02A"}, {"Feature"})
    table, summary = deposited_outcomes(*args)
    np.testing.assert_array_equal(table["Feature"], [0, np.nan])
    assert summary["registry_and_deposit_differ_in_internal_standard_description"]
    path.write_text(text.replace(comments, ""))
    with pytest.raises(ValueError, match="registered assay"):
        deposited_outcomes(*args)


def test_fold_mean_diagnostic_rejects_an_intercept_driven_pooled_signal():
    truth = np.arange(24, dtype=float)[:, None]
    folds = np.repeat(np.arange(3), 8)
    donors = np.array([f"donor-{i}" for i in range(len(truth))])
    result = diagnostics(truth, donors, folds, {"raw": truth.copy()})
    assert result["pooled_spearman"]["fitting_mean_only"]["rho"] < 0
    assert result["mean_of_fold_scores"]["fitting_mean_only"] == 0
    assert result["mean_of_fold_scores"]["raw"] == 1
