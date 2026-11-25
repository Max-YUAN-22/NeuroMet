import numpy as np

from metacompass import metabolic_camp_kernel_pilot as camp


def test_resplits_keep_historical_development_out_and_share_target_support(monkeypatch):
    rows = np.arange(16, dtype=float)
    x = rows[:, None]
    y = np.column_stack((rows, rows + 1))
    donors = np.array([f"d{i}" for i in range(len(rows))])
    fit = rows < 12
    source = x, y, donors, np.repeat("Tumor", len(rows)), fit, {}
    monkeypatch.setattr(camp, "inputs", lambda *_: source)
    monkeypatch.setattr(camp, "RESPLIT_SEEDS", (3019, 3027))
    calls = []

    def fitting_only(inputs, aux, observed, members, folds):
        np.testing.assert_array_equal(inputs, x[fit])
        np.testing.assert_array_equal(observed, y[fit])
        np.testing.assert_array_equal(members, donors[fit])
        assert aux is None and set(folds) == {0, 1, 2}
        calls.append(folds)
        methods = {method for contrast in camp.RNA_CONTRASTS.values() for method in contrast}
        forecasts = {method: observed.copy() for method in methods}
        if len(calls) == 2:
            forecasts["raw_rbf"][0, 1] = np.nan
        return forecasts, {}

    monkeypatch.setattr(camp, "fitting_oof", fitting_only)
    result = camp.resplit_fit(None, None)
    assert len(calls) == 2 and not np.array_equal(*calls)
    assert result["development_donors_used_for_analysis"] == 0
    assert result["common_targets_across_repeats_and_methods"] == 1
    for repeat in result["scores"].values():
        panel = repeat["all_profiles"]["paired_contrasts"]["best_rna_vs_raw"]["panels"]["BRCA1"]
        assert panel["targets"] == 1 and panel["observations"] == 12
