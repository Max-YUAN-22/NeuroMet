import json

import numpy as np
import pytest

from data_pipeline.download import file_digest
from metacompass import nextgen_cardiac_transfer as transfer


def synthetic_lock(tmp_path):
    rng = np.random.default_rng(419)
    spec_path = tmp_path / "spec.json"
    spec = {"fit_replay_sha256": "archive", "primary": ["fit-pos", "query-pos"],
            "secondary": ["fit-neg", "query-neg"], "bootstrap_donor_draws": 2000}
    spec_path.write_text(json.dumps(spec))
    lock = tmp_path / "lock"
    lock.mkdir()
    groups = np.repeat(["old_female", "old_male", "young_female", "young_male"], [6, 2, 4, 4])
    samples = [f"donor{i}" for i in range(16)]
    roster = {name: {"age_group": group.split("_")[0]} for name, group in zip(samples, groups, strict=True)}
    factors = {name: {"factors": f"Sex:{group.split('_')[1]}"} for name, group in zip(samples, groups, strict=True)}
    assays = {}
    for fit, query in (spec["primary"], spec["secondary"]):
        path = lock / f"{query}.npz"
        np.savez_compressed(path, sample=samples, target=["RM1", "RM2"],
                            **{key: rng.normal(size=(16, 2)) for key in transfer.METHODS})
        assays[query] = {"fit_analysis": fit, "targets": [{"refmet": "RM1"}, {"refmet": "RM2"}],
                         "predictions_sha256": file_digest(path)}
    receipt = {"query_outcomes_read": 0, "protocol_sha256": file_digest(spec_path),
               "fit_replay_sha256": spec["fit_replay_sha256"], "query_roster": roster, "fit_donors": 28,
               "seeds": list(transfer.SEEDS_V2), "assays": assays}
    (lock / "completed.json").write_text(json.dumps(receipt))
    audit = tmp_path / "audit.json"
    audit.write_text(json.dumps({"baseline_protocols_sha256": {"latest": file_digest(spec_path)},
                                 "primary_panel": spec["primary"][1], "assay_source_sha256": {},
                                 "maximum_exact_permutations": 1_000_000}))
    (tmp_path / "ST003104-metabolites.json").write_text("{}")
    return spec_path, spec, lock, roster, factors, audit


def test_cardiac_requires_both_forecast_hashes_before_reading_any_assay(tmp_path, monkeypatch):
    protocol, spec, lock, roster, factors, audit = synthetic_lock(tmp_path)
    monkeypatch.setattr(transfer.cardiac, "registered", lambda *args: spec)
    monkeypatch.setattr(transfer.cardiac, "query_roster", lambda *args: (roster, factors))
    monkeypatch.setattr(transfer.cardiac, "measured_assay", lambda *args: pytest.fail("Assay open before lock check"))
    with (lock / "query-neg.npz").open("ab") as f:
        f.write(b"modified")
    with pytest.raises(ValueError, match="fingerprint"):
        transfer.score(tmp_path, lock, protocol, audit, tmp_path / "scores.json")
    assert not (tmp_path / "scores.json").exists()


def test_cardiac_grade_reuses_exact_age_sex_decomposition_and_paired_draws(tmp_path, monkeypatch):
    protocol, spec, lock, roster, factors, audit = synthetic_lock(tmp_path)
    monkeypatch.setattr(transfer.cardiac, "registered", lambda *args: spec)
    monkeypatch.setattr(transfer.cardiac, "query_roster", lambda *args: (roster, factors))
    truth = np.random.default_rng(17).normal(size=(16, 2))
    monkeypatch.setattr(transfer.cardiac, "measured_assay", lambda *args: (truth, {}))
    out = tmp_path / "scores.json"
    transfer.score(tmp_path, lock, protocol, audit, out)
    report = json.loads(out.read_text())
    primary = report["panels"]["query-pos"]
    assert report["bootstrap_donor_draws"] == 2000
    assert len(primary["paired"]["macro"]) == 6
    for method in primary["phenotype"]["age_sex"]["methods"].values():
        permutation = method["conditional_permutation"]
        assert permutation["permutations"] == 829_440
        assert permutation["exchangeability_block_sizes"] == [6, 4, 4, 2]
        assert permutation["two_sided_p"] == permutation["extreme_permutations"] / 829_440
        assert method["pooled_rho"] == pytest.approx(method["within_rho_contribution"] + method["between_rho_contribution"])
    assert "conditional_permutation" not in report["panels"]["query-neg"]["phenotype"]["age_sex"]["methods"]["raw"]
