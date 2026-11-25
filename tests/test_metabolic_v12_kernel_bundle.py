import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from data_pipeline.download import file_digest
from metacompass import metabolic_v12_kernel_bundle as bundle
from metacompass.metabolic_kernel_complementarity import common_predictions, fitting_oof, replay_scores


@pytest.fixture
def fitting_only_source(monkeypatch):
    rng = np.random.default_rng(42)
    base_donors = np.array([f"donor-{code:02}" for code in rng.permutation(48)])
    donors = np.repeat(base_donors, 2)
    folds = np.repeat(np.arange(48) % 3, 2)
    x = rng.normal(size=(len(donors), 12)).astype(np.float32)
    frozen = np.column_stack((x[:, 0] * x[:, 1], x[:, 2] * x[:, 3], x[:, 4], x[:, 5]))
    y = np.column_stack((frozen[:, 0] + x[:, 6] * .15, frozen[:, 1] + x[:, 7] * .15))
    y[::11, 0] = np.nan
    coordinates = np.array([6, 2], dtype=np.int64)

    names = ("PDC000739_RP_Positive", "PDC000741_Positive")
    scopes = {"scope_contract": "scope_sha256", "target_strata": "strata_sha256", "prepared_manifest": "manifest_sha256",
              "donor_split": "split_sha256", "prepared_rna": "bulk_sha256", "protected_registry": "protected"}
    hashes = {field: f"{i + 1:064x}" for i, field in enumerate(scopes.values())}

    def checked(digest):
        return {"status": "verified", "expected_sha256": digest, "observed_sha256": digest}

    tasks = dict(zip(names, ("abundance", "lipid"), strict=True))
    files = {key: checked(hashes[value]) for key, value in scopes.items()}
    assert files["protected_registry"]["observed_sha256"] == hashes["protected"]
    files["added_assay_ledger"] = {"status": "verified"}
    formal, panel_checks, inputs = {}, {}, []
    for offset, (name, task) in enumerate(tasks.items()):
        order = rng.permutation(len(donors))
        digest = f"{100 + offset:064x}"
        formal[name] = {"task": task, "assay_sha256": digest, "fit_profiles": len(donors), "fit_donors": len(base_donors),
                        "probe_count": len(coordinates), "probe_sha256": hashlib.sha256(coordinates.astype("<i8").tobytes()).hexdigest()}
        panel_checks[name] = checked(digest)
        inputs.append((SimpleNamespace(name=name, x_fit=x[order], y_fit=y[order], targets=coordinates,
                                       task=task, assay_sha256=digest, fit_donors=donors[order], dev_donors=(),
                                       inherited_transform=bool(offset)), frozen[order], folds[order]))
    receipt = {"ready": True, "assay_arrays_decoded": False, "scope_sha256": hashes["scope_sha256"],
               "files": files, "panel_files": panel_checks,
               "frozen_cache": {"source": "regenerated", "features": checked("a" * 64), "rows": checked("b" * 64),
                                "status": "verified"}}
    contract = {"task_by_panel": tasks, "selection_weights": bundle.WEIGHTS}
    reference = ({}, {**hashes, "panels": formal}, hashes["protected"])
    monkeypatch.setattr(bundle, "verified_fitting_inputs", lambda *_: (receipt, contract, {}, iter(inputs)))
    return reference, contract, inputs


def test_kernel_bundle_preserves_inner_folds_and_paired_bootstrap(tmp_path, fitting_only_source):
    reference, contract, inputs = fitting_only_source
    path = tmp_path / "kernel-bundle"
    pin = bundle.export(tmp_path, tmp_path, tmp_path, path, reference=reference)
    result = bundle.replay(path, pin, nboot=40, reference=reference)
    expected, folds = {}, {}
    for panel, frozen, outer in inputs:
        forecasts, folds[panel.name] = fitting_oof(panel.x_fit, frozen, panel.y_fit, panel.fit_donors, outer,
                                                   panel.inherited_transform)
        expected[panel.name] = common_predictions(panel.y_fit, panel.fit_donors, forecasts)
        with np.load(path / f"{panel.name}.npz", allow_pickle=False) as packet:
            assert packet["donor"].dtype.kind in "iu"
            assert not {"row", "x", "raw_rna", "frozen_features", "fit_donors"} & set(packet.files)
    assert result["folds"] == folds
    assert result["paired_contrasts"]["frozen_vs_raw"]["delta"]["metabolism"] is not None
    assert all(result[key] == value for key, value in replay_scores(expected, contract, 40).items())


def test_bundle_validates_every_hash_before_opening_numeric_payloads(tmp_path, monkeypatch, fitting_only_source):
    reference, _, inputs = fitting_only_source
    path = tmp_path / "kernel-bundle"
    pin = bundle.export(tmp_path, tmp_path, tmp_path, path, reference=reference)
    second = path / f"{inputs[-1][0].name}.npz"
    monkeypatch.setattr(bundle.np, "load", lambda *_, **__: pytest.fail("Opened an array before validating the bundle"))
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        bundle.replay(path, "f" * 64, reference=reference)
    with second.open("ab") as handle:
        handle.write(b"altered")
    with pytest.raises(ValueError, match=second.name):
        bundle.replay(path, pin, reference=reference)

    receipt_path = path / "completed.json"
    receipt = json.loads(receipt_path.read_text())
    receipt["packets"][inputs[-1][0].name]["sha256"] = None
    receipt_path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="Unexpected cache receipt"):
        bundle.replay(path, file_digest(receipt_path), reference=reference)
