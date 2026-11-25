import json
from types import SimpleNamespace

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from data_pipeline.download import file_digest
from metacompass import metabolic_formal_baselines, metabolic_frozen_cv, v8_optimization
from metacompass.metabolic_bulkformer_cache import KIND, fitting_inputs
from metacompass.metabolic_kernel_complementarity import (
    centered_kernel, common_predictions, donor_mean_predictions, fitting_oof, matched_mixture,
)
from metacompass.v6_baselines import kernels
from metacompass.v8_upstream import CHECKPOINT, WEIGHTS


def test_trace_matching_removes_global_scale_and_duplicate_view():
    rng = np.random.default_rng(41)
    raw, extra = [kernels(rng.normal(size=(18, 6)), rng.normal(size=(9, 6)), "linear") for _ in range(2)]
    mixed = matched_mixture(raw, extra, .5)
    rescaled = matched_mixture(raw, tuple(7 * block for block in extra), .5)
    duplicate = matched_mixture(raw, raw, .5)
    assert np.trace(centered_kernel(mixed[0])) == pytest.approx(np.trace(centered_kernel(raw[0])))
    for actual, expected in zip(mixed, rescaled, strict=True):
        np.testing.assert_allclose(actual, expected, atol=1e-12)
    for actual, expected in zip(duplicate, raw, strict=True):
        np.testing.assert_allclose(actual, expected, atol=1e-12)


def test_outer_predictions_and_selection_ignore_held_fold_labels():
    rng = np.random.default_rng(19)
    x, frozen, y = [rng.normal(size=(72, width)) for width in (8, 5, 4)]
    donors = np.repeat([f"d{i}" for i in range(36)], 2)
    folds = np.repeat(np.arange(36) % 3, 2)
    changed = y.copy()
    changed[folds == 0] = rng.normal(size=changed[folds == 0].shape) * 20
    with threadpool_limits(1):
        original, selection = fitting_oof(x, frozen, y, donors, folds)
        perturbed, perturbed_selection = fitting_oof(x, frozen, changed, donors, folds)
    assert selection[0] == perturbed_selection[0]
    for method in original:
        np.testing.assert_array_equal(original[method][folds == 0], perturbed[method][folds == 0])

    folds[0] = 1
    with pytest.raises(ValueError, match="Each donor"):
        fitting_oof(x, frozen, y, donors, folds)


def test_donor_mean_uses_only_the_common_observed_rows():
    donors = np.repeat([f"d{i}" for i in range(8)], 2)
    truth = np.arange(16, dtype=float)[:, None]
    truth[1] = np.nan
    raw = np.arange(16, dtype=float)[:, None]
    frozen = raw + 1
    frozen[1] = 100
    result = donor_mean_predictions(common_predictions(truth, donors, {"raw": raw, "raw_frozen": frozen}))
    assert result["raw"].supported.tolist() == [True]
    np.testing.assert_allclose(result["raw"].truth[:, 0], [0, 2.5, 4.5, 6.5, 8.5, 10.5, 12.5, 14.5])
    np.testing.assert_allclose(result["raw_frozen"].predicted, result["raw"].predicted + 1)


def test_replay_binds_fitting_rows_and_checks_the_embedding_receipt(tmp_path, monkeypatch):
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    donors = np.array([f"d{i}" for i in range(12)])
    held = np.arange(len(donors)) % 4 == 0
    np.savez(prepared / "split.npz", donor=donors, held=held)
    # The fixed fitting partition also excludes the original internal monitor.
    monitor = np.arange(len(donors)) % 4 == 1
    monkeypatch.setattr(v8_optimization, "internal_donor_mask", lambda *_: monitor)
    rows = np.flatnonzero(~(held | monitor))
    panel = SimpleNamespace(name="synthetic", fit_rows=rows)
    def fitting_inputs(*_, fitting_only):
        assert fitting_only
        return [(panel, None)]

    monkeypatch.setattr(metabolic_frozen_cv, "load_panels", fitting_inputs)
    (tmp_path / "contract.json").write_text(json.dumps({"evaluation_seed": 1, "evaluation_targets": 1}))
    (tmp_path / "target_strata.json").write_text("{}")
    embedding = np.column_stack((rows, rows + 1))
    np.save(tmp_path / "rows.npy", rows)
    features_path = tmp_path / "pooled.npy"
    np.save(features_path, embedding)
    (tmp_path / "completed.json").write_text(json.dumps({"feature_sha256": file_digest(features_path)}))

    _, _, items = metabolic_frozen_cv.bulkformer_replay_inputs(tmp_path, tmp_path, tmp_path)
    actual, frozen, folds = next(items)
    assert actual is panel
    np.testing.assert_array_equal(frozen, embedding)
    assert set(folds) == {0, 1, 2}

    np.save(features_path, embedding + 1)
    with pytest.raises(ValueError, match="receipt or alignment"):
        metabolic_frozen_cv.bulkformer_replay_inputs(tmp_path, tmp_path, tmp_path)

    (prepared / "manifest.json").write_text("{}")
    receipt = {"kind": KIND, "scope_sha256": file_digest(tmp_path / "contract.json"),
               "prepared_manifest_sha256": file_digest(prepared / "manifest.json"),
               "donor_split_sha256": file_digest(prepared / "split.npz"), "pooling": "mean-observed-v1",
               "weight_sha256": WEIGHTS, "upstream": {"checkpoint": CHECKPOINT, "trainable_parameters": 0}}
    for candidate in (rows, np.r_[0, rows]):
        np.save(tmp_path / "rows.npy", candidate)
        np.save(features_path, np.ones((len(candidate), 2), dtype=np.float32))
        receipt.update(profiles=len(candidate), width=2, rows_sha256=file_digest(tmp_path / "rows.npy"),
                       feature_sha256=file_digest(features_path))
        (tmp_path / "completed.json").write_text(json.dumps(receipt))
        if len(candidate) == len(rows):
            _, _, items = metabolic_frozen_cv.bulkformer_replay_inputs(tmp_path, tmp_path, tmp_path)
            assert next(items)[1].shape == (len(rows), 2)
        else:
            with pytest.raises(ValueError, match="invalid fitting rows"):
                metabolic_frozen_cv.bulkformer_replay_inputs(tmp_path, tmp_path, tmp_path)


def test_rebuild_selects_fitting_rna_without_opening_assay_targets(tmp_path, monkeypatch):
    release, scope = tmp_path / "release", tmp_path / "scope"
    prepared = release / "prepared"
    for directory in (prepared, release / "registry", release / "assays", scope):
        directory.mkdir(parents=True)
    donors = np.array([f"d{i}" for i in range(12)])
    held = np.arange(12) % 4 == 0
    monitor = np.arange(12) % 4 == 1
    monkeypatch.setattr(metabolic_formal_baselines, "internal_donor_mask", lambda *_: monitor)
    x = np.arange(36, dtype=np.float32).reshape(12, 3)
    np.save(prepared / "bulk.npy", x)
    np.savez(prepared / "split.npz", donor=donors, held=held)
    # Object targets cannot be opened with allow_pickle=False. Reading row metadata is sufficient.
    np.savez(prepared / "old.npz", rows=[7, 0, 1, 2, 6], targets=np.array([object()], dtype=object))
    np.savez(release / "assays/new.npz", rows=[3, 9, 11], targets=np.array([object()], dtype=object))
    manifest = {"bulk_axis": ["a", "b", "c"], "sources": {"old": {}},
                "sha256": {name: file_digest(prepared / name) for name in ("bulk.npy", "split.npz", "old.npz")}}
    (prepared / "manifest.json").write_text(json.dumps(manifest))
    manifest_hash = file_digest(prepared / "manifest.json")
    (release / "assays/coverage.json").write_text(json.dumps({"prepared_rna_sha256": manifest_hash}))
    protected = release / "registry/protected_donors.csv"
    protected.write_text("donor_sha256,reason\nd0,held\n")
    (scope / "contract.json").write_text(json.dumps({"prepared_manifest_sha256": manifest_hash,
        "donor_split_sha256": manifest["sha256"]["split.npz"], "metabolism_development_panels": ["old", "new"]}))
    archive = {"scope_sha256": file_digest(scope / "contract.json")}
    rows, raw, genes, _ = fitting_inputs(release, scope, archive)
    np.testing.assert_array_equal(rows, [2, 3, 6, 7, 11])
    np.testing.assert_array_equal(raw[rows], x[rows])
    assert genes == ("a", "b", "c")

    protected.write_text("donor_sha256,reason\nd2,protected\n")
    with pytest.raises(ValueError, match="protected donor"):
        fitting_inputs(release, scope, archive)
