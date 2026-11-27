import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from data_pipeline.download import file_digest
from metacompass.nextgen_benchmark import V12Inputs, renal_assay, selected_assay
from metacompass.nextgen_data import seal
from metacompass.nextgen_fluxrank import donor_blocks
from metacompass.nextgen_scoring import report, v12_panels


def fixture(tmp):
    prepared, scope = tmp / "release" / "prepared", tmp / "scope"
    prepared.mkdir(parents=True)
    scope.mkdir()
    n = 54
    values = np.arange(n, dtype=float)
    donors = np.array([f"d{i}" for i in range(n)])
    held = values >= n - 8
    np.savez(prepared / "split.npz", donor=donors, held=held)
    np.save(prepared / "bulk.npy", np.column_stack((values, values ** 2)))
    np.savez_compressed(prepared / "assay.npz", rows=np.arange(n), targets=values[:, None])
    split_sha = file_digest(prepared / "split.npz")
    manifest = {"bulk_axis": ["a", "b"], "sources": {"assay": {}}, "sha256": {"split.npz": split_sha}}
    (prepared / "manifest.json").write_text(json.dumps(manifest))
    contract = {"prepared_manifest_sha256": file_digest(prepared / "manifest.json"), "donor_split_sha256": split_sha,
                "metabolism_development_panels": ["assay"], "task_by_panel": {"assay": "abundance"}}
    (scope / "contract.json").write_text(json.dumps(contract))
    mapping = {"scope_sha256": file_digest(scope / "contract.json"),
               "panels": {"assay": [{"target": 0, "parent": None, "strict_endpoint": True}]}}
    target_map = tmp / "map.json"
    target_map.write_text(json.dumps(mapping))
    return SimpleNamespace(release=prepared.parent, scope=scope, target_map=target_map), values


def test_v12_reads_only_designated_outcomes_and_scoring_checks_all_locks(tmp_path, monkeypatch):
    args, values = fixture(tmp_path)
    data = V12Inputs.open(args.release, args.scope, args.target_map)
    path, rows, targets = data.panel("assay")
    root = tmp_path / "run"
    args.forecast = [root]
    receipt = dict(git_sha="0" * 40, seed=[3019], inner_cv_scores={}, selected_hyperparams={},
                   trainable_params=2, gpu_model="CPU", wall_seconds=0, query_outcomes_read=0)
    for outer in range(3):
        train, held = data.fit_role(rows, outer)
        assert not (train & held).any() and not ((train | held) & ~data.allowed).any()
        observed = selected_assay(path, train, targets)
        np.testing.assert_array_equal(observed[:, 0], values[train])
        query = data.profile("assay", rows[held], targets)
        if outer < 2:
            seal(root / f"outer-{outer}" / "assay", query, {"fluxrank": values[held, None]}, receipt)
    with monkeypatch.context() as guard:
        def deny(*args):
            pytest.fail("Scoring opened assay values before every forecast was locked")
        guard.setattr("metacompass.nextgen_scoring.selected_assay", deny)
        with pytest.raises(FileNotFoundError):
            v12_panels(args)
    seal(root / "outer-2" / "assay", query, {"fluxrank": values[held, None]}, receipt)
    args.artifacts = tmp_path / "archive"
    for folder, field in (("published-benchmark/gpr-controlled", "ridge"),
                          ("round2-frozen-bulkformer-global", "episodic_mixture")):
        dest = args.artifacts / folder
        dest.mkdir(parents=True)
        y = values[data.allowed, None]
        np.savez(dest / "assay.npz", donor=data.donor[data.allowed], truth=y, rows=rows[data.allowed],
                 targets=targets, **{field: -y})
    def frozen_programhub(root, panel, folds, regime, field, seeds):
        assert panel.name == "assay" and root.name == "target-heads"
        assert (regime, field, seeds) == ("met", "absolute", (3019,))
        np.testing.assert_array_equal(panel.fit_rows, rows[data.allowed])
        np.testing.assert_array_equal(np.stack(folds).sum(0), data.allowed)
        return -panel.y_fit

    monkeypatch.setattr("metacompass.nextgen_scoring.neural_forecasts", frozen_programhub)
    args.programhub_direct = True
    lanes = v12_panels(args)
    assert set(lanes["v12_oof"][0].predictions) == {"FluxRankNet", "Ridge", "MetaRidge-BulkFormer", "ProgramHub Direct"}
    report(lanes, tmp_path / "scoring")
    pair_path = tmp_path / "scoring" / "pairs.tsv"
    old = Path("course_benchmark/results/pairs.tsv")
    header = old.open().readline()
    assert pair_path.open().readline() == header
    assert any("FluxRankNet" in row for row in pair_path.read_text().splitlines()[1:])


def test_renal_filter_parses_no_excluded_values(tmp_path):
    assay = tmp_path / "assay.csv"
    assay.write_text(",target\na,8\nx,VALUE_NOT_AVAILABLE\nb,1\n")
    mapping = {"rna_a": "a", "rna_x": "x", "rna_b": "b"}
    packet = {"sample": np.array([hashlib.sha256(k.encode()).hexdigest() for k in mapping]),
              "target_axis": np.array(["target", "absent"]), "assay_header_member": np.array([True, False])}
    y = renal_assay(assay, packet, mapping, np.array([True, False, True]))
    np.testing.assert_array_equal(y, [[8, np.nan], [1, np.nan]])


def test_donor_mean_uses_the_same_observation_mask_for_truth_and_predictions():
    pred = torch.tensor([[20., 100.], [40., 2.], [1., 5.]], requires_grad=True)
    labels = torch.tensor([[10., torch.nan], [30., 9.], [3., 4.]])
    study = torch.tensor([0, 0, 1])
    a, b, z, s = donor_blocks(pred, labels, pred, study, torch.tensor([0, 0, 0]))
    torch.testing.assert_close(a, torch.tensor([[30., 2.], [1., 5.]]))
    torch.testing.assert_close(b, torch.tensor([[20., 9.], [3., 4.]]))
    torch.testing.assert_close(z, torch.tensor([[30., 51.], [1., 5.]]))
    torch.testing.assert_close(s, torch.tensor([0, 1]))
    a.sum().backward()
    assert pred.grad[0, 1] == 0

def test_gaze_reader_decodes_only_authorized_outcome_coordinates(tmp_path, monkeypatch):
    from metacompass import metabolic_gaze_final as gaze

    y = np.arange(40., dtype=float).reshape(5, 8)
    path = tmp_path / "source.npz"
    np.savez(path, targets=y)
    original = np.frombuffer
    parsed = []
    def trace(buffer, **kwargs):
        array = original(buffer, **kwargs)
        parsed.extend(array)
        return array
    with monkeypatch.context() as patch:
        patch.setattr(gaze.np, "frombuffer", trace)
        outcome = gaze.assessment_rows(path, np.array([0, 3]), columns=[1, 4, 5])
    np.testing.assert_array_equal(outcome, y[np.ix_([0, 3], [1, 4, 5])])
    assert parsed == [1, 4, 5, 25, 28, 29]


def test_score_keeps_both_adaptive_alignments_under_common_support(tmp_path):
    from metacompass.nextgen_scoring import forecasts

    args, values = fixture(tmp_path)
    data = V12Inputs.open(args.release, args.scope, args.target_map)
    _, rows, targets = data.panel("assay")
    query = data.profile("assay", rows[data.allowed], targets)
    for mode in ("inductive", "quantile"):
        receipt = dict(git_sha="0" * 40, seed=[3019], inner_cv_scores={},
                       selected_hyperparams={"alignment": mode}, trainable_params=0, gpu_model="CPU",
                       wall_seconds=0, query_outcomes_read=0)
        seal(tmp_path / mode / "pred", query, {"predictions": values[data.allowed, None]}, receipt)
    assert set(forecasts([tmp_path / "inductive", tmp_path / "quantile"], Path("pred"), query)) == {
        "AdaptiveMetaRidge inductive", "AdaptiveMetaRidge quantile"
    }
