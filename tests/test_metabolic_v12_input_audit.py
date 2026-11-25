import hashlib
import json

import numpy as np
import pytest

from data_pipeline.download import file_digest
from metacompass import metabolic_kernel_complementarity as comparison
from metacompass.metabolic_v12_input_audit import EVIDENCE, cache_audit, evidence, read_json
from metacompass.v8_upstream import CHECKPOINT, WEIGHTS


def test_original_reference_probes_are_independently_verified():
    archive, formal, protected = evidence()
    probes = read_json(EVIDENCE.parents[1] / "configs/metabolic-program-probes.json")
    assert archive["scope_sha256"] == formal["scope_sha256"]
    assert set(probes) == set(formal["panels"])
    assert len(protected) == 64
    for panel, coordinates in probes.items():
        axis = np.asarray(coordinates, dtype="<i8")
        assert hashlib.sha256(axis.tobytes()).hexdigest() == formal["panels"][panel]["probe_sha256"]


def test_archived_cache_requires_matching_packet_and_row_order(tmp_path):
    packet = tmp_path / "packet.npz"
    rows, values = tmp_path / "rows.npy", tmp_path / "pooled.npy"
    np.savez(packet, row=[2, 3], x=np.array([object()]))
    np.save(rows, [2, 3])
    np.save(values, np.ones((2, 2), np.float32))
    receipt = {"input_sha256": file_digest(packet), "feature_sha256": file_digest(values), "profiles": 2,
               "width": 2, "weight_sha256": WEIGHTS, "pooling": "mean-observed-v1", "numeric": "float32",
               "upstream": {"checkpoint": CHECKPOINT, "trainable_parameters": 0}}
    (tmp_path / "completed.json").write_text(json.dumps(receipt))
    archive = {"frozen_sources": receipt}
    assert cache_audit(tmp_path, None, archive, {})["status"] == "missing"
    assert cache_audit(tmp_path, packet, archive, {})["status"] == "verified"
    np.save(rows, [3, 2])
    assert cache_audit(tmp_path, packet, archive, {})["status"] == "different"


def test_unverified_original_inputs_fail_before_opening_any_assay(tmp_path, monkeypatch):
    def unexpected(*_, **__):
        pytest.fail("Attempted to decode fitting labels before validating v1.2 inputs")

    monkeypatch.setattr(comparison, "bulkformer_replay_inputs", unexpected)
    with pytest.raises(ValueError, match="Run preflight"):
        comparison.replay(tmp_path, tmp_path, tmp_path, 10)
