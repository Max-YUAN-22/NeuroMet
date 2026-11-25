from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from metacompass.v5_data import Cohort
from metacompass.v6_evaluation import array_digest, query_metadata, record_digest, verify_refit
from metacompass.v6_experiment import digest


def test_query_identity_covers_ordered_native_assay_mapping():
    cohort = Cohort("s", "s", np.array(["d1", "d2"]), np.repeat("s", 2),
                    np.ones((2, 1)), None, ("camp:a", "camp:b"), ("A", "B"), {"rna": "digest"})
    sealed = query_metadata(cohort)
    assert query_metadata(replace(cohort, target_keys=("camp:b", "camp:a"))) != sealed
    assert query_metadata(replace(cohort, target_features=("B", "A"))) != sealed
    with pytest.raises(ValueError, match="Repeated"):
        query_metadata(replace(cohort, sample_ids=np.array(["d1", "d1"])))


def test_previously_sealed_input_is_verified_before_resealing(tmp_path):
    path = tmp_path / "forecasts.npz"
    path.write_bytes(b"unmodified bytes")
    expected = digest(path)
    hashes = {}
    record_digest(hashes, path, expected)
    path.write_bytes(b"modified bytes")
    with pytest.raises(ValueError, match="Previously sealed"):
        record_digest(hashes, path, expected)
    assert hashes == {str(path): expected}


def test_refit_verification_checks_configuration_and_training_history():
    spec = dict(seed=3, mode="joint-gem", balance=True)
    donors = {"cohort": 10}
    audit = dict(configuration=spec, updates=4, unique_per_epoch=donors)
    curve = pd.DataFrame(dict(epoch=[1, 2], updates=[2, 4], mode=["joint-gem"] * 2,
                              fold=["all"] * 2, seed=[3, 3]))
    verify_refit(audit, curve, spec, 2, donors)
    with pytest.raises(ValueError, match="balance"):
        verify_refit(audit, curve, dict(spec, balance=False), 2, donors)
    with pytest.raises(ValueError, match="coverage or epoch"):
        verify_refit(audit, curve, spec, 3, donors)


def test_streamed_per_source_digest_matches_training_byte_order():
    data = np.arange(72, dtype=np.float32).reshape(12, 6)[:, ::2]
    assert array_digest([data[:7], data[7:]]) == array_digest([data])
