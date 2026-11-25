"""Unit checks with synthetic tensors and a deliberately invalid checkpoint."""

import json

import pandas as pd
import pytest

from models.compass_adapter import CompassAdapter


def test_checkpoint_hash_checked_before_loading(tmp_path):
    (tmp_path / "pretrainer.pt").write_bytes(b"synthetic invalid checkpoint")
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"package": "immuno-compass", "version": "2.5.3",
                                 "checkpoints": {"pt": {"filename": "pretrainer.pt", "sha256": "0" * 64}}}))
    with pytest.raises(ValueError, match="Unexpected SHA-256"):
        CompassAdapter(tmp_path, config, "pt", "cpu")


def test_compass_prepare_follows_checkpoint_gene_order():
    adapter = CompassAdapter.__new__(CompassAdapter)
    adapter.genes = ["A1BG", "A1CF"]
    source = pd.DataFrame({"A1CF": [2.0], "cancer_code": [2], "A1BG": [0.0]}, index=["sample"])
    assert list(adapter.prepare_tpm(source)) == ["cancer_code", "A1BG", "A1CF"]
    with pytest.raises(ValueError, match="checkpoint gene panel"):
        adapter.prepare_tpm(source.drop(columns="A1CF"))


def test_project_delimiter_is_reserved():
    adapter = CompassAdapter.__new__(CompassAdapter)
    adapter.genes = ["A1BG"]
    with pytest.raises(ValueError, match="delimiter"):
        adapter.prepare_tpm(pd.DataFrame({"cancer_code": [0], "A1BG": [1.0]}, index=["sample$$1"]))


def test_pinned_official_extract_scales_project_passes_raw(monkeypatch):
    from types import SimpleNamespace

    import numpy as np
    from compass.model import tune
    from compass.model.scaler import Datascaler

    class CapturedInput(Exception):
        pass

    seen = []

    def capture(df):
        seen.append(df.copy(deep=True))
        raise CapturedInput

    monkeypatch.setattr(tune, "GeneData", capture)
    source = pd.DataFrame({"cancer_code": [0, 1], "gene": [3.0, 15.0]}, index=["a", "b"])
    trained = pd.DataFrame({"cancer_code": [2, 3], "gene": [0.0, 63.0]})
    scaler = Datascaler().fit(trained)
    projectors = SimpleNamespace(genesetprojector=None, cellpathwayprojector=None)
    native = SimpleNamespace(eval=lambda: None, latentprojector=projectors)
    with pytest.raises(CapturedInput):
        tune.Extractor(source, native, scaler, num_workers=0)
    with pytest.raises(CapturedInput):
        tune.Projector(source, native, scaler, num_workers=0)
    np.testing.assert_allclose(seen[0]["gene"], [1/3, 2/3])
    pd.testing.assert_series_equal(source["cancer_code"], seen[0]["cancer_code"])
    pd.testing.assert_frame_equal(source, seen[1])
