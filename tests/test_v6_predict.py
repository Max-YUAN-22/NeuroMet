import numpy as np
import pytest
import torch

from metacompass.v6_experiment import apply_scale, view
from metacompass.v6_predict import Predictor, export, predict_archive
from models.metabolic_v6 import MetabolicPredictor


def miniature_fit(tmp_path, seed):
    torch.manual_seed(seed)
    genes = ["A", "B", "C", "D"]
    keys = ["left", "right"]
    scale = (np.zeros(4, dtype="f"), np.ones(4, dtype="f"), np.array([1, 1, 1, 0], dtype=bool))
    ports = (np.array([0, 2]), np.array([1, 2]), np.array([0.7, 0.3], dtype="f"))
    model = MetabolicPredictor(4, 2, ports, width=8, joint=True).eval()
    training_file = tmp_path / f"training-{seed}.pt"
    torch.save({
        "model": model.state_dict(),
        "spec": {"mode": "joint-gem", "width": 8, "view": "rank", "pretrained": None, "seed": seed},
        "scale": scale, "source_scales": [], "availability": np.ones((1, 2), dtype=bool),
        "genes": genes, "target_keys": keys, "forecasts": {"support": np.array([True, False])},
    }, training_file)
    file = tmp_path / f"inference-{seed}.pt"
    export(training_file, file)
    return model, scale, file


def test_portable_inference_reproduces_training_forward(tmp_path):
    model, scale, path = miniature_fit(tmp_path, 51)
    predictor = Predictor(path)
    observed = np.array([[1., 2.], [4., 0.], [0., 0.]], dtype="f")
    raw = np.full((3, 4), np.nan, dtype="f")
    raw[:, [2, 0]] = observed
    with torch.inference_mode():
        expected = model(torch.from_numpy(apply_scale(view(raw, "rank"), scale)), return_state=True)
    actual = predictor.predict(observed, ["C", "A"], batch_size=2)
    for output, truth in zip(actual, expected):
        np.testing.assert_allclose(output, truth.numpy(), atol=1e-6)
    with pytest.raises(ValueError, match="unique"):
        predictor.predict(observed, ["A", "A"])
    with pytest.raises(ValueError, match="no measured model genes"):
        predictor.predict(observed, ["X", "Y"])
    with pytest.raises(ValueError, match="finite"):
        predictor.predict(np.full_like(observed, np.inf), ["C", "A"])


def test_ensemble_archive_preserves_axes_and_seed_specific_embeddings(tmp_path):
    files = [miniature_fit(tmp_path, seed)[2] for seed in [51, 62]]
    genes = np.array(["D", "C", "B", "A"])
    expression = np.array([[2., np.nan, 1., 3.], [1., 0., 5., 3.]], dtype="f")
    sample_ids = np.array(["A-2", "A-1"])
    inputs, outputs = tmp_path / "inputs.npz", tmp_path / "predictions.npz"
    np.savez(inputs, expression=expression, genes=genes, sample_ids=sample_ids)
    predictions = [Predictor(path).predict(expression, genes) for path in files]
    predict_archive(files, inputs, outputs)
    with np.load(outputs) as actual:
        np.testing.assert_array_equal(actual["target_keys"], ["left", "right"])
        np.testing.assert_array_equal(actual["support"], [True, False])
        np.testing.assert_array_equal(actual["sample_ids"], sample_ids)
        np.testing.assert_array_equal(actual["model_seeds"], [51, 62])
        np.testing.assert_array_equal(actual["scores"], np.mean([pair[0] for pair in predictions], axis=0))
        np.testing.assert_array_equal(actual["embeddings_by_model"], np.stack([pair[1] for pair in predictions]))

    bundle = torch.load(files[1], weights_only=True)
    bundle["keys"] = bundle["keys"][::-1]
    torch.save(bundle, files[1])
    with pytest.raises(ValueError, match="identical target axes"):
        predict_archive(files, inputs, outputs)
