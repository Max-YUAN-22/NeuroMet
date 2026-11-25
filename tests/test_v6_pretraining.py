import numpy as np
import pytest
import torch

from metacompass.v6_pretrain import MetabolicEncoder, TRANSFORM, load_encoder, transform


def test_transform_is_inductive_and_distinguishes_missing_from_the_median():
    profiles = np.array([[2., 3., 4., np.nan], [8., 7., np.nan, 100.]], dtype=np.float32)
    x, seen = transform(profiles)
    single, single_seen = transform(profiles[:1])
    np.testing.assert_array_equal(single[0], x[0])
    np.testing.assert_array_equal(single_seen[0], seen[0])
    assert x[0, 1] == x[0, 3] == 0
    assert seen[0, 1] and not seen[0, 3]


def test_encoder_refuses_reordered_axis_and_ignores_unobserved_values(tmp_path):
    axis = {"genes": ["A", "B", "C"], "ensembl": {"A": "1", "B": "2", "C": "3"}}
    architecture = dict(genes=3, width=8, hidden=16)
    model = MetabolicEncoder(**architecture).eval()
    path = tmp_path / "encoder.pt"
    torch.save(dict(axis=axis, architecture=architecture, transform=TRANSFORM,
                    encoder=model.state_dict()), path)
    recovered = load_encoder(path, axis)
    with pytest.raises(ValueError, match="registry mismatch"):
        load_encoder(path, {**axis, "genes": ["C", "B", "A"]})
    mask = torch.tensor([[True, False, True]])
    x = torch.tensor([[0.5, 0.0, -0.2]])
    with torch.no_grad():
        before = model.encode(x, mask)
        x[0, 1] = 100
        torch.testing.assert_close(before, recovered.encode(x, mask))
