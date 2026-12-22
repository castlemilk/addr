from types import SimpleNamespace

import numpy as np
import pytest
from scripts.ml import valley_colour_spans as model
from shapely.geometry import box


@pytest.mark.parametrize("other_start, shared, visible", [(3, [3, 4], True), (5, [5, 5], False)])
def test_two_photos_only_support_the_part_they_share(monkeypatch, other_start, shared, visible):
    seed = np.array([[1.0, 2], [7.0, 2]])
    ctx = SimpleNamespace(
        readers=["early", "late"],
        shape=box(0, 0, 9, 9),
        orient=lambda p: (p, np.zeros((len(p), 2)), None),
    )

    def fit(p, readers, shape):
        line = {"early": [[1, 2], [4, 2]], "late": [[other_start, 2], [7, 2]]}
        return np.asarray([line[readers[0]]]), None

    monkeypatch.setattr(model.optical, "alternatives", fit)
    monkeypatch.setattr(model.agreement, "optical_score", lambda _: np.array([1]))
    monkeypatch.setattr(model, "section_signal", lambda r, paths: np.zeros((len(paths), 17)))
    paths, _, valid = model.photographed_options(SimpleNamespace(ctx=ctx), seed[::-1], [0.8, 0.3])
    np.testing.assert_allclose(paths[8, :, 0], shared)
    assert bool(valid[8]) == visible


def test_a_single_photo_cannot_corroborate_a_deleted_section():
    paths = np.repeat([[[0.0, 0.0], [4.0, 0.0]]], 9, axis=0)
    x = np.ones((9, 80))
    x[:, -9:-7] = 0
    valid = np.ones(9, dtype=bool)
    gate = dict(overlap=0.75, confidence=0.5, visible=0.5)
    assert not model.shared_section(paths, x, valid, gate)
    x[:, -6] = 2
    assert model.shared_section(paths, x, valid, gate)
    paths[8, 1, 0] = 2.5
    assert not model.shared_section(paths, x, valid, gate)
