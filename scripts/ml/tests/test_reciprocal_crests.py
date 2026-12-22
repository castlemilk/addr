"""Guard ridge endpoints and ownership when the two directions disagree."""

import json

import numpy as np
import pytest
from PIL import Image
from scripts.ml import reciprocal_crest as model


def test_reciprocal_vote_preserves_distinct_crests_and_limits_unsupported_extension():
    def path(y, tip):
        return [[[0, y], [5, y]], [[5, y], [tip, y]]]

    ps = np.array([path(2, 12), path(2, 19), path(2, 11), path(6, 14)], float)
    p = model.Choices(ps, np.zeros((4, 1)), np.array([True, False, False, False]))
    values = np.array(
        [[0.7, 0.5, 0.22], [0.93, 0.95, 0.11], [0.88, 0.78, 0.04], [0.85, 0.66, 0.08]]
    )
    opts = dict(
        gate=0.80,
        minimum=0.2,
        replace=0.35,
        margin=0.04,
        cost=0.52,
        extension=0.35,
        flatPenalty=0.55,
    )
    assert model.select(p, values, opts) == [(2, 0), (3, None)]


@pytest.mark.parametrize("chimney", [True, False])
def test_photographed_chimney_and_raised_terrace(chimney):
    folder = model.geo.base.OUT if chimney else model.geo.OUT
    record = json.loads(
        (
            folder / ("chimney-blind-input.json" if chimney else "height-step-input.json")
        ).read_bytes()
    )
    shell = model.geo.previous.footprint(record["eave"])
    g = record["metresPerPixel"]
    with Image.open(
        folder / ("chimney-native.png" if chimney else "height-step-original.png")
    ) as im:
        initial = (
            model.geo.base.trace(im, shell, g, record["lines"])[0]
            if chimney
            else record["independentSourceRidges"]
        )
        source, links = model.find(im, shell, g, initial, record["adjoiningRoofs"])
    if not chimney:
        assert source == initial and links == []
        return
    assert len(links) == 1
    q = links[0]
    path = np.array(q["points"])
    np.testing.assert_allclose(
        source[q["incomingSlot"]]["points"][q["incomingEnd"]], path[0], atol=0.25 / g
    )
    truth = np.array(json.loads((folder / "chimney-check.json").read_bytes())["farSide"][0]["mark"])
    assert (np.linalg.norm(path - truth, axis=1) * g).max() < 0.5
