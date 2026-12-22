"""Geometric and photographic regressions for finite ridges on adjoining roofs."""

import json

import numpy as np
from PIL import Image
from scripts.ml import ridge_selection as model
from shapely.geometry import Polygon


def test_both_views_sample_the_same_original_pixels():
    y, x = np.indices((120, 180))
    aerial = Image.fromarray(np.stack([x, y, (x + y) % 256], axis=-1).astype("uint8"))
    p = np.array([[[[3.0, 6.0], [8.0, 6.0]], [[8.0, 6.0], [14.0, 6.0]]]])
    first = model.strips.strips(aerial, p, 0.1)
    other = model.strips.strips(aerial, p[:, ::-1, ::-1], 0.1)
    assert np.array_equal(first[:, ::-1, ::-1], other)


def test_shoulder_width_ends_at_a_courtyard():
    polygon = Polygon(
        [(0, 0), (160, 0), (160, 140), (0, 140)], holes=[[(20, 68), (140, 68), (140, 82), (20, 82)]]
    )
    # The far side of the courtyard is part of the same polygon.
    candidate = np.array([[[3.0, 4.0], [13.0, 4.0]]])
    result = model.strips.shoulder_widths(polygon, candidate, 0.1)
    assert 6.4 < result[0, 0] < 7.4


def test_cluster_endpoint_choices_without_merging_different_parallel_crests():
    def crossing(wall, far):
        return [[0, wall], [5, wall], [5, wall], [far, wall]]

    paths = np.array([crossing(0, 8), crossing(0.1, 16), crossing(2.4, 16)], dtype=float)
    a, b, c = model.families(paths, np.array([0.36, 0.63, 0.72]))
    assert a == b and b != c


def test_supported_stop_beats_an_overlong_alternative():
    x = np.array(
        [[0.65, 6.0, 7.0, 0.84, 0.90, 0.95, 0.99], [0.71, 6.0, 14.0, 0.80, 0.62, 0.95, 0.61]]
    )
    choices = model.Choices([None, None], x, np.array([0, 0]), np.zeros((1, 1)))
    evidence = np.array([[0.9, 0.8, 0.87, 0.02], [0.9, 0.82, 0.64, 0.45]])
    result, _ = model.select(
        choices, evidence, dict(gate=0.6, minimum=0.35, cost=0.7, retention=0.6)
    )
    assert result == [0]


def test_reject_photographed_flat_step():
    folder = model.base.OUT
    item = json.loads((folder / "height-step-input.json").read_bytes())
    shell = model.base.previous.footprint(item["eave"])
    with Image.open(folder / "height-step-original.png") as aerial:
        base = item["independentSourceRidges"]
        lines, links = model.find(
            aerial, shell, item["metresPerPixel"], base, item["adjoiningRoofs"]
        )
    assert lines == base and links == []


def test_continuation_beyond_photographed_chimney():
    folder = model.base.base.OUT
    item = json.loads((folder / "chimney-blind-input.json").read_bytes())
    truth = np.array(json.loads((folder / "chimney-check.json").read_bytes())["farSide"][0]["mark"])
    roof = model.base.previous.footprint(item["eave"])
    g = item["metresPerPixel"]
    with Image.open(folder / "chimney-native.png") as aerial:
        initial, _, _ = model.base.base.trace(aerial, roof, g, item["lines"])
        actual, joins = model.find(aerial, roof, g, initial, item["adjoiningRoofs"])
    assert len(joins) == 1
    join = joins[0]
    points = np.array(join["points"])
    stop = actual[join["incomingSlot"]]["points"][join["incomingEnd"]]
    assert np.linalg.norm(stop - points[0]) * g < 0.25
    assert np.max(np.linalg.norm(points - truth, axis=1)) * g < 0.5
