"""Regression checks for the native chimney, finite far-side segments and physical crest ownership."""

import json

import numpy as np
from PIL import Image
from scripts.ml import ridge_adjoining_roof as adjoining
from scripts.ml import ridge_continuation as model
from shapely.geometry import Polygon


def test_chimney_resumes_on_independently_drawn_peer_with_no_marker():
    def read(filename):
        return json.loads((model.OUT / filename).read_bytes())

    record = read("chimney-blind-input.json")
    assert "confirmedObstructions" not in record
    frozen = read("chimney-drawing.json")
    with Image.open(model.OUT / "chimney-native.png") as im:
        shell = adjoining.footprint(record["eave"])
        g = record["metresPerPixel"]
        lines, _, locations = model.trace(im, shell, g, record["lines"])
        result = adjoining.find(im, shell, g, lines, record["adjoiningRoofs"])
    assert len(result) == 1 and result == frozen["adjoiningRidges"]
    assert result[0]["decision"] == "independent-crests-on-both-sides"
    assert len(locations) == len(record["lines"])
    check = read("chimney-check.json")["farSide"][0]
    assert np.isclose(check["drawnM"], np.linalg.norm(np.diff(result[0]["points"], axis=0)) * g)
    assert check["surveyedRidge"] and max(check["endpointErrorsM"]) < 0.1


def test_connected_run_stops_at_courtyard_and_disjoint_buildings():
    shell = Polygon(
        [(10, 10), (90, 10), (90, 90), (10, 90)], holes=[[(40, 28), (60, 28), (60, 72), (40, 72)]]
    )
    im = Image.new("RGB", (100, 100))
    frame = model.core.parent.Frame(im, shell, 0.1)
    segment = adjoining.outgoing(frame, np.array([1.0, 5.0]), np.array([1.0, 0.0]))
    assert np.allclose(segment, [[1.0, 5.0], [4.0, 5.0]])
    line = {"kind": "ridge", "points": [[15, 20], [90, 20]]}
    detached = {"id": "next", "eave": {"ring": [[98, 10], [150, 10], [150, 50], [98, 50]]}}
    assert (
        adjoining.find(
            im,
            shell,
            0.1,
            [line],
            [detached],
            [dict(kind="chimney", confirmed=True, point=[90, 20])],
        )
        == []
    )


def test_peer_must_be_same_finite_crest_in_either_direction():
    axis = np.array([[1.0, 1.0], [1.0, 12.0]])

    def line(p):
        return dict(kind="ridge", points=p)

    assert adjoining.independent_crest(axis, [line([[10, 120], [10, 10]])], 0.1) == 0
    assert (
        adjoining.independent_crest(
            axis, [line([[17, 10], [17, 120]]), line([[10, 10], [10, 53]])], 0.1
        )
        is None
    )


def test_survey_borders_keep_real_holes_and_ignore_degenerate_rings():
    poly = adjoining.footprint(
        dict(
            ring=[[0, 0], [20, 0], [20, 20], [0, 20]],
            holes=[[[5, 5], [7, 7], [9, 9]], [[13, 13], [14, 13], [14, 14], [13, 14]]],
        )
    )
    assert poly.is_valid and len(poly.interiors) == 1 and poly.area == 399
