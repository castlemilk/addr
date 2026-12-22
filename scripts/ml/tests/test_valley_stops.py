"""Regression checks for the geometry of a visible valley and its physical stop."""

from copy import deepcopy

import numpy as np
import pytest
from PIL import Image
from scripts.ml import roof_valley_stops as m
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

G = 0.125
S = box(0, 0, 80, 80)


def segment(name, kind, a, b, **kwargs):
    return dict(id=name, kind=kind, points=[a, b], **kwargs)


def sample():
    return dict(
        source="aerial", roofForm=dict(family="pitched"), lines=[], roofFaces=[], visibleSeams=[]
    )


@pytest.mark.parametrize(
    "flags",
    [
        dict(roofForm={"family": "low-slope"}),
        dict(canopyEave={"cornerFit": {"depthM": 1}}),
        dict(roof_line_edits=True),
        dict(geometry_reviewed=True),
        dict(terraceSteps=[{}]),
        dict(roofAttachments=[{}]),
        dict(lines=[{"source": "reviewer"}]),
        dict(lines=[{"source": "human"}]),
        dict(visibleSeams=[{"heightSource": "survey"}]),
        dict(valleyStops={"version": "old"}),
        dict(lines=[dict(inferredUnderCanopy=True)]),
    ],
)
def test_preserve_prior_work_and_obscured_eave_fixes(flags):
    b = {**sample(), **flags}
    assert m.revise(b, None, S, G) is b


def test_checkpoint_and_separated_development_tiles():
    card, w = m.weights()
    assert w and card["train"]["precise"] < card["train"]["positive"]
    assert card["train"]["endpointToleranceM"] == 0.75
    assert set(card["train"]["tiles"]).isdisjoint(card["calibration"]["tiles"])
    assert card["calibration"]["options"][card["calibration"]["selected"]] == card["policy"]


def test_hip_fan_survives_an_inset_at_one_lower_corner():
    tip = [40, 40]
    q = segment("first", "hip", [68, 68], tip, faces=["a", "b"])
    crest = segment("crest", "ridge", [40, 12], tip)
    left = segment("other", "hip", tip, [12, 68])
    node = np.array(tip) * G
    assert m.hip_end([q, crest, left], q, node, G)
    assert not m.hip_end([q, crest], q, node, G)
    assert not m.hip_end([q, left, {**crest, "points": [tip, [0, 40]]}], q, node, G)
    c = dict(
        start=np.array([68, 68]) * G,
        axis=m.units(np.array([-1.0, -1.0])),
        tip=node,
        role=0.95,
        stop=0.95,
        value=0.95,
    )
    graph = {**sample(), "lines": [q, crest, left]}
    assert m.anchored(graph, S, G, c) is graph


def test_join_free_fragments_but_stop_at_a_ridge():
    graph = sample()
    graph["lines"] = [
        segment("a", "valley", [0, 0], [18, 18]),
        segment("b", "valley", [18, 18], [41, 41]),
    ]
    c = dict(start=np.array([0, 0]), tip=np.array([41, 41]) * G, value=0.85, second=0.64)
    before = deepcopy(graph)
    result = m.splice(graph, S, G, [c])
    assert len(result["lines"]) == 1 and result["lines"][0]["kind"] == "valley"
    assert graph == before
    graph["lines"].append(segment("c", "ridge", [0, 18], [18, 18]))
    assert m.splice(graph, S, G, [c]) is graph


def cross():
    graph = sample()
    graph["roofFaces"] = [dict(id=k) for k in range(4)]
    centre = [40, 39]
    graph["lines"] = [
        segment(f"r{k}", "ridge", centre, tip)
        for k, tip in enumerate(([40, 0], [80, 40], [40, 80], [0, 40]))
    ]
    graph["lines"] += [
        segment(f"v{k}", "valley", centre, tip, openInFace=k)
        for k, tip in enumerate(([20, 20], [60, 20], [60, 60], [20, 60]))
    ]
    return graph


def test_intersection_uses_supported_step_axis_even_with_one_end_in_shadow():
    graph = cross()
    rgb = np.full((81, 81, 3), 60, dtype="uint8")
    assert m.crossed(graph, Image.fromarray(rgb), S, G) is None
    rgb[:21, 20:60] = 175
    rgb[60:, 20:60] = 175
    rgb[:21, :28] = 30
    trial = m.crossed(graph, Image.fromarray(rgb), S, G)
    assert len(trial["lines"]) == 8 and len(m.base.previous(trial)) == 4
    assert len(trial["pitchReturns"]) == 4
    for r in trial["pitchReturns"]:
        assert r["reviewOnly"]
        line = next(v for v in trial["lines"] if v["id"] == r["fromValley"])
        assert line["points"][0] == [40, 40]
        assert line["points"][-1] == r["points"][0]
        assert Point(r["points"][-1]).distance(S.boundary) < 1e-5
        assert S.covers(LineString(r["points"]))
        assert abs(r["points"][0][0] - r["points"][-1][0]) < 0.01
    assert unary_union([Polygon(v["ring"]) for v in trial["roofFaces"]]).equals(S)
    assert m.revise(trial, None, S, G) is trial


def test_unknown_seam_adopts_the_junction_and_preserves_the_remainder():
    graph = sample()
    graph["visibleSeams"] = [
        segment(
            "v",
            "unclassified",
            [10, 10],
            [58, 58],
            possibleKind="valley",
            faces=["left", "right"],
            reviewOnly=True,
        )
    ]
    graph["lines"] = [
        segment("r", "ridge", [40, 40], [40, 20]),
        segment("h", "hip", [40, 40], [58, 58]),
    ]
    c = dict(
        start=np.array([10, 10]) * G,
        axis=m.units(np.ones(2)),
        tip=np.array([40, 40]) * G,
        value=0.51,
    )
    trial = m.anchored(graph, S, G, c)
    assert m.base.previous(trial)[0]["points"] == [[10, 10], [40, 40]]
    assert trial["visibleSeams"][0]["points"] == [[40, 40], [58, 58]]
    assert graph["visibleSeams"][0]["reviewOnly"]


def test_mixed_roof_does_not_gain_automatic_new_pitches():
    graph = {**sample(), "roofForm": {"family": "mixed"}}
    assert m.revise(graph, None, S, G) is graph
