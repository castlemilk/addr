"""A true change of bearing must survive the shared boundary and straight-crest checks."""

import numpy as np
import pytest
import shapely
from scripts.ml import roof_ridge_bend as bend
from shapely.geometry import LineString, Polygon, box


def test_bend_keeps_both_faces_closed_and_each_triangle_attached():
    roof = box(0, 0, 20, 12)
    line = dict(
        id="branch", kind="ridge", points=[[0.0, 6.0], [20.0, 6.0]], faces=["upper", "lower"]
    )
    faces = [
        dict(
            id=name,
            ring=list(poly.exterior.coords[:-1]),
            holes=[],
            slopeDeg=20,
            planeGradient=[0, sign * 0.4],
            heightReferencePixel=[0, 6],
            relativeHeightM=2.0,
        )
        for name, poly, sign in (("upper", box(0, 0, 20, 6), 1), ("lower", box(0, 6, 20, 12), -1))
    ]
    original = dict(lines=[line], roofFaces=faces, apexes=[])
    result = bend.apply(original, line, np.array([9.5, 7.0]), 0.25)
    assert len(original["lines"]) == 1 and len(result["lines"]) == 2
    assert result["lines"][0]["points"][1] == result["lines"][1]["points"][0] == [9.5, 7.0]
    shapes = [Polygon(f["ring"], f["holes"]) for f in result["roofFaces"]]
    assert shapely.union_all(shapes).equals(roof)
    assert not shapes[0].intersection(shapes[1]).area
    for q in result["lines"]:
        assert all(f.boundary.covers(LineString(q["points"])) for f in shapes)
    for f, p in zip(result["roofFaces"], shapes, strict=True):
        assert "planeGradient" not in f
        assert sum(
            Polygon(np.array(t)[:, :2]).area for t in f["surfaceTriangles"]
        ) == pytest.approx(p.area)
        shared = [v[2] for t in f["surfaceTriangles"] for v in t if v[:2] == [9.5, 7.0]]
        assert shared and all(z == pytest.approx(2) for z in shared)


def test_ridge_that_continues_straight_through_a_junction_is_not_a_return():
    g = 0.25
    roof = box(0, 0, 40, 40)
    hub = [20, 20]

    def line(id, kind, end):
        return dict(id=id, kind=kind, points=[hub, end], faces=["A", "B"])

    left, right, branch, valley = (
        line("a", "ridge", [0, 20]),
        line("b", "ridge", [40, 20]),
        line("c", "ridge", [20, 40]),
        line("d", "valley", [8, 38]),
    )
    graph = dict(lines=[left, right, branch, valley])
    assert bend.crest_junction(graph, branch, roof, g)
    assert not bend.crest_junction(graph, left, roof, g)
    assert not bend.crest_junction(graph, right, roof, g)


def test_absent_shared_edge_cannot_be_replaced():
    q = dict(id="bad", kind="ridge", points=[[0, 1], [8, 1]], faces=["a", "b"])
    faces = [
        dict(id=k, ring=list(p.exterior.coords[:-1]), holes=[])
        for k, p in [("a", box(0, 0, 8, 4)), ("b", box(0, 4, 8, 8))]
    ]
    assert bend.apply(dict(lines=[q], roofFaces=faces), q, np.array([4, 2]), 1) is None


def test_shared_drain_pair_requires_an_independently_accepted_anchor():
    from scripts.ml.roof_bend_valleys import joined_valleys

    lines = [dict(points=[[0, 0], [5, 0]]), dict(points=[[0.1, 0], [0.1, 5]])]
    rule = dict(maxGapM=0.3, minAngle=50, maxAngle=130, minRatio=0.65, partialSupport=0.6)
    gates = [[0.3, 0.4], [0.3, 0.4]]

    def draw(scores):
        return joined_valleys(
            lines, np.array(scores), np.array([0.0, 0.0]), gates, 1, rule
        ).tolist()

    assert draw([0.22, 0.23]) == [False, False]
    assert draw([0.22, 0.5]) == [True, True]
    assert draw([0.05, 0.5]) == [False, True]
    lines[0]["points"] = [[2, 0], [7, 0]]
    assert draw([0.22, 0.5]) == [False, True]


def test_guard_preserves_an_established_valley_on_an_unseen_image_scale(monkeypatch):
    from scripts.ml import roof_bend_valley_guard as guard

    old = dict(id="old", kind="valley", points=[[0, 0], [5, 0]], faces=["a", "b"])
    new = dict(id="new", kind="valley", points=[[0, 3], [2, 5]], faces=["b", "c"])
    r = dict(lines=[old, new], roofFaces=[], apexes=[])
    baseline = dict(lines=[old])
    deferred = [
        {**line, "kind": "unclassified", "valleyProbability": 0.01, "surfaceSupport": 0.01}
        for line in (old, new)
    ]
    first = {
        **r,
        "lines": [],
        "visibleSeams": deferred,
        "valleysDemoted": ["old", "new"],
        "ridgeBends": [],
        "faceAudit": {"uncertainBoundaries": 2},
    }
    monkeypatch.setattr(
        guard,
        "registered",
        lambda: dict(gsdRange=[0.22, 0.25], nativeFloor=0.10, surfaceFloor=0.15),
    )
    monkeypatch.setattr(guard.trial, "complete", lambda *args: first)
    monkeypatch.setattr(guard, "DIGEST", lambda path: "checkpoint")
    protected = guard.complete(None, None, 0.13, None, r, baseline)
    assert protected["lines"] == [old]
    assert protected["valleysDemoted"] == ["new"]
    assert protected["visibleSeams"] == [deferred[1]]
    assert protected["faceAudit"]["uncertainBoundaries"] == 1
    assert first["lines"] == []
    assert guard.complete(None, None, 0.235, None, r, baseline)["lines"] == []
