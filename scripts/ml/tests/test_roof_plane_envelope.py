import numpy as np
import pytest
from scripts.ml.roof_plane_envelope import drawing
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union


def check(roof, planes, groups):
    graph = drawing(roof, np.asarray(planes, dtype=float), groups, np.zeros(2), 1.0)
    faces = {f["id"]: Polygon(f["ring"], f["holes"]) for f in graph["roofFaces"]}
    assert sum(f.area for f in faces.values()) == pytest.approx(roof.area, abs=0.0001)
    assert unary_union(list(faces.values())).symmetric_difference(roof).area < 0.0001
    joins = graph["lines"] + graph["visibleSeams"]
    for line in joins:
        p = LineString(line["points"])
        a, b = line["faces"]
        assert a != b
        assert all(faces[i].boundary.buffer(0.00001).covers(p) for i in (a, b))
        for end in line["points"]:
            other = [Point(q) for x in joins if x is not line for q in x["points"]]
            assert roof.boundary.distance(Point(end)) < 0.00001 or any(
                Point(end).distance(q) < 0.00001 for q in other
            )
    for i, line in enumerate(joins):
        assert all(
            not LineString(line["points"]).crosses(LineString(other["points"]))
            for other in joins[i + 1 :]
        )
    return graph


def test_simple_roofs_and_courtyard():
    roof = box(-7, -4, 7, 4)
    flat = check(roof, [[0, 0, 0]], [(0,)])
    assert not flat["lines"] and not flat["apexes"]
    simple = check(roof, [[0, 0.5, 2], [0, -0.5, 2]], [(0, 1)])
    assert [x["kind"] for x in simple["lines"]] == ["ridge"]
    assert LineString(simple["lines"][0]["points"]).length == pytest.approx(14)
    assert len(simple["apexes"]) == 2
    courtyard = roof.difference(box(-1, -1, 1, 1))
    cut = check(courtyard, [[0, 0.5, 2], [0, -0.5, 2]], [(0, 1)])
    assert sorted(LineString(x["points"]).length for x in cut["lines"]) == [6, 6]


def test_hipped_ends_and_joined_gables():
    p = [[0, 0.5, 2], [0, -0.5, 2], [0.5, 0, 3.5], [-0.5, 0, 3.5]]
    hips = check(box(-7, -4, 7, 4), p, [(0, 1, 2, 3)])
    assert sorted(x["kind"] for x in hips["lines"]) == ["hip"] * 4 + ["ridge"]
    combined = box(-7, -4, 7, 4).union(box(-3, 1, 3, 9))
    joined = check(combined, p[:2] + [[0.5, 0, 1.5], [-0.5, 0, 1.5]], [(0, 1), (2, 3)])
    assert any(x["kind"] == "valley" for x in joined["lines"])
    assert len(joined["roofFaces"]) >= 4


def test_parallel_valleys_require_separate_faces_and_an_intervening_crest():
    p = []
    for x in (-6, 0, 6):
        p.extend([[0.55, 0, 3 - 0.55 * x], [-0.55, 0, 3 + 0.55 * x]])
    graph = check(box(-9, -4, 9, 4), p, [(0, 1), (2, 3), (4, 5)])
    assert sorted((round(x["points"][0][0]), x["kind"]) for x in graph["lines"]) == [
        (-6, "ridge"),
        (-3, "valley"),
        (0, "ridge"),
        (3, "valley"),
        (6, "ridge"),
    ]
