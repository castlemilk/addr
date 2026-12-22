"""Joint valley geometry. All coordinates in synthetic examples are metric."""

import numpy as np
import pytest
from scripts.ml import roof_valley_layouts as model
from shapely.geometry import LineString, Polygon, box
from shapely.ops import unary_union

G = 0.125


def graph():
    return dict(
        source="aerial", roofForm=dict(family="pitched"), lines=[], roofFaces=[], visibleSeams=[]
    )


def bank(offers):
    p = np.array([z[1] for z in offers], dtype=float)
    x = np.zeros((len(p), 83))
    x[:, 0] = np.linalg.norm(p[:, 0] - p[:, 1], axis=1)
    x[:, 4] = 0.95
    scores = np.eye(4)[[model.ROLES.index(z[0]) for z in offers]]
    return p, x, scores


def grid():
    # Three square bays with a shared inside return at (5,5).
    ring = np.array([[10, 10], [5, 10], [5, 5], [0, 5], [0, 0], [10, 0]], dtype=float)
    vv = [[[5, 5], [5, 0]], [[5, 5], [10, 5]]]
    offers = [("valley", v) for v in vv]
    for x, y in [(0, 0), (5, 0), (5, 5)]:
        for dx, dy in [(0, 0), (5, 0), (5, 5), (0, 5)]:
            offers.append(("hip", [[x + 2.5, y + 2.5], [x + dx, y + dy]]))
    return ring, bank(offers)


@pytest.mark.parametrize("flip", [False, True])
def test_fans_cover_original_roof_once(flip):
    ring, (p, x, probs) = grid()
    angle = 0.42
    mat = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    ring = ring @ mat + 25
    p = p @ mat + 25
    if flip:
        ring = np.roll(ring[::-1], 2, axis=0)
        p = p[:, ::-1]
    roof = Polygon(ring / G)
    result = model.apply(graph(), roof, G, p, x, probs)
    assert len(result["lines"]) == 14
    assert len(result["apexes"]) == 3
    assert len(result["roofFaces"]) == 12
    assert all(len(q["faces"]) == 2 for q in result["lines"])
    cells = [Polygon(z["ring"]) for z in result["roofFaces"]]
    assert sum(z.area for z in cells) == pytest.approx(roof.area)
    assert unary_union(cells).symmetric_difference(roof).area < 1e-5
    assert model.apply(result, roof, G, p, x, probs) is result


def test_footprint_alone_cannot_create_hips():
    ring, (p, x, probs) = grid()
    b = graph()
    roof = Polygon(ring / G)
    assert model.apply(b, roof, G, p, x, np.zeros_like(probs)) is b
    x[0, 4] = 0
    assert model.apply(b, roof, G, p, x, probs) is b


def test_cross_requires_all_four_arms_and_single_apex():
    roof = box(0, 0, 12 / G, 12 / G)
    start = [6, 6]
    tips = [[6, 0], [12, 6], [6, 12], [0, 6]]
    valleys = [[3, 3], [9, 3], [9, 9], [3, 9]]
    p, x, probs = bank(
        [("ridge", [start, t]) for t in tips] + [("valley", [start, t]) for t in valleys]
    )
    b = graph()
    assert model.cross_gables(b, roof, G, p[:-1], x[:-1], probs[:-1]) is None
    result = model.apply(b, roof, G, p, x, probs)
    assert len(result["lines"]) == 8
    assert len(result["apexes"]) == 1
    assert all(q["points"][0] == result["apexes"][0]["point"] for q in result["lines"])
    assert result["faceAudit"]["openFolds"] == 4
    assert all(roof.covers(LineString(q["points"])) for q in result["lines"])


def test_protected_sources_and_earlier_corner_are_unchanged():
    ring, offers = grid()
    roof = Polygon(ring / G)
    for tags in [
        dict(canopyEave=dict(cornerFit=dict(depthM=1.33))),
        dict(geometry_reviewed=True),
        dict(roofForm=dict(family="mixed")),
        dict(roofForm=dict(family="low-slope")),
        dict(terraceSteps=[{}]),
        dict(heightSource="survey"),
        dict(lines=[dict(source="human")]),
    ]:
        b = {**graph(), **tags}
        assert model.apply(b, roof, G, *offers) is b


def test_unsupported_roles_stay_reviewable_without_dropping_geometry():
    b = graph()
    b["lines"] = [
        dict(kind=k, id=str(i), points=pts, source="pitched layout for review")
        for i, (k, pts) in enumerate(
            [
                ("valley", [[0, 0], [24, 24]]),
                ("valley", [[80, 0], [56, 24]]),
                ("ridge", [[24, 24], [56, 24]]),
            ]
        )
    ]
    b["roofFaces"] = [dict(ring=[[0, 0], [80, 0], [56, 24], [24, 24]])]
    p, x, probs = bank([("other", [[2, 8], [6, 8]])])
    after = model.apply(b, box(0, 0, 80, 80), G, p, x, probs)
    assert after["roofFaces"] == b["roofFaces"] and len(b["lines"]) == 3
    assert [q["kind"] for q in after["lines"]] == ["ridge"]
    assert [q["points"] for q in after["visibleSeams"]] == [q["points"] for q in b["lines"][:2]]
    assert all(q["reviewOnly"] and q["possibleKind"] == "valley" for q in after["visibleSeams"])


def test_registered_roles_and_symmetry():
    card, weights = model.registered()
    assert tuple(card["roles"]) == model.ROLES
    assert card["train"]["bank"] != card["calibration"]["bank"]
    z = np.zeros((3, card["features"]))
    assert np.allclose(model.predict(z, weights).sum(1), 1)
    p, x, scores = grid()[1]
    assert np.allclose(
        model.segment(p[0], p, x, scores), model.segment(p[0, ::-1], p[:, ::-1], x, scores)
    )
