from copy import deepcopy

import cv2
import numpy as np
import pytest
from scripts.ml import roof_junction_returns as model
from scripts.ml.roof_terrace_evidence import RoofImage
from shapely.geometry import Polygon


def stepped_wing(angle=0, mirror=False):
    """A narrow step between two parallel roof arms, in metres before the source transform."""
    g = 0.10
    theta = np.deg2rad(angle)
    axes = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    if mirror:
        axes[0] *= -1

    def pixels(points):
        return (np.asarray(points) @ axes + [16, 16]) / g

    e, f, far = [3.2, 1.9], [1.2, 1.9], [8.5, 5.85]
    a, c, b = [5, 5], [3, 5], [3, 5.85]
    head, foot = np.array([5, 4.85]), np.array([3, 5.48])
    roof = Polygon(pixels([f, e, [3.2, 0], [8.5, 0], far, [11, 5.85], [11, 11], [1.2, 11]]))
    lines = [
        ("short", "hip", [a, c]),
        ("inlet", "valley", [a, e]),
        ("top", "ridge", [a, [5, 4]]),
        ("outer", "hip", [c, f]),
        ("bottom", "ridge", [c, b]),
        ("outlet", "valley", [b, far]),
    ]
    graph = dict(
        lines=[
            dict(id=key, kind=kind, points=pixels(p[::-1] if mirror else p).tolist())
            for key, kind, p in lines
        ],
        roofFaces=[],
        faceAudit=dict(status="needs review"),
        apexes=[dict(id="junction", point=pixels(a).tolist())],
    )
    view = RoofImage.__new__(RoofImage)
    view.g, view.origin, view.scale = g, np.zeros(2), 1.0
    view.gray = np.full((370, 370), 140, dtype=np.uint8)
    expected = pixels([head, foot])
    cv2.line(view.gray, *np.rint(expected).astype(int), 52, 2, lineType=cv2.LINE_AA)
    view.segments = pixels(
        [
            [[3, 4.85], head],
            [foot, [8.5, 5.48]],
            [head + (e - head) * 0.10, head + (e - head) * 0.9],
            [foot + (f - foot) * 0.10, foot + (f - foot) * 0.9],
        ]
    )
    return graph, roof, g, view, expected


@pytest.mark.parametrize("angle,mirror", [(0, False), (31, True), (-64, False)])
def test_return_is_one_valley_between_shared_nodes(angle, mirror):
    graph, roof, g, photo, expected = stepped_wing(angle, mirror)
    original = deepcopy(graph)
    result = model.revise(graph, roof, g, [photo])
    assert graph == original
    assert len(result["lines"]) == len(graph["lines"])
    line = result["lines"][0]
    assert line["kind"] == "valley" and line["inferredFromJunctions"]
    np.testing.assert_allclose(line["points"], expected[::-1] if mirror else expected, atol=1e-5)
    for row in result["lines"][1:5]:
        assert any(p in line["points"] for p in row["points"])
    assert result["apexes"][0]["point"] in line["points"]
    assert model.revise(result, roof, g, [photo]) is result


@pytest.mark.parametrize(
    "angle,mirror,use_existing",
    [(0, False, False), (31, True, False), (-64, False, False), (19, True, True)],
)
def test_dark_parallel_band_uses_straight_handles(angle, mirror, use_existing):
    graph, roof, g, photo, cross_rim = stepped_wing(angle, mirror)
    upper, lower = photo.segments[:2]
    axis = model.direction(upper)
    normal = np.array([-axis[1], axis[0]])
    offset = (lower[0] - upper[0]) @ normal
    # A band with one constant width on the image. A line from one lip to the
    # opposite lip lies in shadow along its whole length, but has no separate crease.
    yy, xx = np.indices(photo.gray.shape)
    dist = np.abs((xx - upper[0, 0]) * normal[0] + (yy - upper[0, 1]) * normal[1] - offset / 2)
    photo.gray = np.rint(150 - 70 * np.exp(-0.5 * (dist / (abs(offset) / 3)) ** 2)).astype(np.uint8)
    if use_existing:
        before = np.asarray(graph["lines"][0]["points"]) * g
        stops = (
            before
            + (offset * g / 2 - (before - upper[0] * g) @ normal + 0.25 * g)[:, None] * normal
        )
        graph = model.move_graph(graph, roof, g, before, list(zip(before, stops, strict=True)))
    result = model.revise(graph, roof, g, [photo])
    selected = result["lines"][0]
    assert selected["kind"] == "valley"
    line = np.asarray(selected["points"])
    if use_existing:
        assert selected["points"] == graph["lines"][0]["points"]
    else:
        np.testing.assert_allclose((line - upper[0]) @ normal, offset / 2, atol=1e-5)
    assert abs(model.direction(cross_rim) @ axis) < 0.98
    assert all(any(p in selected["points"] for p in arm["points"]) for arm in result["lines"][1:5])


@pytest.mark.parametrize(
    "missing",
    [
        "rim",
        "transverse arm",
        "trough",
        "different outlet",
        "flat",
        "surveyed faces",
        "saved line",
        "previous crest",
    ],
)
def test_ambiguous_geometry_and_confirmed_roofs_are_preserved(missing):
    graph, roof, g, view, _ = stepped_wing()
    if missing == "rim":
        view.segments[0] = view.segments[1]
    elif missing == "transverse arm":
        view.segments[2] = view.segments[3]
    elif missing == "trough":
        view.gray[:] = 140
    elif missing == "different outlet":
        graph["lines"][-1]["points"][1] = graph["lines"][1]["points"][1]
    elif missing == "flat":
        graph["roofForm"] = {"family": "low-slope"}
    elif missing == "surveyed faces":
        graph["faceAudit"]["status"] = "segmented"
    elif missing == "saved line":
        graph["lines"][0]["source"] = "reviewer"
    else:
        graph["crestContacts"] = {"ridges": [{"ridge": "bottom", "attachedValleys": ["outlet"]}]}
    assert model.revise(graph, roof, g, [view]) is graph


@pytest.mark.parametrize("witness_count", [0, 1, 2])
def test_sparse_drawing_requires_one_independent_return_and_a_matching_approach(
    monkeypatch, witness_count
):
    graph, roof, g, view, expected = stepped_wing()
    source = deepcopy(graph)
    a, e = np.array(graph["lines"][1]["points"])
    graph["lines"][1]["points"][0] = (a + 0.15 * (e - a)).tolist()
    graph["lines"][2]["points"][0] = (a + [0, -2]).tolist()
    witness = model.revise(source, roof, g, [view])["junctionReturns"]["lines"][0]
    monkeypatch.setattr(
        model, "independent_returns", lambda *args: [np.array(witness["after"]) * g] * witness_count
    )
    fixed = model.revise(graph, roof, g, [view], image=view.gray)
    if witness_count != 1:
        assert fixed is graph
    else:
        assert len(fixed["lines"]) == len(graph["lines"])
        assert fixed["lines"][0]["kind"] == "valley"
        np.testing.assert_allclose(fixed["lines"][0]["points"], expected, atol=1e-5)
        assert fixed["lines"][1]["points"][0] == fixed["lines"][0]["points"][0]
        assert fixed["lines"][2] == graph["lines"][2]
