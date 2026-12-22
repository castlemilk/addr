"""Regression cases for roof ends under foliage, including genuine gabled and stepped ends."""

import numpy as np
import pytest
from PIL import Image, ImageDraw
from scripts.ml import canopy_roof_ends as model
from scripts.ml.connected_pitch_geometry import connected_layout, drawing
from scripts.ml.fieldwork_roof_outline import fits_eave
from shapely.affinity import rotate, scale, translate
from shapely.geometry import LineString, Point, Polygon, box


def roof_end(g=0.15, angle=0, mirror=False):
    footprint = Polygon(
        [(0, 0), (3.4, 0), (3.4, -3.5), (5, -3.5), (5, 0), (12, 0), (12, 8), (0, 8)]
    )
    roof = translate(
        scale(
            rotate(footprint, angle, origin=(0, 0)), (-1 if mirror else 1) / g, 1 / g, origin=(0, 0)
        ),
        155,
        155,
    )
    graph = drawing(connected_layout(roof, g, 0.07), g, roof)
    (end,) = model.roof_ends(graph, roof, g)
    rim = LineString(end.corners)
    crown = rim.buffer(0.6 / g)
    tree = dict(kind="tree", source="sam3-text-onnx", ring=list(crown.exterior.coords))
    return roof, graph, end, tree


@pytest.mark.parametrize("g,angle,mirror", [(0.10, 0, False), (0.15, 37, True), (0.24, -65, False)])
def test_hips_run_to_both_eave_corners_without_a_second_crest(g, angle, mirror):
    roof, before, end, tree = roof_end(g, angle, mirror)
    photo = Image.new("RGB", (384, 384), "#96949a")
    after = model.complete(photo, roof, g, before, [tree])
    assert fits_eave(after, roof, g)
    assert set(q["id"] for q in before["lines"]) - {q["id"] for q in after["lines"]} == {end.ridge}
    assert len(before["roofFaces"]) == len(after["roofFaces"])
    hips = [q for q in after["lines"] if q.get("inferredUnderCanopy")]
    assert len(hips) == 2
    for q in hips:
        assert end.junction in map(tuple, q["points"])
        assert any(tuple(p) in end.corners for p in q["points"])
    assert all(end.tip not in map(tuple, f["ring"]) for f in after["roofFaces"])
    assert model.complete(photo, roof, g, after, [tree]) == after


def test_clear_ridge_real_step_and_missing_corroboration():
    g = 0.15
    roof, graph, end, tree = roof_end(g)
    clear = Image.new("RGB", (384, 384), "#96949a")
    assert model.complete(clear, roof, g, graph) is graph
    assert model.complete(clear, roof, g, graph, [{**tree, "geometry_reviewed": True}]) is graph
    observed = clear.copy()
    pen = ImageDraw.Draw(observed)
    pen.line([end.tip, end.junction], fill="white", width=1)
    assert model.visible_crest(observed, g, end)
    assert model.complete(observed, roof, g, graph, [tree]) is graph
    assert (
        model.complete(
            clear,
            roof,
            g,
            graph,
            [tree],
            dict(image=clear, views=[observed], origin=(0, 0), factor=1),
        )
        is graph
    )
    # A wall socket or a step inside the proposed triangle changes its topology.
    conflict = dict(
        id="crossing-step",
        kind="valley",
        points=[(end.tip[0] - 2, end.tip[1] + 4), (end.tip[0] + 2, end.tip[1] + 4)],
    )
    base_line = dict(
        id="main",
        kind="ridge",
        points=[(end.junction[0] - 10, end.junction[1]), (end.junction[0] + 10, end.junction[1])],
    )
    assert model.connect_field(dict(lines=[base_line, conflict]), roof, g, end) is None
    assert model.connect_field(dict(lines=[]), roof, g, end) is None
    hole = Point(end.tip).buffer(1)
    assert model.complete(clear, roof.difference(hole), g, graph, [tree]) is graph
    assert model.complete(Image.new("RGB", clear.size, "forestgreen"), roof, g, graph) is graph


def test_sparse_triangle_attaches_to_a_surviving_crease():
    roof, _, end, _ = roof_end()
    x, y = end.junction
    anchor = dict(id="main", kind="ridge", points=[[x - 10, y + 1], [x + 10, y + 1]])
    spur = dict(id="spur", kind="ridge", points=[end.tip, end.junction])
    lines, record = model.connect_field(dict(lines=[anchor, spur]), roof, 0.15, end)
    assert record["removedRidge"] == "spur" and record["connectedTo"] == "main"
    assert [q for q in lines if q["kind"] == "ridge"] == [anchor]
    assert LineString(anchor["points"]).distance(Point(record["junction"])) < 1e-8
    assert all(q["points"][-1] == record["junction"] for q in lines if q["kind"] == "hip")


def test_wide_hip_end_continues_across_crown_and_honours_an_intersecting_step():
    roof = box(20, 20, 120, 100)
    apex = (70, 70)
    g = 0.10
    corners = [(20, 20), (120, 20)]
    stops = [(34, 34), (106, 34)]
    graph = dict(lines=[dict(id=str(i), kind="hip", points=[apex, p]) for i, p in enumerate(stops)])
    trees = [LineString([a, b]).buffer(3) for a, b in zip(stops, corners, strict=True)]
    assert model.continue_hips(roof, g, graph, []) is graph
    assert model.continue_hips(roof, g, graph, [trees[0]]) is graph
    after = model.continue_hips(roof, g, graph, trees)
    assert len(after["lines"]) == len(graph["lines"])
    assert [q["points"] for q in after["lines"]] == [[apex, list(p)] for p in corners]
    blocked = {
        **graph,
        "lines": [*graph["lines"], dict(id="valley", kind="valley", points=[(22, 28), (35, 28)])],
    }
    assert model.continue_hips(roof, g, blocked, trees) is blocked


def test_textured_leaf_at_eave_and_uniform_green_roof():
    roof, _, end, _ = roof_end()
    rgb = np.full((384, 384, 3), 135, dtype=np.uint8)
    x, y = np.mean(end.corners, axis=0).astype(int)
    foliage = rgb[y - 6 : y + 1, x - 8 : x + 9]
    foliage[:] = [30, 110, 45]
    foliage[::2, ::3] = [45, 160, 62]
    assert (
        model.canopy_evidence(Image.fromarray(rgb), roof, 0.15, end, [])
        == "textured foliage at the eave"
    )
    assert (
        model.canopy_evidence(Image.new("RGB", (384, 384), "#327d40"), roof, 0.15, end, []) is None
    )
