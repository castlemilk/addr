import numpy as np
import pytest
from scripts.ml import roof_confirmed_wing_channels as confirmed
from scripts.ml import roof_gable_channels as gables
from scripts.ml import roof_wing_channel_geometry as geometry
from scripts.ml import roof_wing_channels as channels
from scripts.ml import roof_wing_layout_model as model
from scripts.ml.roof_segment_model import face_data
from shapely import union_all
from shapely.geometry import LineString, Polygon, box


def test_valley_can_join_middle_of_continuous_ridge_without_a_second_ridge():
    roof = box(0, 0, 10, 10)
    fs = [face_data(p, i, 1.0) for i, p in enumerate((box(0, 0, 10, 5), box(0, 5, 10, 10)))]
    ridge = dict(id="ridge", kind="ridge", points=[[0, 5], [10, 5]], faces=["face-1", "face-2"])
    gr = dict(lines=[ridge], roofFaces=fs, apexes=[])
    q = dict(owner="face-1", points=[[1, 0], [4, 5]], kind="cut")
    new = geometry.split_channel(gr, q, 1, 0.91)
    assert model.valid(new, roof, 1)
    assert len(new["roofFaces"]) == 3
    crests = [r for r in new["lines"] if r["kind"] == "ridge"]
    assert len(crests) == 1 and crests[0]["points"] == ridge["points"]
    spans = crests[0]["faceSpans"]
    assert len(spans) == 2 and spans[0]["points"][1] == spans[1]["points"][0] == [4, 5]
    assert set(spans[0]["faces"]) != set(spans[1]["faces"])
    repeated, changes = channels.apply(new, [q], [("add", 0.99, 0)], {"add": 0.6}, 1)
    assert changes == [] and repeated == new


@pytest.mark.parametrize("reverse", [False, True])
def test_two_valleys_and_gable_ridge_share_one_junction_and_reach_the_eaves(reverse):
    outline = [(0, 0), (16, 0), (16, 10), (11, 10), (11, 14), (5, 14), (5, 10), (0, 10)]
    roof = Polygon(outline[::-1] if reverse else outline)
    gr = dict(roofFaces=[face_data(roof, 0, 1)], lines=[], apexes=[])
    layout = next(iter(gables.layouts(roof, 1)))
    result = gables.drawing(roof, 1, gr, layout)
    assert model.valid(result, roof, 1)
    assert [q["kind"] for q in result["lines"]] == ["valley", "valley", "ridge"]
    assert all(np.allclose(q["points"][0], layout[1]) for q in result["lines"])
    assert all(
        roof.boundary.distance(LineString(q["points"]).boundary.geoms[1]) < 1e-5
        for q in result["lines"]
    )
    pieces = [Polygon(q["ring"], q["holes"]) for q in result["roofFaces"]]
    assert sum(p.area for p in pieces) == pytest.approx(roof.area)
    assert union_all(pieces).equals(roof)


def test_rectangular_roof_has_no_projecting_gable_and_disabled_actions_keep_its_drawing():
    roof = box(0, 0, 10, 6)
    assert list(gables.layouts(roof, 1.0)) == []
    data = dict(lines=[], apexes=[], roofFaces=[face_data(roof, 0, 1)])
    out, changes = channels.apply(
        data,
        [dict(kind="cut", owner="face-1", points=[[2, 0], [5, 6]])],
        [("add", 0.99, 0)],
        {"add": None},
        1.0,
    )
    assert out is data and not changes


def test_an_aerial_objection_keeps_the_original_valley_and_its_review_location():
    path = [[8, 1], [5, 5]]
    line = dict(id="original", points=path, kind="valley")
    graph = dict(lines=[line], roofFaces=[], apexes=[])
    rows = [dict(kind="existing", uid="original", points=path)]
    result, applied, reviews = confirmed.choose(
        graph, rows, [("withhold", 0.98, 0, 0.99)], {"withhold": None}, 1
    )
    assert result is graph and not applied
    assert reviews == [dict(action="withhold", lineId="original", points=path, confidence=0.99)]


def test_only_corroborated_valley_reaches_the_middle_of_an_unbroken_ridge():
    roof = box(0, 0, 10, 10)
    faces = [face_data(p, i, 1) for i, p in enumerate((box(0, 0, 10, 5), box(0, 5, 10, 10)))]
    ridge = dict(id="main", kind="ridge", points=[[0, 5], [10, 5]], faces=["face-1", "face-2"])
    graph = dict(lines=[ridge], roofFaces=faces, apexes=[])
    paths = [[[1, 0], [4, 5]], [[7, 0], [6, 5]]]
    rows = [dict(kind="cut", owner="face-1", points=path) for path in paths]
    result, applied, reviews = confirmed.choose(
        graph, rows, [("add", 0.95, 0, 0.70), ("add", 0.97, 1, 0.10)], {"add": 0.12}, 1
    )
    assert model.valid(result, roof, 1) and applied == ["add"]
    assert reviews == [dict(action="add", points=paths[1], lineId=None, confidence=0.10)]
    lines = {q["kind"]: q for q in result["lines"]}
    assert len(result["lines"]) == 2 and np.allclose(lines["valley"]["points"], paths[0])
    assert lines["ridge"]["points"] == ridge["points"]
    assert lines["ridge"]["faceSpans"][0]["points"][-1] == paths[0][1]
