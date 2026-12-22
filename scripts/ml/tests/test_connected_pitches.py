"""Regression cases for angular eaves, shared drainage outlets and protected real creases."""

import numpy as np
from scripts.ml import connected_pitch_branches as branches
from scripts.ml import connected_pitch_geometry as geometry
from scripts.ml import connected_pitch_model as model
from scripts.ml import connected_pitch_study
from scripts.ml import pitch_outlet_model as outlets
from scripts.ml.roof_segment_model import face_data
from shapely import affinity, union_all
from shapely.geometry import Polygon, box


def test_precision_retry_preserves_courtyard_and_ignores_numeric_slit():
    exterior = box(0, 0, 50, 50).exterior
    courtyard = box(30, 30, 40, 40)
    slit = [(5, 5), (20, 5), (20, 5 + 1e-12)]
    outline = Polygon(exterior, [courtyard.exterior, slit])
    stable = connected_pitch_study._stable_eave(outline, 0.125)
    assert stable is not None
    assert stable.exterior.equals(exterior)
    assert len(stable.interiors) == 1
    assert Polygon(stable.interiors[0]).equals(courtyard)
    # A narrow opening whose area exceeds numerical precision must survive the retry.
    opening = [(5, 5), (20, 5), (20, 5.0002)]
    assert connected_pitch_study._stable_eave(Polygon(exterior, [courtyard.exterior, opening]), 0.125) is None


def test_angular_return_closes_without_squared_eaves():
    outline = Polygon([(0, 0), (10, 1), (9, 6), (15, 7), (13, 12), (-1, 10)])
    for angle, scale in ((0, 1), (37, 4)):
        roof = affinity.scale(affinity.rotate(outline, angle), scale, scale)
        layout = geometry.connected_layout(roof, 1 / scale, 0.07)
        graph = geometry.drawing(layout, 1 / scale, roof)
        assert sum(q["kind"] == "valley" for q in graph["lines"]) == 1
        regions = [Polygon(f["ring"]) for f in graph["roofFaces"]]
        assert union_all(regions).symmetric_difference(roof).area / scale**2 < 0.001
        assert all(len(set(q["faces"])) == 2 for q in graph["lines"])
    assert geometry.connected_layout(box(0, 0, 10, 12), 1, 0.07) is None


def test_only_competing_valleys_draining_at_the_same_eave_are_withheld():
    roof = Polygon([(0, 0), (8, 0), (8, 8), (6, 8), (6, 5), (4, 5), (4, 8), (0, 8)])
    old = dict(id="old", kind="valley", points=[[4, 5], [2, 2]])
    chosen = dict(id="new", kind="valley", source="aerial valley", points=[[4, 5], [2.6, 1.8]])
    parallel = dict(id="different outlet", kind="valley", points=[[6, 5], [4, 2]])
    distinct = dict(id="different direction", kind="valley", points=[[4, 5], [1, 5]])
    assert model.duplicate_eave_lines(roof, 1, {"lines": [old, chosen, parallel, distinct]}) == {
        "old"
    }


def test_removing_one_separator_joins_only_its_two_faces():
    roof = box(0, 0, 6, 6)
    faces = [face_data(box(a, 0, b, 6), i, 1) for i, (a, b) in enumerate([(0, 2), (2, 3), (3, 6)])]
    old = dict(id="duplicate", kind="valley", points=[[2, 0], [2, 6]], faces=["face-1", "face-2"])
    real = dict(id="keep", kind="valley", points=[[3, 0], [3, 6]], faces=["face-2", "face-3"])
    graph = dict(roofFaces=faces, lines=[old, real], apexes=[])
    out = geometry.dissolve_duplicate_faces(graph, {"duplicate"}, roof, 1)
    assert [q["id"] for q in out["lines"]] == ["keep"]
    assert out["lines"][0]["faces"] == ["face-1", "face-3"]
    assert sorted(q["areaM2"] for q in out["roofFaces"]) == [18, 18]
    # Another physical crease still needs both of these faces. Merging would erase it.
    competing = {**real, "id": "held", "faces": old["faces"]}
    assert (
        geometry.dissolve_duplicate_faces(
            {**graph, "lines": [old, competing]}, {"duplicate"}, roof, 1
        )
        is None
    )


def test_internal_endpoint_reaches_old_face_along_an_adjoining_crease():
    boundary = box(0, 0, 10, 10).boundary
    origin = (5, 5)
    next_ = (7, 6)
    graph = {origin: [(2, 4), next_], next_: [origin, (11, 8)]}
    result = branches.arrivals(origin, (2, 4), graph, boundary, 1)
    assert len(result) == 1 and result[0][0] == list(origin)
    np.testing.assert_allclose(result[0][1], [next_, (10, 7.5)])


def test_whole_layout_must_preserve_the_supported_length_of_a_valley():
    def graph(*paths):
        return {"lines": [dict(kind="valley", points=p) for p in paths]}

    baseline = graph([(0, 0), (5, 0)])
    assert outlets.preserved(baseline, graph([(5, 0), (2, 0)], [(2, 0), (0, 0)]), 1)
    assert not outlets.preserved(baseline, graph([(0, 0), (1.5, 0)]), 1)
    assert not outlets.preserved(baseline, graph([(0, 0), (0, 5)]), 1)
    assert not outlets.preserved(baseline, graph([(0, 0.7), (5, 0.7)]), 1)
