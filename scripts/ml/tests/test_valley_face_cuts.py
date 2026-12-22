import numpy as np
import pytest
from scripts.ml import roof_valley_face_cuts as cuts
from shapely.geometry import Polygon, box
from shapely.ops import unary_union


def graph(faces, lines=(), seams=()):
    return dict(
        roofFaces=[cuts.segment.face_data(p, i, 1) for i, p in enumerate(faces)],
        lines=list(lines),
        apexes=[],
        visibleSeams=list(seams),
        faceAudit={},
    )


def proposed(points, owner="face-1", seam=None):
    return dict(points=points, owner=owner, seam=seam, source=[0])


def test_new_valley_divides_a_face_to_both_edges_and_preserves_its_area():
    outer = box(0, 0, 12, 10)
    base = graph([outer])
    q = proposed([[0, 0], [10, 10]])
    out = cuts.apply(base, [q], [0.9], [0], 1)
    assert out["valleyFaceDecisions"] == [0] and base["lines"] == []
    assert len(out["roofFaces"]) == 2
    faces = {f["id"]: Polygon(f["ring"], f["holes"]) for f in out["roofFaces"]}
    assert unary_union(list(faces.values())).equals(outer)
    assert set(out["lines"][0]["faces"]) == set(faces)
    for pt in q["points"]:
        assert all(f.boundary.distance(cuts.Point(pt)) == 0 for f in faces.values())


def test_split_keeps_a_published_ridge_whole_and_allows_a_deferred_boundary_to_be_noded():
    roof = [box(0, 0, 6, 10), box(6, 0, 10, 10)]
    line = dict(id="shared", kind="ridge", faces=["face-1", "face-2"], points=[[6, 0], [6, 10]])
    q = proposed([[0, 0], [6, 5]])
    assert cuts.face_split(graph(roof, [line]), q, 1, 0.9) is None
    deferred = {**line, "kind": "unclassified"}
    out = cuts.face_split(graph(roof, seams=[deferred]), q, 1, 0.9)
    assert len(out["visibleSeams"]) == 2 and len(out["lines"]) == 1
    assert sum(cuts.LineString(r["points"]).length for r in out["visibleSeams"]) == pytest.approx(
        10
    )
    end = cuts.face_split(graph(roof, [line]), proposed([[0, 0], [6, 10]]), 1, 0.9)
    assert end["lines"][0]["id"] == "shared" and end["lines"][0]["points"] == line["points"]


def test_selection_rejects_a_second_trace_of_the_same_valley():
    v = dict(id="one", kind="valley", faces=["face-1", "face-2"], points=[[2, 1], [2, 9]])
    g = graph([box(0, 0, 5, 10)], [v])
    opts = [proposed([[2.4, 1], [2.4, 8]]), proposed([[0, 0], [4, 9]])]
    assert cuts.select(opts, np.array([0.95, 0.8]), dict(threshold=0.5, limit=3), g, 1) == [1]


def test_restored_join_uses_its_exact_endpoints_and_both_existing_faces():
    r = dict(id="seam", kind="unclassified", faces=["face-1", "face-2"], points=[[6, 0], [6, 4]])
    g = graph([box(0, 0, 6, 4), box(6, 0, 10, 4)], seams=[r])
    q = proposed(r["points"], owner=None, seam="seam")
    out = cuts.apply(g, [q], [0.78], [0], 1)
    assert out["lines"][0] == {**r, "kind": "valley", "score": 0.78}
    assert out["roofFaces"] == g["roofFaces"] and not out["visibleSeams"]
    assert g["visibleSeams"] == [r]


def test_split_preserves_a_courtyard():
    outer = box(0, 0, 12, 12).difference(box(6, 3, 10, 8))
    out = cuts.face_split(graph([outer]), proposed([[2, 0], [2, 12]]), 1, 0.85)
    parts = [Polygon(r["ring"], r["holes"]) for r in out["roofFaces"]]
    assert unary_union(parts).equals(outer) and sum(len(f.interiors) for f in parts) == 1


@pytest.mark.parametrize(
    "arms,corner_arms",
    [([[0, 6], [12, 6]], False), ([[0, 12], [12, 12]], True)],
)
def test_supported_three_way_junction_divides_one_face_without_creating_extra_typed_lines(
    arms, corner_arms
):
    outer = box(0, 0, 12, 12)
    base = graph([outer])
    valley = {**proposed([[6, 0], [6, 6]]), "crossbar": arms, "cornerArms": corner_arms}
    out = cuts.apply(base, [valley], [0.8], [0], 1)
    assert len(out["roofFaces"]) == 3
    assert [r["kind"] for r in out["lines"]] == ["valley"]
    assert [r["kind"] for r in out["visibleSeams"]] == ["unclassified", "unclassified"]
    faces = {f["id"]: Polygon(f["ring"], f["holes"]) for f in out["roofFaces"]}
    assert unary_union(list(faces.values())).equals(outer)
    for row in out["lines"] + out["visibleSeams"]:
        assert len(set(row["faces"])) == 2
        assert all(faces[f].boundary.covers(cuts.LineString(row["points"])) for f in row["faces"])


def test_valley_cannot_cut_across_an_open_courtyard():
    outer = box(0, 0, 12, 12).difference(box(4, 4, 8, 8))
    out = cuts.apply(graph([outer]), [proposed([[0, 6], [12, 6]])], [0.95], [0], 1)
    assert not out["valleyFaceDecisions"] and not out["lines"]


def test_deferred_valley_keeps_its_exact_boundary_and_face_memberships():
    from scripts.ml import roof_valley_face_quality as quality

    ridge = dict(id="ridge", kind="ridge", faces=["a", "b"], points=[[1, 2], [4, 3]])
    weak = dict(id="uncertain", kind="valley", faces=["b", "c"], points=[[1, 0], [3, 2]])
    strong = {**weak, "id": "accepted"}
    previous = {**weak, "id": "earlier-seam", "kind": "unclassified"}
    original = dict(
        lines=[ridge, weak, strong],
        visibleSeams=[previous],
        roofFaces=[{"id": "a"}],
        apexes=[{"point": [4, 3]}],
    )
    out = quality.defer(original, [0.05, 0.7], 0.15)
    assert out["lines"] == [ridge, strong]
    assert out["visibleSeams"] == [previous, {**weak, "kind": "unclassified"}]
    assert out["roofFaces"] == original["roofFaces"] and out["apexes"] == original["apexes"]
    assert original["lines"] == [ridge, weak, strong] and original["visibleSeams"] == [previous]
    with pytest.raises(ValueError):
        quality.defer(original, [0.9], 0.15)
