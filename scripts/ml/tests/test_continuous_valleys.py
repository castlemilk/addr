import numpy as np
import pytest
from scripts.ml import roof_continuous_valleys as detector
from scripts.ml import roof_valley_gable_fit as gables
from shapely.geometry import LineString, Polygon, box


def line(uid, a, b, faces=("host", "wing"), kind="valley"):
    return {"id": uid, "kind": kind, "points": [a, b], "faces": list(faces)}


def split_roof():
    vertex = [5.0, 5.03]
    a = line("a", [1.0, 5.0], vertex, ("host", "left"))
    b = line("b", [9.0, 5.0], vertex, ("host", "right"))
    faces = [
        ("host", [[0, 0], [10, 0], [10, 5], [9, 5], vertex, [1, 5], [0, 5]]),
        ("left", [[0, 5], [1, 5], vertex, [5, 10], [0, 10]]),
        ("right", [vertex, [9, 5], [10, 5], [10, 10], [5, 10]]),
    ]
    return {
        "lines": [a, b],
        "apexes": [],
        "roofFaces": [dict(id=uid, ring=ring, holes=[]) for uid, ring in faces],
    }


def test_public_run_is_straight_with_two_auditable_faces_at_every_station():
    roof, graph = box(0, 0, 10, 10), split_roof()
    out = detector.revise(None, roof, 0.2, graph)
    (q,) = out["lines"]
    assert q["points"] == [[1, 5], [9, 5]]
    assert "faces" not in q
    assert [s["id"] for s in q["faceSpans"]] == ["a", "b"]
    assert q["faceSpans"][0]["points"][-1] == q["faceSpans"][1]["points"][0] == [5, 5]
    shapes = {f["id"]: Polygon(f["ring"]) for f in out["roofFaces"]}
    for s in detector.face_edges(out):
        assert len(s["faces"]) == 2
        assert all(
            shapes[k].boundary.buffer(1e-6).covers(LineString(s["points"])) for k in s["faces"]
        )
    assert detector.revise(None, roof, 0.2, out) == out
    assert graph == split_roof()
    reverse = {**graph, "lines": graph["lines"][::-1]}
    assert detector.revise(None, roof, 0.2, reverse)["lines"] == [q]


@pytest.mark.parametrize(
    "condition",
    [
        "bend",
        "apex",
        "ridge",
        "crossing",
        "fork",
        "gap",
        "different_faces",
        "courtyard",
        "parallel",
        "unsupported",
    ],
)
def test_keeps_distinct_folds_and_protected_nodes(condition):
    graph = split_roof()
    roof = box(0, 0, 10, 10)
    a, b = graph["lines"]
    if condition == "bend":
        b["points"][0] = [9, 7]
    elif condition == "apex":
        graph["apexes"] = [dict(point=a["points"][1])]
    elif condition in ("ridge", "crossing", "fork"):
        start = [5, 2] if condition == "crossing" else a["points"][1]
        graph["lines"].append(
            line("other", start, [5, 8], kind="valley" if condition == "fork" else "ridge")
        )
    elif condition == "gap":
        b["points"][1] = [5.5, 5.03]
    elif condition == "different_faces":
        b["faces"] = ["other", "right"]
    elif condition == "courtyard":
        roof = Polygon(roof.exterior.coords, [box(4.97, 4.98, 5.03, 5.08).exterior.coords])
    elif condition == "parallel":
        b["points"] = [[1, 5.3], [9, 5.3]]
    elif condition == "unsupported":
        b["faces"] = ["host", "absent"]
    assert all("faceSpans" not in q for q in detector.revise(None, roof, 0.2, graph)["lines"])


def test_small_turns_cannot_accumulate_into_one_false_chord():
    points = [[1, 4], [3, 4], [5, 4.22], [7, 4.66], [9, 5.32]]
    graph = {
        "lines": [
            line(str(i), a, b) for i, (a, b) in enumerate(zip(points[:-1], points[1:], strict=True))
        ],
        "apexes": [],
    }
    assert all(len(group) == 1 for group in detector.chains(graph, box(0, 0, 10, 10), 0.4))


def test_side_eave_must_be_supported_by_both_sensors():
    class Profile:
        g = 0.20
        cell = 0.5
        origin = ref = np.array([-2.0, -2.0])
        photo = np.ones((100, 100), dtype="f4")
        height = np.full((40, 40), 7.5, dtype="f4")

    roof = Polygon([(-6, -6), (4, -6), (4, -3), (11, -3), (11, 3), (4, 3), (4, 6), (-6, 6)])
    p = Profile()
    assert not gables.outlets(
        p, roof, np.array([0.0, 0.0]), np.array([[5.0, -5.0], [5.0, 5.0]]), np.array([10.0, 0.0])
    )


def test_exact_valley_through_different_faces_keeps_the_original_mesh():
    roof, graph = box(0, 0, 10, 10), split_roof()
    for q in graph["lines"]:
        q["points"] = [[x, 5.0] for x, _ in q["points"]]
    for face in graph["roofFaces"]:
        face["ring"] = [[x, 5.0 if y == 5.03 else y] for x, y in face["ring"]]
    # The crease endpoint is inside a long ring edge. Adding a mesh vertex here is unnecessary.
    graph["roofFaces"][0]["ring"].remove([9, 5])
    graph["roofFaces"][0]["surfaceTriangles"] = [[[0, 0], [10, 0], [5, 5]]]
    out = detector.revise(None, roof, 0.2, graph)
    assert len(out["lines"]) == 1
    assert out["roofFaces"] is graph["roofFaces"]
    assert out["lines"][0]["points"] == [[1, 5], [9, 5]]
