import numpy as np
import pytest
from PIL import Image
from scripts.ml import valley_endpoint_field as field
from scripts.ml import valley_endpoint_guard as guard
from scripts.ml import valley_endpoint_routes as routes
from shapely import union_all
from shapely.geometry import Polygon, box


def graph(roof, lines):
    return dict(
        lines=lines,
        roofFaces=[field.parent.trial.parent.trial.face_data(roof, 0, 1)],
        apexes=[],
        faceAudit={},
        visibleSeams=[],
    )


def test_seed_offsets_move_both_ends_in_the_image_coordinate_frame():
    original = np.array([[9.5, 12.3], [13.8, 17.2]])
    target = np.array([[9.7, 12.5], [15.1, 15.5]])
    for a, b in ((original, target), (original[::-1], target[::-1])):
        basis, length = routes.seed_frame(a)
        predicted = a + (routes.offsets(a, b) @ basis) * length
        assert np.allclose(predicted, b)
        matrix = np.array([[0, -1], [1, 0]])
        assert np.allclose(routes.offsets(a @ matrix, b @ matrix), routes.offsets(a, b))


def test_corrected_endpoint_closes_two_faces_and_keeps_previous_drawing():
    roof = box(0, 0, 12, 10)
    old = dict(id="previous", kind="valley", points=[[0, 3], [7, 5]], faces=[])
    oldgraph = graph(roof, [old])
    params = dict(limit=1, minimum=0.7, snapM=0.45, replaceOpen=True)
    proposal = dict(anchor=1, score=0.91, points=[[0, 3], [11.7, 7]])
    result = field.apply(oldgraph, roof, 1, [proposal], params)
    assert oldgraph["lines"] == [old] and len(oldgraph["roofFaces"]) == 1
    assert len(result["lines"]) == 1 and result["lines"][0]["points"][1] == pytest.approx([12, 7])
    assert len(result["lines"][0]["faces"]) == 2
    faces = [Polygon(p["ring"], p["holes"]) for p in result["roofFaces"]]
    assert len(faces) == 2 and union_all(faces).equals(roof)
    assert field.apply(oldgraph, roof, 1, [proposal], {**params, "minimum": 0.99})["lines"] == [old]


def test_a_courtyard_blocks_a_return_and_a_supported_seam_is_preserved():
    roof = Polygon([(0, 0), (16, 0), (16, 12), (0, 12)], holes=[[(6, 4), (10, 4), (10, 8), (6, 8)]])
    params = dict(limit=1, minimum=0.1, snapM=0.45, replaceOpen=True)
    proposal = dict(anchor=1, score=0.99, points=[[0, 6], [16, 6]])
    assert not field.apply(graph(roof, []), roof, 1, [proposal], params)["lines"]
    old = dict(id="closed", kind="valley", points=[[0, 3], [16, 3]], faces=["a", "b"])
    base = graph(roof, [old])
    assert field.apply(base, roof, 1, [{**proposal, "points": [[0, 3], [12, 2]]}], params)[
        "lines"
    ] == [old]
    assert len(field.Endpoints(Image.new("RGB", (100, 100)), roof, 0.5).anchors) > 0


def test_shallow_duplicate_is_invariant_to_endpoint_order_and_broad_returns_survive():
    a = np.array([[15, 30], [85, 30]])
    b = np.array([[19, 31], [81, 40]])
    for p, q in ((a, b), (a[::-1], b), (b[::-1], a[::-1])):
        shared = guard.shared_band(p, q, 0.1)
        assert shared is not None
        x, y, n = shared
        assert 0.48 < abs((x[2] - y[2]) @ n) * 0.1 < 0.66
    assert guard.shared_band(a, [[15, 30], [62, 75]], 0.1) is None
    assert guard.shared_band(a, a + [0, 30], 0.1) is None
    assert guard.shared_band(a, a + [68, 1], 0.1) is None


def test_restore_the_previous_faces_only_when_a_new_valley_duplicates_one_crease(monkeypatch):
    photo, roof = Image.new("RGB", (100, 100), "gray"), box(1, 1, 97, 97)

    def line(uid, y, kind, source):
        return dict(id=uid, kind=kind, points=[[15, y], [85, y]], source=source)

    reference = line("initial", 30, "valley", "earlier")
    added = line("new", 31.5, "valley", field.VERSION)
    parent = graph(roof, [reference])
    newer = {**parent, "lines": [reference, added], "roofFaces": [{"id": "phantom-face"}]}
    monkeypatch.setattr(guard.policy, "predict", lambda *args: newer)
    monkeypatch.setattr(guard.policy.field.parent, "predict", lambda *args: parent)
    result = guard.predict(photo, roof, 0.1)
    assert result["lines"] == parent["lines"] and result["roofFaces"] == parent["roofFaces"]
    assert result["endpointChecks"][0]["neighbour"] == "initial"
    assert len(newer["lines"]) == 2 and newer["roofFaces"] == [{"id": "phantom-face"}]
    # Two nearby valleys can bound separate faces on either side of a ridge or a courtyard.
    added["points"] = [[15, 39], [85, 39]]
    newer["lines"].append(line("between", 34.5, "ridge", "earlier"))
    assert guard.conflict(photo, roof, 0.1, newer) is None
    newer["lines"].pop()
    slot = Polygon(roof.exterior.coords, holes=[[(40, 33), (61, 33), (61, 37), (40, 37)]])
    assert guard.conflict(photo, slot, 0.1, newer) is None
    added["source"] = "earlier"
    assert guard.conflict(photo, roof, 0.1, newer) is None
