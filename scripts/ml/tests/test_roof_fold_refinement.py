import numpy as np
from PIL import Image
from scripts.ml import roof_fold_alignment as align
from scripts.ml import roof_fold_evidence as evidence
from scripts.ml import roof_fold_release as release
from scripts.ml import roof_hipped_ridge_alignment as caps
from scripts.ml.roof_segment_model import face_data
from shapely import union_all
from shapely.geometry import LineString, Polygon, box


def fan(rim, center, intermediate=None):
    faces = []
    lines = []
    n = len(rim)
    for i, (a, b) in enumerate(zip(rim, rim[1:] + rim[:1], strict=True)):
        path = [a, b]
        if b == intermediate:
            path.append(np.mean([b, center], axis=0))
        path.append(center)
        if a == intermediate:
            path.append(np.mean([a, center], axis=0))
        faces.append(face_data(Polygon(path), i, 0.1))
    for i, p in enumerate(rim):
        lines.append(
            dict(
                id=f"r{i}",
                kind="hip",
                points=[list(center), list(p)],
                faces=[faces[(i - 1) % n]["id"], faces[i]["id"]],
            )
        )
    return dict(
        lines=lines, roofFaces=faces, apexes=[dict(point=list(center), id="tip")], visibleSeams=[]
    )


def assert_seated(gr, roof):
    fs = {f["id"]: Polygon(f["ring"], f["holes"]) for f in gr["roofFaces"]}
    assert union_all(list(fs.values())).symmetric_difference(roof).area < 0.0001
    for q in gr["lines"]:
        path = LineString(q["points"])
        assert len(set(q["faces"])) == 2
        assert all(path.difference(fs[f].boundary.buffer(0.001)).is_empty for f in q["faces"])


def test_moving_a_junction_carries_intermediate_face_vertices_and_its_apex():
    rim = [(0, 0), (100, 0), (100, 100), (0, 100)]
    roof = Polygon(rim)
    gr = fan(rim, (50, 46), intermediate=(100, 100))
    updated = align.shift_graph(gr, roof, 0.1, {(50, 46): np.array([53, 48])})
    assert updated is not gr
    assert_seated(updated, roof)
    assert updated["apexes"][0]["point"] == [53.0, 48.0]
    assert any([76.5, 74.0] in f["ring"] for f in updated["roofFaces"])
    assert gr["apexes"][0]["point"] == [50, 46]


def test_upper_eave_leaves_the_entire_footprint_and_stops_two_folds_at_the_step():
    rim = [(0, 0), (110, 0), (110, 60), (75, 60), (75, 130), (0, 130)]
    roof = Polygon(rim)
    gr = fan(rim, (40, 35))
    old = np.array([[110.0, 60.0], [75.0, 60.0]])
    new = np.array([[110.0, 50.0], [75.0, 50.0]])
    edited = align.inset_graph(gr, roof, 0.1, old, new)
    assert edited is not gr
    assert len(edited["roofFaces"]) == len(gr["roofFaces"]) + 1
    assert len(edited["lines"]) == len(gr["lines"])
    assert_seated(edited, roof)
    assert all(any(v.tolist() in q["points"] for q in edited["lines"]) for v in new)
    assert edited["upperEave"]["outerCorners"] == old.tolist()


def test_short_crest_uses_both_hips_and_an_independent_normal_to_the_eave():
    outline = box(0, 0, 80, 125)
    a = [37.0, 35.0]
    b = [44.0, 55.0]
    paths = [
        ("ridge", a, b),
        ("hip", [0.0, 0.0], a),
        ("hip", [80.0, 0.0], a),
        ("valley", [2.0, 71.0], b),
        ("hip", [63.0, 88.0], b),
    ]
    gr = {"lines": [dict(kind=k, points=[p, q]) for k, p, q in paths]}
    obs = evidence.Evidence(Image.new("RGB", (150, 150), "gray"), outline, 0.1)
    count = obs.matrix(np.array([[a, b]])).shape[1]
    neutral = dict(
        mean=np.zeros(count),
        scale=np.ones(count),
        linear=np.zeros((count, 2)),
        bias=np.zeros(2),
        out=np.zeros((2, 4)),
        offset=np.zeros(4),
    )
    result = caps.proposals(obs, gr, neutral)
    assert len(result) == 1
    _, shift = result[0]
    np.testing.assert_allclose(shift[tuple(a)][0], shift[tuple(b)][0], atol=1.0e-7)
    assert not caps.proposals(obs, {"lines": gr["lines"][1:]}, neutral)


def test_duplicate_guard_preserves_different_roles_and_different_extents():
    a = dict(id="a", kind="ridge", points=[[0, 0], [10, 0]])
    b = dict(id="b", kind="ridge", points=[[0.1, 0.08], [9.95, 0.08]], pairedWith="a")
    rule = dict(separation=0.18, extension=0.14, minRatio=0.88, score=0.45)

    def accepted(q):
        return release.supported({"lines": [a, q]}, [("pair", 0.8, 1.0, q)], 1.0, rule)

    assert accepted(b)
    assert not accepted({**b, "kind": "valley"})
    assert not accepted({**b, "points": [[0.0, 0.25], [10.0, 0.25]]})
    assert not accepted({**b, "points": [[0.0, 0.08], [7.0, 0.08]]})
    assert not accepted({**b, "points": [[0.35, 0.08], [10.35, 0.08]]})
