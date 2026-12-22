from types import SimpleNamespace

import numpy as np
import pytest
from scripts.ml import roof_shape_candidates as shapes
from scripts.ml import roof_shape_model as model
from scripts.ml import roof_shape_observations as evidence
from scripts.ml import roof_shape_valley_check as valleys
from shapely import union_all
from shapely.geometry import LineString, Polygon, box


def assert_partition(roof, graph):
    faces = {f["id"]: Polygon(f["ring"], f["holes"]) for f in graph["roofFaces"]}
    cover = union_all(list(faces.values()))
    assert cover.symmetric_difference(roof).area < 1e-4
    assert abs(sum(f.area for f in faces.values()) - cover.area) < 1e-4
    for q in graph["lines"]:
        assert len(set(q["faces"])) == 2
        p = LineString(q["points"])
        for idx in q["faces"]:
            assert faces[idx].boundary.buffer(0.001).covers(p)


@pytest.mark.parametrize(
    ("family", "offsets", "count", "peaks"),
    [
        (0, (0, 0), (1, 0), 2),
        (1, (0.25, 0), (1, 2), 2),
        (2, (0.2, 0.2), (1, 4), 2),
        (3, (0.5, 0.5), (0, 4), 1),
    ],
)
def test_hip_and_gable_ends_share_their_two_faces(family, offsets, count, peaks):
    roof = box(5, 3, 25, 15)
    frame = shapes.Frame(np.array([5.0, 3.0]), np.array([[20.0, 0.0], [0.0, 12.0]]))
    graph = shapes.draw(roof, 1.0, frame, (0.5, 0.0, *offsets), family)
    assert_partition(roof, graph)
    assert tuple(sum(q["kind"] == k for q in graph["lines"]) for k in ("ridge", "hip")) == count
    assert len(graph["apexes"]) == peaks


def test_notch_clips_a_full_ridge_at_both_actual_eaves():
    roof = Polygon([(0, 0), (20, 0), (20, 16), (15, 16), (15, 5), (8, 5), (8, 16), (0, 16)])
    frame = shapes.Frame(np.zeros(2), np.array([[20.0, 0.0], [0.0, 16.0]]))
    graph = shapes.draw(roof, 1.0, frame, (0.5, 0.0, 0.0, 0.0), 0)
    assert_partition(roof, graph)
    ridge = sorted(LineString(q["points"]).length for q in graph["lines"])
    assert ridge == pytest.approx([5, 8])


def test_laser_planes_recover_full_gable_in_native_photo_coordinates():
    iy, ix = np.mgrid[:62, :88]
    cell = 0.5
    mask = ((ix >= 12) & (ix <= 74) & (iy >= 10) & (iy <= 50)).astype("u1")
    z = (8 - abs(iy - 30) * cell * 0.46).astype("f4")
    p = SimpleNamespace(height=z, mask=mask, cell=cell, ref=np.array([24.0, 11.0]))
    g = 0.25
    roof = box(48, 31, 172, 111)
    offers = evidence.measured(SimpleNamespace(profile=p, g=g, roof=roof))
    gr = next(q for name, q, _ in offers if name == "laser-pitches")
    assert_partition(roof, gr)
    ridge = [q for q in gr["lines"] if q["kind"] == "ridge"]
    assert len(ridge) == 1
    assert (
        LineString(ridge[0]["points"]).hausdorff_distance(LineString([(48, 71), (172, 71)])) * g
        < 0.25
    )


def test_disallowed_family_and_missed_threshold_preserve_current_drawing():
    options = [("gable", {}, []), ("hip", {}, [])]
    preds = np.array([[1, 0, 0, 0], [10, 0, 0, 0]])
    assert model.choose(options, preds, {"gable": 3.0, "hip": None}) is None
    assert model.choose(options, preds, {"gable": 2.5, "hip": None}) == 0


def test_valley_continuity_uses_whole_length_and_direction():
    old = [[0, 0], [8, 0]]
    parts = [[[8, 0], [4, 0]], [[0, 0], [4, 0]]]
    crossing = [[4, -2], [4, 2]]
    assert valleys.agreement([old], parts, 1.0)[0] == 1.0
    assert valleys.agreement([old], [crossing], 1.0)[0] == 0.0
    assert valleys.agreement([old], parts[:1], 1.0)[0] < 0.84


def test_height_evidence_protects_real_valley_and_filters_weak_new_channel():
    policy = {"protect": 0.32, "require": 0.3}
    proposed = [("new", "shadow", 0.12), ("new", "channel", 0.7)]
    assert valleys.decision([("lost", "confirmed", 0.6), *proposed], policy) == (True, {"shadow"})
    assert valleys.decision([("lost", "weak", 0.1), *proposed], policy) == (False, {"shadow"})
