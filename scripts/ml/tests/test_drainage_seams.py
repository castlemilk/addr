import numpy as np
import pytest
from PIL import Image
from scripts.ml import review_drainage_steps
from scripts.ml import roof_drainage_seams as drainage
from scripts.ml.roof_skeleton_events import bounded_solver
from scripts.ml.roof_structure import _skeleton_for_outline
from shapely.geometry import Polygon


def test_skeleton_retries_end_when_an_opening_touches_an_eave():
    from py_straight_skeleton import algorithm

    ring = [
        (-8.5318, 10.6733),
        (-10.0518, -8.7177),
        (8.2842, -10.6977),
        (9.4722, 0.2923),
        (9.3856, 0.2869),
        (10.3082, 8.5773),
    ]
    hole = [(9.2802, -0.6567), (9.3105, -0.3855), ring[3]]
    before = algorithm.GLOBAL_ALGORITHM_TRACER
    with pytest.raises(RuntimeError, match="event budget"), bounded_solver():
        _skeleton_for_outline(Polygon(ring, [hole]), ring)
    assert algorithm.GLOBAL_ALGORITHM_TRACER is before


def line(name, a, b, faces):
    return {"id": name, "kind": "valley", "points": [a, b], "faces": faces}


def test_raised_step_flag_keeps_a_surveyed_run_available(monkeypatch):
    roof = Polygon([(0, 0), (10, 0), (10, 10), (0, 10)])
    valley = line("a", [1, 5], [9, 5], ["left", "right"])
    graph = {"lines": [valley], "visibleSeams": [], "roofFaces": [], "apexes": []}
    monkeypatch.setattr(review_drainage_steps, "fits_eave", lambda *args: True)
    checked = review_drainage_steps.resolve(
        graph, roof, 1, {"a": (0.11, 0.96, 0.04)}, {"step": 0.85, "stepValleyMax": 0.45}
    )
    assert checked["lines"] == [valley]
    assert [q["id"] for q in checked["raisedStepChecks"]] == ["a"]


def test_sliver_becomes_one_straight_physical_line_with_original_face_spans():
    roof = Polygon([(0, 0), (10, 0), (10, 10), (0, 10)])
    a = line("in", [1, 5], [5, 5], ["left", "lower"])
    b = line("through", [5, 5], [9, 5], ["right", "lower"])
    c = line("sliver", [5, 5], [9, 5.35], ["left", "right"])
    graph = {"lines": [a, b, c], "roofFaces": [], "apexes": [{"point": [5, 5]}], "visibleSeams": []}
    actual = drainage.assemble(graph, roof, 1, {"in": 0.8, "through": 0.8, "sliver": 0.65})
    assert len(actual["lines"]) == 1
    trace = actual["lines"][0]
    assert sorted(trace["points"]) == [[1.0, 5.0], [9.0, 5.0]]
    assert {s["id"] for s in trace["faceSpans"]} == {"in", "through"}
    assert [s["id"] for s in actual["visibleSeams"]] == ["sliver"]
    assert actual["apexes"] is graph["apexes"]
    assert graph["lines"] == [a, b, c]


def test_real_v_and_unconnected_parallel_drainage_remain_separate():
    roof = Polygon([(0, 0), (15, 0), (15, 15), (0, 15)])
    a = line("west", [2, 2], [6, 6], ["left", "center"])
    b = line("east", [6, 6], [10, 2], ["right", "center"])
    c = line("parallel", [2, 2.3], [6, 6.3], ["other", "center"])
    graph = {"lines": [a, b, c], "roofFaces": [], "apexes": [], "visibleSeams": []}
    assert drainage.assemble(graph, roof, 1, {}) is graph


def test_feature_samples_keep_native_scale_and_endpoint_order():
    g = 0.15
    pix = np.random.default_rng(32).integers(35, 235, (96, 104, 3), dtype=np.uint8)
    im = Image.fromarray(pix)
    roof = Polygon([(15, 18), (82, 18), (82, 72), (15, 72)])
    points = np.array([[[24.0, 26.0], [68.0, 54.0]]])
    a = drainage.optical([im, im], roof, g, points)
    b = drainage.optical([im, im], roof, g, points[:, ::-1])
    np.testing.assert_allclose(a, b, atol=1e-7)
    assert np.isfinite(a).all()
    assert drainage.optical([im], roof, g, points).shape == a.shape
