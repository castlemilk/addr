import numpy as np
from PIL import Image
from scripts.ml import vicmap_ridge_overlap as overlap
from scripts.ml import vicmap_ridge_stops as station
from scripts.ml.training.evaluate_vicmap_ridge_stops import projected
from shapely.geometry import box


def frame():
    return station.StopPhoto(Image.new("RGB", (100, 100), "gray"), box(2, 2, 98, 98), 0.12)


def test_subpixel_t_junction_and_eave_are_protected():
    f = frame()
    edge = np.array([[12, 48], [38, 48]], float)
    assert not station.free_tip(f, edge, np.array([[[38, 22], [38, 75]]]))
    assert station.free_tip(f, edge, np.empty((0, 2, 2)))
    assert not station.free_tip(f, np.array([[38, 48], [2, 48]]), np.empty((0, 2, 2)))
    assert not station.safe_move(f, edge, np.array([48, 48]), np.array([[[44, 30], [44, 60]]]))


def test_overlap_requires_two_staggered_spans_and_respects_neighbor_order():
    a = np.array([[10, 50], [56, 50]], float)
    b = np.array([[44, 53], [66, 55]], float)
    first = overlap.layout(a, b, 0.12)
    second = overlap.layout(a, b[::-1], 0.12)
    assert first is not None
    np.testing.assert_array_equal(first[0], second[0])
    np.testing.assert_array_equal(first[1], second[1])
    assert overlap.layout(a, a + [0, 4], 0.12) is None
    assert overlap.layout(a, b + [0, 30], 0.12) is None


def test_shortening_preserves_far_end_and_never_creates_a_second_line():
    f = frame()
    base = [
        dict(points=[[10, 50], [56, 50]], kind="ridge", source="native junction termination"),
        dict(points=[[44, 53], [66, 55]], kind="ridge", source="inherited"),
    ]
    before = np.array(base[0]["points"], float)
    lines, ed = overlap.draw(f, base, [(0, 1, 1, 0.6, 1.44)], "replacement", 0.45)
    assert len(ed) == 1 and len(lines) == len(base)
    np.testing.assert_array_equal(lines[0]["points"][0], before[0])
    np.testing.assert_array_equal(base[0]["points"], before)
    assert lines[1] == base[1]
    assert abs(np.linalg.norm(np.array(lines[0]["points"][1]) - before[1]) * f.g - 0.864) < 1.0e-5


def test_endpoint_error_is_independent_of_prediction_order_and_distinct_from_overhang():
    ref = np.array([[2.0, 1.0], [2.0, 6.0]])
    p = np.array([[3.0, -1.0], [2.0, 6.0]])
    m = projected(ref, p, 0.2)
    assert m == projected(ref, p[::-1], 0.2)
    assert m["upperOverrunM"] == 0.4
    assert m["upperPointErrorM"] > 0.4
    assert m["lowerOverrunM"] == 0.0
