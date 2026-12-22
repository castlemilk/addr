from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
from scripts.ml import roof_crest_contacts as model
from shapely.geometry import Polygon


def wing(angle=0, mirror=False, t_offset=0.0):
    """A metric wing with a wrongly tilted ridge and a valley landing partway along it."""
    g = 0.1
    r = np.deg2rad(angle)
    matrix = np.array([[np.cos(r), -np.sin(r)], [np.sin(r), np.cos(r)]])
    if mirror:
        matrix[0] *= -1

    def pixels(points):
        return ((np.asarray(points) @ matrix + [30, 30]) / g).tolist()

    a, b = np.array([7.8, 4.5]), np.array([10.8, 4.5])
    left, right = a + [-0.18, 0.35], b + [-0.40, 0.54]
    head = left + 0.17 * (right - left)
    outlet = np.array([11, 7])
    branches = [
        ("c", "ridge", [left, right]),
        ("l", "hip", [left, [5, 6.6]]),
        ("r", "hip", [right, [14, 2]]),
        ("h", "hip", [right, [14, 7]]),
        ("v", "valley", [head, outlet]),
    ]
    ring = pixels([[2, 2], [14, 2], [14, 7], [11, 7], [11, 13], [2, 13]])
    start = a + [t_offset, 0]
    observations = [
        [a + [0.12, 0], b + [-0.12, 0]],
        [a + 0.12 * ([5, 6.6] - a), a + 0.89 * ([5, 6.6] - a)],
        [b + 0.12 * ([14, 2] - b), b + 0.89 * ([14, 2] - b)],
        [start + 0.22 * (outlet - start), start + 0.89 * (outlet - start)],
    ]
    lines = [
        dict(id=id_, kind=k, points=pixels(p[::-1] if mirror else p)) for id_, k, p in branches
    ]
    faces = [dict(id="surface", ring=pixels([left, right, [14, 2]]), holes=[])]
    graph = dict(
        lines=lines,
        roofFaces=faces,
        apexes=[dict(id="apex", point=pixels(left))],
        source="aerial",
        faceAudit={"status": "needs review"},
    )
    view = SimpleNamespace(segments=np.asarray(pixels(observations)), origin=np.zeros(2), scale=1.0)
    return graph, Polygon(ring), g, view, np.asarray(pixels([a, b])), np.asarray(pixels(start))


@pytest.mark.parametrize("angle,mirror", [(0, False), (73, False), (-32, True)])
def test_two_supported_ends_refit_a_single_crest_and_all_incident_folds(angle, mirror):
    graph, roof, g, view, expected, _ = wing(angle, mirror)
    original = deepcopy(graph)
    result = model.revise(graph, roof, g, [view])
    assert graph == original
    assert len(result["crestContacts"]["ridges"]) == 1
    points = {q["id"]: np.asarray(q["points"])[:: -1 if mirror else 1] for q in result["lines"]}
    np.testing.assert_allclose(points["c"], expected, atol=0.00001)
    for id_ in ("l", "v"):
        np.testing.assert_array_equal(points[id_][0], points["c"][0])
    for id_ in ("r", "h"):
        np.testing.assert_array_equal(points[id_][0], points["c"][1])
    np.testing.assert_array_equal(result["apexes"][0]["point"], points["c"][0])
    np.testing.assert_allclose(result["roofFaces"][0]["ring"][:2], expected, atol=0.00001)
    assert set(points) == {"c", "l", "r", "h", "v"}
    assert model.revise(result, roof, g, [view]) is result


def test_resolved_midspan_valley_keeps_its_own_t_junction():
    graph, roof, g, view, _, expected_t = wing(t_offset=0.55)
    result = model.revise(graph, roof, g, [view])
    ridge = np.array(result["lines"][0]["points"])
    valley = np.array(result["lines"][-1]["points"])
    np.testing.assert_allclose(valley[0], expected_t, atol=0.00001)
    assert min(np.linalg.norm(ridge - valley[0], axis=1)) * g > 0.50


def test_an_isolated_parallel_band_or_conflicting_captures_cannot_move_a_junction():
    graph, roof, g, view, _, _ = wing()
    one_end = SimpleNamespace(segments=view.segments[[0, 1, 3]], origin=view.origin, scale=1.0)
    assert model.revise(graph, roof, g, [one_end]) is graph
    alternate = SimpleNamespace(segments=view.segments + [0, 3.9], origin=view.origin, scale=1.0)
    assert model.revise(graph, roof, g, [view, alternate]) is graph


@pytest.mark.parametrize(
    "extra",
    [
        {"roofAttachments": [{"form": "likely-single-plane"}]},
        {"geometry_reviewed": True},
        {"terraceSteps": [{"id": "platform"}]},
        {"heightSource": {"source": "laser"}},
        {"roofForm": {"family": "low-slope"}},
    ],
)
def test_measured_reviewed_and_low_slope_drawings_remain_protected(extra):
    graph, roof, g, view, _, _ = wing()
    graph.update(extra)
    assert model.revise(graph, roof, g, [view]) is graph
