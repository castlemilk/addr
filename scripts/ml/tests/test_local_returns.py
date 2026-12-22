"""Regression cases for the local level experiment."""

import itertools

import numpy as np
import pytest
from scripts.ml import roof_bounded_returns as final
from scripts.ml import roof_local_setbacks as steps
from scripts.ml.training import annotate_local_returns as annotate
from shapely.affinity import rotate
from shapely.geometry import Polygon, box


def test_depth_sweep_minimizes_ordered_cost():
    rng = np.random.default_rng(2)
    for _ in range(6):
        cost, high, low = rng.random((3, 4, 5))
        penalty = 0.6

        def objective(path, cost=cost, high=high, low=low, penalty=penalty):
            total = sum(cost[j, i] for i, j in enumerate(path))
            for i, (j, k) in enumerate(zip(path, path[1:], strict=False)):
                if k != j:
                    a, b = (high, low) if j < k else (low, high)
                    total += penalty * (1 - 0.4 * a[j, i] - 0.4 * b[k, i + 1])
            return total

        exact = min(map(objective, itertools.product(range(4), repeat=5)))
        assert objective(steps.linked(cost, high, low, penalty)) == pytest.approx(exact)


def test_reflex_labels_invariant_to_ring_order():
    p = Polygon([(0, 0), (7, 0), (7, 3), (4, 3), (4, 7), (0, 7)])
    for q in (p, p.reverse()):
        assert np.asarray(q.exterior.coords)[:-1][annotate.vertices(q)].tolist() == [[4, 3]]


def test_local_frame():
    p = annotate.world([20, 30, 200, np.pi / 2], box(40, 35, 60, 45))
    assert p.bounds == pytest.approx((30, 10, 50, 50))


@pytest.mark.parametrize("angle", [0, 90, 180, 270])
def test_resolve_only_between_arms(angle):
    p = box(0, 0, 10, 10)
    notch = box(3, -1, 7, 3)
    full = p - notch
    proposal = p - box(0, -1, 7, 3)

    def orient(z):
        return rotate(z, angle, origin=(0, 0))

    result, why = final.guarded(
        orient(p), orient(proposal), orient(full), np.eye(2, 3), 1.0, "setback"
    )
    assert why == "two arms"
    assert result.equals(orient(full))


def test_exposed_corner_and_unchanged():
    p = box(0, 0, 10, 10)
    tested = p - box(6, 7, 11, 11)
    for q, reason in [(tested, "setback"), (p, "preserve")]:
        actual, _ = final.guarded(p, q, tested, np.eye(2, 3), 1.0, reason)
        assert p.equals(actual)


def test_ambiguous_marks_stay_out():
    draft = {"windows": {"A1": [10, 10, 40, 0]}, "labels": [["A1", "", "", "low", "occluded"]]}
    split = {"A": {"role": "train", "sha": "image"}}
    item = annotate.encode(draft, split)["A1"]
    assert not item["eligible"] and "full" not in item


def test_invalid_polygon_raises():
    with pytest.raises(ValueError):
        annotate.outline(None, "10 10 15 15 10 15 15 10")


def test_incident_edges_do_not_overwrite_different_levels():
    draft = {
        "windows": {"T1": [50, 50, 100, 0]},
        "labels": [["T1", "15 10 60 70", "58 20 92 35", "medium", "possible cover"]],
    }
    split = {"T": {"role": "calibration", "sha": "checked", "bounds": [0, 0, 100, 100]}}
    item = annotate.encode(draft, split)["T1"]
    from shapely.geometry import shape

    top, full = shape(item["primary"]), shape(item["full"])
    other = shape(item["attached"][0])
    assert (other & top).area == 0 and (other | top).equals(full)
    assert len(item["fullCorners"]) == 8
