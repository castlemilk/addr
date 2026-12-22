"""Synthetic invariants, using no saved building or label in the predictor."""

import sys

import numpy as np
import pytest
import torch
from scripts.ml import eave_pairs as e
from scripts.ml.training import solve_eave_pairs as solver
from shapely import Polygon, box

# Historical training modules import their complete experiment ancestry.
# Keep the higher limit local to those imports under pytest's assertion rewriter.
_limit = sys.getrecursionlimit()
try:
    sys.setrecursionlimit(max(4096, _limit))
    from scripts.ml.training import corner_eave_pairs as pivot
    from scripts.ml.training import motion_eave_pairs as camera
finally:
    sys.setrecursionlimit(_limit)

P = box(40, 40, 160, 140)
SIZE = (202, 202)


def peaks(p, xy):
    normal = e.spans(p)[2]
    return np.array([-((solver.A - v) ** 2 + (solver.B - v) ** 2) / 0.005 for v in normal @ xy])


def test_straight_line_scans_ends_in_order():
    left, right, w = e.line_indices()
    a = torch.arange(49.0).repeat(e.N)
    z = torch.lerp(a[left], a[right], w).view(e.N, 49, 49)
    np.testing.assert_allclose(z[:, 9, 30], 9 + 21 * e.T, atol=1e-5)
    np.testing.assert_allclose(z[:, 30, 9], 30 - 21 * e.T, atol=1e-5)
    assert z[:, 24, 24].eq(24).all()


def test_displaced_frame_does_not_deform_polygon():
    expected = np.array([0.9, -0.6])
    logits = peaks(P, expected)
    motion = solver.align(P, 0.1, logits)["motion"]
    np.testing.assert_allclose(motion, expected, atol=0.05)
    changes = solver.propose(P, 0.1, logits, motion, 0)
    q, state = solver.fit(P, 0.1, SIZE, changes, 0)
    assert state == "held" and q.equals_exact(P, 0)
    xy = solver.translate_view(P, motion, 0.1)
    np.testing.assert_allclose(
        np.subtract(xy.centroid.coords, P.centroid.coords), [expected / 0.1], atol=0.5
    )


def test_no_camera_from_two_parallel_runs():
    thin = box(10, 10, 120, 15)
    assert solver.align(thin, 0.1, peaks(thin, [0.6, 0.2])) is None


@pytest.mark.parametrize("ends", [[0.0, -0.6], [0.6, 0.0]])
def test_only_one_corner_moves_and_other_end_is_pinned(ends):
    option = [dict(index=0, ends=ends, evidence=1.0)]
    q, state = pivot.apply(P, 0.1, SIZE, option, 0.8)
    assert q.is_valid and state == "fitted"
    assert len(q.exterior.coords) == len(P.exterior.coords)
    np.testing.assert_allclose(
        np.linalg.norm(e.spans(q)[0] - e.spans(P)[0], axis=1), np.abs(ends + [0, 0]) / 0.1
    )
    assert pivot.apply(P, 0.1, SIZE, option, 1.1) == (P, "held")


def test_genuine_setback_and_courtyard():
    p = Polygon([(10, 10), (65, 10), (65, 26), (120, 26), (120, 110), (10, 110)])
    z = peaks(p, [0.0, 0.0])
    assert not pivot.choices(p, 0.1, {"joint": z, "colour": z}, [0, 0])
    p = Polygon(P.exterior, [box(90, 90, 100, 100).exterior])
    assert pivot.apply(p, 0.1, SIZE, [dict(index=1, ends=[0.5, 0], evidence=1.0)], 0.4) == (
        p,
        "opening",
    )


def test_reject_clip_and_double_ended_move():
    assert pivot.apply(P, 0.1, SIZE, [dict(index=1, ends=[0.5, 0.5], evidence=1.0)], 0.4) == (
        P,
        "conflict",
    )
    assert pivot.apply(P, 0.1, (161, 145), [dict(index=0, ends=[0.6, 0], evidence=1.0)], 0.4) == (
        P,
        "geometry",
    )


def test_motion_estimator_rejects_outlier():
    n = np.repeat(e.spans(P)[2], 4, axis=0)
    xy = np.array([-0.9, 0.5])
    d = n @ xy
    d[3] += 2
    np.testing.assert_allclose(camera.regress(n, d, np.ones(len(n))), xy, atol=0.06)
