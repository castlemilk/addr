"""Straight eaves should remove noise without losing genuine turns, curved fabric or voids."""

import cv2
import numpy as np
import pytest
from scripts.ml import roof_straight_runs as m
from shapely import Polygon, box


def test_exact_reentrant_cell_boundaries():
    bits = np.zeros((32, 32), bool)
    bits[3:26, 2:27] = True
    bits[:16, 12:19] = False
    bits[29:, 1] = True
    p = m.cells(bits)
    assert m.count(p) == 8 and p.area == bits.sum() - 3
    assert np.isclose(m.regular(p), 1)
    assert m.cells(np.zeros_like(bits)) is None


def test_tiny_teeth_are_not_hips():
    p = box(1, 0, 20, 20) - box(5, 15, 10, 21) - box(12, 19.8, 13, 21)
    q = m.remove_pairs(p, 0.3, 0.1)
    assert q.equals(box(1, 0, 20, 20) - box(5, 15, 10, 21))
    assert m.count(q) == 8


def test_no_arbitrary_closing_vertex_or_loss_of_real_return():
    p = Polygon([(0, 0), (12, 0), (19, 0), (19, 2), (16, 2), (16, 12), (0, 12)])
    q = m.clean(p, 0.11)
    assert m.count(q) == 6 and q.equals(p)
    assert m.clean(q, 0.11).equals(q)
    assert m.clean(q - box(2, 3, 5, 6), 0.11).interiors
    with pytest.raises(ValueError):
        m.clean(p, 0)


def test_shared_opening_only():
    full = box(0, 0, 25, 16)
    upper = full - box(3, -1, 8, 5)
    assert m.shared_bays(full, upper, upper, 0.3).equals(upper)
    assert m.shared_bays(full, upper, full, 0.3).equals(full)
    assert m.shared_bays(full, upper, full - box(9, -2, 15, 5), 0.3).equals(full)


def test_supported_eave_not_broken_by_small_offset():
    base = box(0, 0, 22, 25)
    p = base - box(20, 19, 25, 27)
    assert m.supported_runs(p, base, 0.2).equals(base)
    assert m.supported_runs(p, p, 0.2).equals(p)


def test_rotated_roof_has_one_axis_pair():
    a = cv2.getRotationMatrix2D((24, 24), 33.2, 1.2)
    q = m.warp(box(5, 4, 10, 13), a)
    unit, r, inv = m.bounds(q, 0.2, cv2.invertAffineTransform(a))
    assert np.isclose(m.regular(q), 1.0)
    assert np.isclose(unit, 0.24)
    assert (q ^ m.warp(r, inv)).area < 1.0e-6


def test_visible_half_locates_rectangle():
    p = box(24, 38, 100, 92)
    gy = np.zeros((144, 144))
    gx = gy.copy()
    gy[[38, 92], 24:110] = 1
    gx[38:92, 24] = 1
    gx[38:66, 110] = 0.95
    q, score = m.rectangle(p, (gy, gx), p, 0.15)
    assert q.equals(box(24, 38, 110, 92)) and score > 0.3
    assert m.rectangle(p, (0 * gy, 0 * gx), p, 0.15)[1] == 0


def test_real_hole_and_level_containment():
    p = box(22, 24, 116, 119) - box(50, 51, 60, 62)
    d = dict(
        image=np.full((144, 144, 3), 100, dtype="uint8"),
        matrix=np.eye(2, 3),
        prior=np.zeros((144, 144), dtype="uint8"),
        field=np.zeros((144, 144, 10)),
    )
    d["field"][20:127, 20:122, :2] = 1.0
    full, upper = m.surfaces(p, 0.16, d, 48)
    assert full.equals(p) and full.covers(upper)


def test_bright_cover_rejects_two_equal_candidates():
    rgb = np.zeros((144, 144, 3), dtype="uint8")
    rgb[18:126, 40:63] = 230
    p = box(46, 21, 85, 118)
    q = m.light_cover(rgb, p, m.fit.gradients(rgb), 0.08)
    assert q is not None and q.bounds[2] < 66
    rgb[18:126, 68:91] = 230
    assert m.light_cover(rgb, p, m.fit.gradients(rgb), 0.08) is None
