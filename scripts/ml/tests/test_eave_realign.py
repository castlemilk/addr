"""Patch and registration protections independent of downloads or saved marks."""

import numpy as np
import pytest
from scripts.ml import roof_eave_actions as select
from scripts.ml import roof_eave_realign as edge
from scripts.ml import roof_surface_repair as surfaces
from scripts.ml.training import locate_eave_realign as blind
from scripts.ml.training import protect_eave_realign as corners
from shapely import Polygon, box
from shapely.affinity import translate


def test_projection_changes_only_one_side():
    p = box(0, 0, 32, 40)
    q = edge.move(p, 0.1, 0, -0.7)
    assert q.equals(box(0, 0, 25, 40))
    assert abs(q.area - p.area + 280) < 1e-6
    assert edge.move(p, 0.1, 0, -3.2) is None


def test_neighbour_and_capture_limit():
    p = box(0, 0, 10, 10)
    q = translate(p, 1, 0)
    assert select.blocked(p, q, [box(10, 0, 12, 12)], None)
    assert select.blocked(p, q, [], p)
    assert not select.blocked(p, box(1, 0, 10, 10), [], p)


def test_no_implied_lower_roof_on_blank_evidence():
    p = box(15, 15, 45, 40)
    f = np.zeros((64, 64, 4), dtype="f")
    mat = np.eye(2, 3)
    assert surfaces.propose(p, 0.1, f, mat)[:3] == (p, p, 0.0)
    a, b = surfaces.split(p, 0.1, f, mat)
    assert a.equals(p) and b.is_empty
    with pytest.raises(ValueError):
        surfaces.propose(p, 0.0, f, mat)


def test_levels_preserve_recess_and_courtyard():
    p = Polygon(
        [(10, 10), (50, 10), (50, 31), (39, 31), (39, 45), (10, 45)],
        holes=[box(21, 21, 26, 26).exterior.coords],
    )
    a, b = surfaces.partition(p, box(0, 0, 38, 50))
    assert not b.is_empty and not (a & b).area and (a | b).equals(p)
    assert not (a | b).covers(box(41, 32, 44, 34))
    assert a.interiors


def test_center_cue_cannot_leak_an_elbow():
    rgb = np.full((60, 60, 3), 128, dtype="uint8")
    p = box(9, 7, 41, 46)
    a, m = blind.centre_inputs(p, rgb)
    b, z = blind.centre_inputs(p - box(30, 25, 45, 55), rgb)
    assert np.array_equal(a, b) and np.array_equal(m, z)


def test_whole_shift_moves_the_evidence_only():
    p = box(12, 13, 48, 47)
    f = np.zeros((64, 64, 4), dtype="f")
    f[15:50, 15:52, 0] = 1
    shifted, delta, gain = blind.agreement(p, 0.125, f, np.eye(2, 3))
    assert np.allclose(delta, [3, 2]) and gain > 0
    assert shifted[13, 12, 0] == 1 and f[13, 12, 0] == 0


def test_corner_loss_can_hide_in_large_cut():
    p = box(0, 0, 20, 10)
    y = box(0, 0, 16, 10)
    q = box(0, 0, 15.6, 10)
    assert (p - q).intersection(y).area < 0.35 * (p - q).area
    assert corners.loss(p, q, y, 1.0)["lost"] == 2
    protected = corners.protect(p, q, 1.0, 0.375)
    assert corners.loss(p, protected, y, 1.0)["lost"] == 0
    assert protected.covered_by(p) and protected.area > q.area


def test_bad_input_or_proposed_notch_cannot_erase_corner():
    p = box(0, 0, 40, 40)
    assert corners.protect(p, p - box(21, 23, 50, 50), 0.1, 0.1).equals(p)
    with pytest.raises(ValueError):
        corners.protect(p, p, 0.2, -0.1)
    with pytest.raises(ValueError):
        edge.scan(p, np.zeros((20, 20, 3)), -1, None)


def test_three_proven_sides_limit_an_angled_cut():
    from scripts.ml.training.square_eave_realign import complete

    p = box(0, 0, 40, 50)
    q = Polygon([(0, 0), (40, 0), (40, 44), (0, 39)])
    r = complete(p, q)
    assert r.equals(box(0, 0, 40, 44)) and r.covers(q) and p.covers(r)
    step = box(30, 30, 50, 60)
    assert complete(p - step, q - step).equals(q - step)
    slope = Polygon([(0, 0), (40, 0), (46, 50), (0, 50)])
    assert complete(slope, q).equals(q)
