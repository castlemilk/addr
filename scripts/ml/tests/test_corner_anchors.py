"""Geometric properties for paired straight eaves, translated evidence and competing covers."""

import numpy as np
import pytest
from scripts.ml import roof_corner_anchors as loc
from scripts.ml import roof_eave_graph as graph
from scripts.ml.training import isolate_corner_anchors as split
from scripts.ml.training import nodes_corner_anchors as nodes
from scripts.ml.training import peak_corner_anchors as peak
from shapely import Point, Polygon, box
from shapely.affinity import rotate


def patio(w=2, d=0.9):
    return Polygon([(0, 0), (4, 0), (4, -d), (4 + w, -d), (4 + w, 0), (11, 0), (11, 9), (0, 9)])


@pytest.mark.parametrize("angle", [0, 31, 85, 177])
def test_straight_parallel_eave_and_actual_corners(angle):
    p = rotate(patio(), angle, origin=(0, 0))
    a, t, n, length = loc.spans(p)
    q = loc.adjust(a, 2, 0.5, n, t, 1)
    b, u, *_ = loc.spans(q)
    assert np.allclose(t, u)
    assert np.allclose(a[[0, 1, 4, 5, 6, 7]], b[[0, 1, 4, 5, 6, 7]])
    assert q.area - p.area == pytest.approx(0.5 * length[2])
    assert loc.adjust(a, 2, -1, n, t, 1) is None


@pytest.mark.parametrize("angle", [0, 32, 113])
def test_pair_moves_both_returns_to_keep_tip_locations(angle):
    before = rotate(patio(2, 1.8), angle, origin=(0, 0))
    draft = rotate(patio(2.8, 0.9), angle, origin=(0, 0))
    q, links, used = split.choose(before, draft, 1, [dict(i=2, distance=0.9)])
    assert len(links) == 2 and used == [2]
    assert (q ^ before).area < 1e-6
    v = loc.spans(q)[0]
    assert np.allclose(abs(nodes.angle(v)), 90)
    assert len(v) == 8


def test_a_point_on_the_line_is_not_a_turn():
    p = patio()
    x = np.array([5, -0.9])
    assert Point(x).distance(p.boundary) == 0
    a = loc.spans(p)[0]
    assert np.min(np.linalg.norm(a - x, axis=1)) == pytest.approx(1)


def test_uncertain_step_hole_is_not_replaced():
    p = Polygon(patio().exterior, [box(1, 1, 2, 3).exterior])
    assert not graph.moves(p, 1, np.empty((8, 73)))
    q, pins, _ = split.choose(p, patio(), 1, [dict(i=2, distance=0.8)])
    assert q.equals(p) and pins == []


def test_offset_does_not_use_the_edge_it_is_rating():
    p = patio()
    a, t, n, length = loc.spans(p)
    truth = np.array([0.9, -0.7])
    s = np.exp(-(((loc.DELTA[None, :] - (n @ truth)[:, None]) / 0.35) ** 2))
    reference = peak.support(s, n, length)[2][0]
    s[2] = np.roll(s[2], 15)
    assert np.linalg.norm(graph.support(s, n, length)[2][0] - truth) > 0.16
    shift, quality, ok = peak.support(s, n, length)[2]
    assert np.allclose(reference, shift)
    assert ok and quality > 0.5 and np.linalg.norm(shift - truth) < 0.16
    assert graph.moves(p, 1, s * 0) == []


def test_global_translation_is_not_mistaken_for_one_bad_step():
    p = patio(d=2)
    n = loc.spans(p)[2]
    s = np.exp(-(((loc.DELTA[None, :] - (n @ np.array([0.6, -0.5]))[:, None]) / 0.34) ** 2))
    assert not graph.moves(p, 1, s)


def test_instance_selection_keeps_neighbour_out_of_own_mask():
    image = np.zeros((42, 42, 3), "u1")
    blank = np.zeros((2, 42, 42), "u1")
    raw = {
        **{f"p{i}": blank.copy() for i in range(3)},
        **{f"s{i}": np.array([0.99, 0.92]) for i in range(3)},
    }
    raw["p0"][0, 1:21, 23:39] = 255
    raw["p0"][1, 2:22, 1:18] = 255
    raw["p1"][0, 22:27, 5:12] = 255
    raw["p2"][0, 15:19, 6:10] = 255
    p = box(1, 2, 17, 21)
    e = loc.evidence(image, p, raw)
    assert e.match > 0.90 and e.roof[9, 9] == 1 and e.roof[9, 27] == 0
    assert e.signals[9, 27, 4] == 1 and e.signals[24, 7, 5] > 0.95 and e.signals[17, 7, 6] > 0.95
    assert loc.evidence(image, p, None).match == 0
    with pytest.raises(ValueError, match="frame"):
        loc.evidence(image[:-1], p, raw)


def test_scope_diagnostic_distinguishes_shift_from_changed_dimensions():
    from scripts.ml.training.scope_corner_anchors import lower_bound
    from shapely.affinity import translate

    p = patio()
    assert lower_bound(p, translate(p, 23.1, -5.71), 0.19) < 1e-8
    assert lower_bound(box(0, 0, 10, 12), box(5, 9, 17, 21), 1) == pytest.approx(1.0)
    assert box(0, 0, 10, 12).hausdorff_distance(box(-1, -1, 11, 13)) == pytest.approx(np.sqrt(2))


def test_missing_recess_cannot_be_certified_by_convex_bound():
    from scripts.ml.training.scope_corner_anchors import lower_bound

    p = patio()
    assert lower_bound(p, p.convex_hull, 1) < 1e-8
    assert p.hausdorff_distance(p.convex_hull) > 0.35


def test_cycle_finds_exact_global_best_with_seam_at_first_corner():
    from itertools import product

    from scripts.ml.training import cycle_corner_anchors as c

    cost = np.random.default_rng(329).normal(size=(6, 3, 3))
    cost[0, 1, 2] += 4

    def score(s):
        return sum(cost[i, s[i - 1], s[i]] for i in range(len(s)))

    states, total = c.optimise(cost)
    assert total == pytest.approx(max(map(score, product(range(3), repeat=6))))
    assert score(states) == pytest.approx(total)
    assert c.optimise(np.roll(cost, 3, axis=0))[1] == pytest.approx(total)


def test_neighbouring_intersections_share_the_same_line():
    from scripts.ml.training import cycle_corner_anchors as c

    p = rotate(patio(d=2), 19, origin=(0, 0))
    grid, t, n, _ = c.intersections(p, 1.0)
    z = np.array([6, 7, 8, 7, 5, 6, 7, 6])
    v = grid[np.arange(len(z)), np.roll(z, 1), z]
    assert np.allclose(((np.roll(v, -1, axis=0) - v) * n).sum(1), 0.0)
    assert np.allclose(((v - loc.spans(p)[0]) * n).sum(1), c.SHIFTS[z])
    assert c.intersections(Polygon([(0, 0), (1, 1), (0, 3)]), 1.0) is None


def test_blank_scene_gets_finite_corner_features_and_no_displacement():
    from scripts.ml.training import cycle_corner_anchors as c

    p = patio()
    e = loc.evidence(np.zeros((42, 42, 3), "u1"), p, None)
    z = c.rays(e, c.intersections(p, 1.0), 1.0)
    assert np.isfinite(z).all() and set(z[..., -1].ravel()) == {-1.0, 1.0}

    class Constant:
        def predict_proba(self, x):
            return np.full((len(x), 2), 0.5)

    q, value, log = c.fit_polygon(e, p, 1.0, Constant(), Constant())
    assert q.equals(p) and value == 0 and log["moves"] == 0
