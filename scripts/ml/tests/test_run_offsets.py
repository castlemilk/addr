"""Regressions for connected sides, view registration and contact protection."""

from itertools import product

import numpy as np
import pytest
from scripts.ml.run_offsets import Ring, image_data, solve_cycle
from scripts.ml.training import witness_run_offsets as witness
from scripts.ml.training.offer_run_offsets import safety
from scripts.ml.training.predict_run_offsets import resolve
from scripts.ml.training.separate_run_offsets import outcome
from shapely import Polygon, box
from shapely.affinity import translate

STEP = Polygon([(0, 0), (60, 0), (60, 20), (100, 20), (100, 90), (0, 90)])


@pytest.mark.parametrize("p", [box(3, 6, 50, 40), STEP, STEP.reverse()])
def test_joint_translation(p):
    r = Ring.make(p, 0.1)
    delta = np.array([0.14, -0.57])
    q = r.move(r.n @ delta)
    assert q.hausdorff_distance(translate(p, *(delta / r.g))) < 1e-8


def test_local_flat_bend_locked():
    p = Polygon([(0, 0), (50, 0), (100, 0), (100, 90), (0, 90)])
    r = Ring.make(p, 0.1)
    assert not r.eligible
    assert r.move([0.3, 0, 0, 0, 0], local=True) is None
    assert r.move([0, 0, 0, 0.3, 0], local=True).equals(box(0, 0, 100, 93))
    assert r.move([0, 0, 0, float("nan"), 0], local=True) is None


def test_cyclic_optimum_includes_first_corner():
    rng = np.random.default_rng(1881)
    for _ in range(10):
        unary = rng.normal(size=(5, 3))
        pairs = rng.normal(size=(5, 3, 3))

        def score(s, unary=unary, pairs=pairs):
            return sum(unary[i, k] + pairs[i, s[i - 1], k] for i, k in enumerate(s))

        assert tuple(solve_cycle(unary, pairs)) == max(product(range(3), repeat=5), key=score)


def test_refuse_invalid_images_and_scales():
    with pytest.raises(ValueError):
        image_data(np.zeros((20, 20, 4), dtype=np.uint8))
    with pytest.raises(ValueError):
        Ring.make(STEP, 0)


def test_supported_step():
    d = np.array([0.7, 0, 0, 0, 0, 0])
    assert not witness.support(STEP, 0.1, d, d, d)
    a = d.copy()
    a[1] = 0.89
    assert witness.support(STEP, 0.1, d, a, d) == "conflicting return"
    a = d.copy()
    a[0] = 0.3
    assert witness.support(STEP, 0.1, d, a, d) == "different eaves"
    assert (
        witness.support(box(0, 0, 90, 80), 0.1, d[:4], d[:4], d[:4]) == "missing parallel support"
    )


def test_neighbour_and_courtyard():
    p = box(0, 0, 80, 80)
    q = box(0, 0, 85, 80)
    assert safety(p, q, 0.1, [box(86, 0, 200, 90)]) == "neighbour"
    assert not safety(p, q, 0.1, [box(88, 0, 201, 90)])
    assert safety(p - box(10, 10, 30, 30), q, 0.1, []) == "opening"


def test_both_moving_roofs_stop():
    def data(a, b):
        return [list(box(a, 0, b, 80).exterior.coords), []]

    rows = {
        k: dict(start=data(0, 80), peers=[(peer, dx, 0)], source=k, g=0.1)
        for k, peer, dx in [("a", "b", 90), ("b", "a", -90)]
    }
    out = {
        "a": dict(picks={"final": 0}, final=data(0, 85)),
        "b": dict(picks={"final": 1}, final=data(-4, 80)),
    }
    resolve(rows, out)
    for k, z in out.items():
        assert z["picks"]["final"] is None
        assert z["final"] == rows[k]["start"]
        assert z["reason"] == "competing changes"


def test_do_not_reward_registration_as_map_correction():
    row = dict(mode="shift", base={"gap": 0.99, "iou": 0.8})
    option = {"target": dict(gap=0.12, iou=0.99, falseAdd=False, falseCut=False)}
    assert outcome(row, option, "map") == [0, 0, -1, 1]
    assert outcome(row, option, "photo")[:2] == [1, 1]


def test_angle_bound_is_invariant_to_index_and_winding():
    from scripts.ml.training.audit_run_offsets import bound

    p = box(0, 0, 50, 50)
    y = Polygon([(50, 0), (50, 50), (0, 50), (0, 10)])
    for q in [y, y.reverse(), Polygon([(0, 10), (50, 0), (50, 50), (0, 50)])]:
        z = bound(p, q, 0.1, [])
        assert z["reason"] == "angle"
        assert z["minParallel"] == pytest.approx(0.5)


def test_separate_edge_shortage_from_combination():
    from scripts.ml.training.audit_run_offsets import bound

    p = box(0, 0, 50, 50)
    r = Ring.make(p, 0.1)
    y = translate(p, 6, 7)
    x = r.n @ np.array([0.6, 0])
    v = r.n @ np.array([0, 0.7])
    assert bound(p, y, 0.1, [x])["reason"] == "positions"
    assert bound(p, y, 0.1, [x, v])["reason"] == "combination"
    assert bound(p, y, 0.1, [x + v])["reason"] == "inconclusive"
    assert bound(p, STEP, 0.1, [])["reason"] == "count"
