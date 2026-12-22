import sys

import numpy as np
import torch
from scripts.ml import eave_pairs as e
from scripts.ml.landmark_eaves import Fusion
from shapely import box

limit = sys.getrecursionlimit()
try:
    sys.setrecursionlimit(max(limit, 4096))
    from scripts.ml.training import predict_landmark_eaves as pred
    from scripts.ml.training.pack_landmark_eaves import split
    from scripts.ml.training.register_landmark_eaves import estimate
finally:
    sys.setrecursionlimit(limit)


def test_alignment_needs_separate_spots():
    def patch(i):
        return dict(xy=[i * 40, i * 20], shift=[4, -3])

    rows = [patch(i) for i in range(9)]
    assert estimate(rows[:3], 0.1)["state"] == "too few landmarks"
    q = estimate(rows, 0.1)
    np.testing.assert_allclose(q["metres"], [0.4, -0.3])
    assert not set(q["fit"]) & set(q["test"])
    for i in q["test"]:
        rows[i]["shift"] = [14, 8]
    assert estimate(rows, 0.1)["state"] == "conflict"
    assert estimate([patch(2)] * 12, 0.1)["state"] == "conflict"


def test_siblings_only():
    def obs(x, a):
        return (dict(motion=[a, 0], support=0.95), box(x, 0, x + 20, 20))

    rows = {"a": obs(0, 0.5), "copy": obs(1, 0.1), "b": obs(40, 0.7), "c": obs(80, 0.6)}
    catalog = {k: dict(base="other" if k == "c" else "common") for k in rows}
    xy, keys = pred.vote("a", rows, catalog)
    assert keys == ["b"]
    np.testing.assert_allclose(xy, [0.58, 0])
    rows["b"] = obs(40, -0.9)
    assert pred.vote("a", rows, catalog) == ([0.5, 0], [])
    rows["a"] = (None, rows["a"][1])
    assert pred.vote("a", rows, catalog) == ([0.0, 0.0], [])


def test_only_fusion_changes():
    a, b = e.PairNet(False), e.PairNet()
    net = Fusion(a, b)
    y = net(torch.randn(2, 42, e.N, 65))
    assert y.shape == (2, 49, 49)
    y.sum().backward()
    assert all(w.grad is None for w in (*a.parameters(), *b.parameters()))
    assert all(w.grad is not None and torch.isfinite(w.grad).all() for w in net.head.parameters())


def test_agreeing_straight_sides():
    p = box(40, 40, 160, 140)

    def heads(v):
        return np.array(
            [-((pred.s.A - z) ** 2 + (pred.s.B - z) ** 2) / 0.004 for z in [v, 0, 0, 0]]
        )

    scores = dict(colour=heads(0.4), joint=heads(0.4), fusion=heads(0.4))
    opts = pred.repair(p, 0.1, scores, [0, 0])
    q, state = pred.move(p, 0.1, (200, 200), opts, 0.95)
    assert state == "fitted" and q.area > p.area and q.is_valid
    assert pred.move(p, 0.1, (200, 200), opts, 1.01)[0].equals(p)
    scores["colour"] = heads(-0.4)
    assert not pred.repair(p, 0.1, scores, [0, 0])


def test_nonoverlap_in_world_pixels():
    a = (0, 0, 50, 50)
    assert not split(a, (50, 0, 70, 50))
    assert split(a, (49, 49, 70, 70))
