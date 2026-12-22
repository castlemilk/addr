"""Regression cases for local repairs. No weights or held-out labels required."""

import numpy as np
from scripts.ml import level_contours as geom
from scripts.ml.training import (
    corners_level_contours as corners,
)
from scripts.ml.training import (
    data_level_contours as data,
)
from scripts.ml.training import (
    edges_level_contours as edges,
)
from scripts.ml.training import (
    predict_level_contours as pred,
)
from scripts.ml.training import (
    train_level_contours as train,
)
from shapely import Polygon, box


def blank():
    return {f"{k}{i}": [] for k in ("p", "s") for i in range(3)}


def test_irregular_corner_preserves_courtyard():
    base = box(20, 20, 160, 110).difference(box(40, 40, 65, 63))
    p = base.difference(Polygon([(140, 20), (142, 31), (150, 32), (156, 38), (160, 40), (160, 20)]))
    opts = list(geom.offers(p, 0.1, blank(), (180, 160)))
    assert any(opt.shape.equals(base) for opt in opts)
    assert all(len(q.shape.interiors) == 1 and q.shape.covers(p) for q in opts)


def test_straight_eave_preserves_opposite_side():
    y = box(15, 10, 140, 110)
    p = y.difference(box(40, 4, 80, 25))
    assert any(
        q.shape.equals(y) and q.kind == "eave" for q in geom.offers(p, 0.1, blank(), (160, 160))
    )


def test_detached_mask_does_not_create_a_canopy():
    p = box(10, 10, 100, 100)
    heat = np.zeros((200, 200), dtype=np.uint8)
    heat[120:160, 20:80] = 255
    assert not list(geom.adjacent(p, 0.1, dict(blank(), p0=[heat], s0=[0.95])))
    heat[100:120, 20:80] = 255
    assert list(geom.adjacent(p, 0.1, dict(blank(), p0=[heat], s0=[0.95])))


def test_move_stops_at_return():
    p = box(12, 12, 112, 112)
    assert edges.move(p, 0.1, 0, -9.9) is None
    assert abs(edges.move(p, 0.1, 0, 0.9).area - 10900) < 1e-7


def test_target_cannot_override_scene_block():
    a = [dict(score=0.98, head="grow", reason="mapped building contact")]
    assert pred.decide(a, {"grow": 0.86}) == (0, None)
    assert pred.decide([], {"grow": 0.86}) == (None, None)
    x = np.ones(117)
    assert train.veto("grow", x) == "other building"


def test_high_match_does_not_certify_real_step():
    f = [4, 0.99, 1.0, 1.0, 0.05, 0.98, 0.06, -0.02, 0.91, 0.99, 0.87]
    assert not corners.eligible(f)
    f[1] = 0.78
    assert corners.eligible(f)
    f[-3] = 0.06
    assert not corners.eligible(f)


def test_clipped_variants_inside_original_and_no_label_in_record():
    p = box(50, 60, 190, 215)
    cuts = list(data.cuts(p, 0.1))
    assert len(cuts) == 3
    assert all(p.covers(q) and q.area < p.area for _, q in cuts)
    assert all(
        any(z.shape.equals(p) for z in geom.offers(q, 0.1, blank(), (250, 250))) for _, q in cuts
    )
