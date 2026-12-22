"""Protect point geometry, confidence filtering and the original valley path."""

import hashlib

import numpy as np
from scripts.ml import direct_roof_crests as model
from scripts.ml import direct_valley_inference as v8
from scripts.ml.direct_valleys import SIDE
from shapely.geometry import box


def test_point_offsets_reach_source_pixels_and_exclude_far_hole():
    n = SIDE // 2
    fields = np.zeros((19, n, n))
    fields[16, 8, 7], fields[17, 8, 7], fields[18, 8, 7] = 0.90, -0.25, 0.4
    fields[16, 20, 20] = 0.88
    chip = np.full((SIDE, SIDE, 4), 255, np.uint8)
    origin, step = np.array([30, 50]), 2.0
    outer = box(30, 50, 222, 242).difference(box(102, 122, 121, 144))
    pts = model.apex_points(fields, chip, origin, step, outer, 0.2)
    assert len(pts) == 1
    np.testing.assert_allclose(pts[0]["point"], [58, 84.6])


def test_review_selection_preserves_valleys_and_suppresses_duplicate_kinds():
    a = [[2, 3], [10, 11]]
    b = [[12, 4], [22, 4]]
    candidates = dict(
        valley=[dict(kind="valley", points=a, score=0.72)],
        ridge=[dict(kind="ridge", points=b, score=0.83)],
        hip=[dict(kind="hip", points=a, score=0.95)],
        apex=[dict(point=[22, 4], score=0.85), dict(point=[16, 4], score=0.60)],
    )
    lines, pts = model.select(candidates, dict(valley=0.62, ridge=0.725, hip=0.65, apex=0.775), 1.0)
    assert [v["kind"] for v in lines] == ["valley", "ridge"]
    assert pts == candidates["apex"][:1]


def test_registered_valley_head_and_editable_weights():
    engine, card = model.registered(model.REGISTRATION.read_bytes())
    path = model.REGISTRATION.with_name(card["trainingFile"])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == card["trainingFileSha256"]
    chip = np.random.default_rng(73).integers(0, 256, (SIDE, SIDE, 4), dtype=np.uint8)
    old = v8.fields(chip, v8.deployed()[0])
    compatible, crests = model.aligned_fields(chip, engine)
    np.testing.assert_allclose(old, compatible, rtol=1e-5, atol=1e-5)
    assert crests.shape == (19, SIDE // 2, SIDE // 2)
    assert len(card["fit"]["kernelEdits"]) == 7
