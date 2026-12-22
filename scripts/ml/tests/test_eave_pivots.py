"""Eave endpoint and return tests. No reference files or model weights needed."""

import numpy as np
import pytest
from scripts.ml import eave_chains as chain
from scripts.ml.eave_pivots import features
from scripts.ml.training.predict_eave_pivots import choose
from scripts.ml.training.samples_eave_pivots import damaged
from scripts.ml.training.select_eave_pivots import label
from shapely import Polygon, box

FRAME = np.zeros((180, 180, 4), np.float32)


class Constant:
    def predict(self, x):
        return np.full(len(x), 0.5)


def drafts(p):
    return chain.generate(p, FRAME, 0.1, Constant())


def test_side_evidence_checks_both_ends_and_no_pixel_mutation():
    frame = FRAME.copy()
    frame[80:, :90, 0] = 40
    line = np.array([[[20, 80], [147, 80]], [[20, 60], [147, 60]]])
    original = frame.copy()
    x = features(frame, line, 0.1)
    assert np.allclose(original, frame)
    assert x.shape == (2, 52)
    assert x[0, 3] > x[0, 2] and x[0, 0] > x[1, 0]


def test_fixed_anchors_allow_nonparallel_eave(monkeypatch):
    def photo(frame, lines, g, net):
        offset = abs(lines[:, 0, 1] - 30) + abs(lines[:, 1, 1] - 42)
        return np.exp(-offset)

    monkeypatch.setattr(chain, "scores", photo)
    p = Polygon([(35, 30), (130, 30), (130, 140), (35, 140)])
    v, t, n, d = chain.spans(p)
    proposals = list(chain.pivots(v, t, n, d, 0.1, FRAME, None))
    pivot = next(z for z in proposals if z[1] == 3)
    assert abs(pivot[-1][0, 1] - pivot[-1][1, 1]) > 7


@pytest.mark.parametrize(
    "p",
    [
        Polygon([(25, 25), (128, 25), (140, 40), (140, 142), (25, 142)]),
        Polygon([(25, 25), (80, 43), (140, 25), (140, 142), (25, 142)]),
    ],
)
def test_remove_bevel_or_dent(p):
    target = box(25, 25, 140, 142)
    assert min(o.poly.hausdorff_distance(target) for o in drafts(p)) < 0.01


def test_insert_corner_on_chamfer_and_keep_hole():
    p = Polygon(
        [(25, 25), (105, 25), (140, 44), (140, 142), (25, 142)],
        [list(box(55, 65, 65, 75).exterior.coords)],
    )
    proposals = drafts(p)
    assert any(len(z.poly.exterior.coords) > len(p.exterior.coords) for z in proposals)
    assert all(
        z.poly.is_valid
        and len(z.poly.interiors) == 1
        and Polygon(z.poly.interiors[0]).equals(box(55, 65, 65, 75))
        for z in proposals
    )


def test_deterministic_damage_and_intact_baseline():
    p = box(20, 20, 142, 142)
    a = list(damaged(p, 0.1, "key"))
    b = list(damaged(p, 0.1, "key"))
    assert a == b and a[0] == ("intact", p)
    assert {"tilt", "pair", "shift", "extra", "cut", "step"}.issubset({k for k, q in a})
    assert all(q.is_valid for k, q in a)


def test_shift_is_negative_even_if_reducing_gap():
    o = {"y": dict(iou=1, gap=0, falseAdd=False, falseCut=False, net=2, loss=0)}
    r = dict(mode="shift", base=dict(iou=0.8, gap=1.0))
    assert label(r, o) == [0, 0, 1, -1]


def test_blocked_top_does_not_fall_through_to_runner_up():
    rows = dict(
        offers=[
            dict(kind="meet", score=0.99, simple=0.9, block="neighbour", x={"delta": -1}),
            dict(kind="joint", score=0.9, simple=0.8, block="", x={"delta": 0}),
        ]
    )
    rules = dict(
        thresholds=dict(remove=0.6, hinge=0.6), validation={"simple": {"rule": {"threshold": 0.25}}}
    )
    picks, reason = choose(rows, rules)
    assert reason == "neighbour" and picks["final"] is None
    rows["offers"][0]["block"] = ""
    assert choose(rows, rules)[0]["final"] == 0
    assert choose({"offers": []}, rules)[0]["final"] is None


def test_deep_recess_is_not_filled_by_a_single_shortcut():
    p = Polygon([(25, 25), (80, 55), (140, 25), (140, 142), (25, 142)])
    assert not any(o.poly.equals(box(25, 25, 140, 142)) for o in drafts(p))


def test_two_measured_flanks_and_a_poor_return():
    from scripts.ml.training.returns_eave_pivots import measured, protect

    patch = dict(kind="meet", x=dict(delta=0, pins=1.2, gain10=-1.0, old13=0))
    assert measured(patch)
    patch["x"]["pins"] = 0.3
    assert not measured(patch)
    patch["kind"] = "return"
    patch["x"].update(old13=1, delta=1)
    assert protect(patch)


def test_require_better_evidence_at_the_weaker_end():
    from scripts.ml.training.joint_eave_pivots import supported

    x = dict(gain3=0.2, gain6=-0.02, gain8=-0.18, gain11=-0.3, new11=0.04, old11=0.34)
    row = dict(offers=[dict(x=x, score=0.80)])
    assert supported(row) is None
    x["gain6"] = 0.11
    assert supported(row) == 0
    x["gain8"] = 0.04
    assert supported(row) is None
