"""Regression cases for recovering obscured eaves without growing across real returns."""

from types import SimpleNamespace

import numpy as np
import pytest
from scripts.ml import eave_intersections as geometry
from scripts.ml.training import canopy_eave_intersections as canopy
from scripts.ml.training import predict_eave_intersections as infer
from scripts.ml.training import rank_eave_intersections as rank
from scripts.ml.training import verify_eave_intersections as check
from scripts.ml.training.judge_whole_eaves import measure
from shapely import Polygon, box


def dump(p):
    return [list(p.exterior.coords), [list(r.coords) for r in p.interiors]]


def damaged():
    return Polygon(
        [(10, 10), (150, 10), (148, 38), (136, 42), (126, 66), (103, 78), (10, 78)],
        [box(30, 30, 40, 40).exterior.coords],
    )


def test_long_axis_anchors_far_corner_and_keeps_internal_opening():
    p = damaged()
    patches = {r.kind: r for r in geometry.paths(p, 0.1) if len(r.chain) == 4}
    q = patches["square"].q
    y = box(10, 10, 150, 78) - box(30, 30, 40, 40)
    assert q.equals(y)
    assert not q.intersects(box(32, 32, 38, 38))
    assert measure(p, q, y, 0.1)["maxM"] == 0
    assert measure(p, patches["rays"].q, y, 0.1)["maxM"] > 0.35
    assert check.stability(p, q, 0.1, patches["square"].f) == ""


def test_real_step_and_unbroken_edge():
    p = Polygon([(0, 0), (100, 0), (100, 60), (80, 60), (80, 80), (0, 80)])
    candidates = list(geometry.paths(p, 0.1))
    assert candidates
    assert all(rank.evidence(x.f) == "formed setback" for x in candidates)
    assert not list(geometry.paths(box(0, 0, 50, 70), 0.1))


def test_straight_interruption():
    p = Polygon([(0, 0), (90, 0), (90, 70), (70, 70), (58, 54), (43, 59), (30, 70), (0, 70)])
    assert any(x.kind == "bridge" and x.q.equals(box(0, 0, 90, 70)) for x in geometry.paths(p, 0.1))


def test_one_vertex_or_no_material_change_cannot_trigger_a_repair():
    q = box(0, 0, 100, 100)
    p = Polygon([(0, 0), (100, 0), (100, 100), (64, 100), (50, 65), (30, 100), (0, 100)])
    assert check.stability(p, q, 0.1, {}) == "single vertex"
    assert check.stability(q, q, 0.1, {}) == "within uncertainty band"
    assert (
        check.stability(damaged(), box(10, 10, 150, 78), 0.1, {"fitError": 0.6}) == "unstable fit"
    )


def test_neighbour_translation_clearance_and_uninformative_scores():
    p = damaged()
    a = next(x for x in geometry.paths(p, 0.1) if x.kind == "square" and len(x.chain) == 4)
    f = dict(a.f, rival=0, cover=0, background=0, roof=1, support=0.8, tree=0)
    record = dict(id="a", start=dump(p), g=0.1, opts=[dict(f=f, kind=a.kind, shape=dump(a.q))])
    blocks = {"a": {"bounds": [50, 60]}, "b": {"bounds": [201, 115]}}
    other = box(0, 0, 45, 30)
    (peer,) = list(infer.adjacent(record, {"a": p, "b": other}, blocks))
    assert peer[:3] == ("b", 151, 55)
    rules = dict(photo=0, threshold=0.4)
    assert rank.select(record, [[0.95, 0.95]], rules)[0]["after"] == 0
    assert rank.select(record, [[0.2, 0.99]], rules)[0]["after"] is None
    denied, details = rank.select(record, [[0.95, 0.95]], rules, [peer[3]])
    assert denied["after"] is None and details[0]["reason"] == "neighbour"
    with pytest.raises(ValueError):
        rank.select(record, [], rules)


def test_competing_new_edges_keep_both_originals():
    def answer(before, after, name, dx):
        return dict(
            drawings=dict(before=dump(before), after=dump(after)),
            peers=[(name, dx, 0)],
            g=0.1,
            picks=dict(after=0),
            why=[dict(reason="")],
        )

    pair = {
        "a": answer(box(0, 0, 10, 20), box(0, 0, 19, 20), "b", 20),
        "b": answer(box(10, 0, 30, 20), box(0, 0, 30, 20), "a", -20),
    }
    infer.concurrent(pair)
    for d in pair.values():
        assert d["drawings"]["before"] == d["drawings"]["after"]
        assert d["picks"]["after"] is None
        assert d["why"][0]["reason"] == "competing changes"


@pytest.mark.parametrize("signal, expected", [(0, None), (0.9, 2)])
def test_green_is_not_a_tree(signal, expected):
    data = np.zeros((100, 180, 7), dtype="f")
    data[:, :, 6] = 1
    data[:, :, 3] = signal
    scene = SimpleNamespace(field=lambda p: (data, 1))
    p = damaged()
    q = next(x.q for x in geometry.paths(p, 0.1) if x.kind == "square" and len(x.chain) == 4)
    stats = canopy.coverage(scene, p, q, 0.1)
    assert stats["green"] == stats["combined"] == 1 and stats["samples"] > 50
    attrs = dict(oldcontrast=1, newcontrast=0.5, oldfall=0.4, newfall=0.4)
    result = dict(i=2, reason="", visible=1)
    assert canopy.route(attrs, result, stats, 0.4)[0] == expected
    assert canopy.route(attrs, dict(result, reason="neighbour"), stats, 0.4) == (None, "neighbour")
    assert canopy.coverage(scene, p, p, 0.1)["samples"] == 0


def test_visible_contrast_still_needs_surface_support():
    attrs = dict(oldcontrast=2, newcontrast=3, oldfall=0.4, newfall=0.6)
    stats = dict(tree=0.49)
    for score, expected in [(0.1, None), (0.5, 0)]:
        result = dict(i=0, reason="", visible=score)
        assert canopy.route(attrs, result, stats, 0.4)[0] == expected
    assert (
        check.choose(
            {
                "initial": 0,
                "checks": [
                    dict(reason="", hidden=False, visible=0.2),
                    dict(reason="", hidden=True, visible=1),
                ],
            },
            0.4,
        )[0]
        is None
    )


def test_invalid_geometry_cannot_pass_judging():
    with pytest.raises(ValueError, match="Bad geometry"):
        measure(damaged(), Polygon(), damaged(), 0.1)


def test_two_sided_errors_need_more_than_filling_a_corner():
    from scripts.ml.training.report_eave_intersections import diagnosis

    truth = box(10, 10, 40, 40)
    assert diagnosis(box(0, 10, 30, 40), truth, 0.1)["move"] == "both"
    assert diagnosis(box(10, 10, 30, 40), truth, 0.1)["move"] == "outward"
    assert diagnosis(box(10, 10, 48, 40), truth, 0.1)["move"] == "inward"
    assert diagnosis(truth, truth, 0.1)["move"] == "internal"
