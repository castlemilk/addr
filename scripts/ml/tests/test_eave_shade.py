"""Geometry, low-light behaviour and paired checks for the offline roof trial."""

import json
from pathlib import Path

import numpy as np
import pytest
from scripts.ml.training import infer_eave_shade as infer
from scripts.ml.training import judge_eave_shade as judge
from scripts.ml.training import train_eave_shade as fit
from shapely import Polygon, box

DOC = Path(__file__).resolve().parents[3] / "docs/roof-model-loops/eave-shade"


def read(name):
    return json.loads((DOC / (name + ".json")).read_text())


def levels():
    old = {
        "status": "split",
        "proposed": list(box(30, 55, 110, 95).exterior.coords),
        "cover": list(box(30, 20, 110, 55).exterior.coords),
    }
    candidate = dict(
        base=0.95,
        weak=0.6,
        score=0.8,
        roof=0.93,
        repeat=0.49,
        route="dark",
        cover=old["cover"],
        proposed=old["proposed"],
    )
    return dict(before=old, after=candidate)


def test_aligned_section_and_crosswise_arm():
    initial = levels()
    dark = dict(route="dark review")
    ev = dict(span=1.1, depth=1.1, level=0.8, shade=0.75)
    result = infer.choose(initial, dark, ev)
    assert result["route"] == "split" and result["restored"]
    a, b = infer.archive.prior.pieces(box(30, 20, 110, 95), dict(result, status="split"))
    assert a.union(b).area == 80 * 75 and a.intersection(b).area == 0
    for k, v in [("span", 2.7), ("depth", 2.1), ("level", 0.4), ("shade", 0.12)]:
        assert infer.choose(initial, dark, {**ev, k: v}) == dark
    assert infer.choose(initial, dark, None) == dark
    assert infer.choose(initial, result, None) == result


def test_low_photographic_evidence_cannot_override_a_split():
    r = levels()
    curr = dict(r["before"], route="split")
    assert infer.choose(r, curr, dict(span=1, depth=1, level=0.1, shade=0.8)) == curr


def test_recess_with_one_sloping_transition():
    p = box(20, 20, 140, 160)
    guide = Polygon([(20, 45), (32, 37), (32, 20), (140, 20), (140, 160), (20, 160)])
    rgb = np.zeros((190, 190, 3), np.uint8)
    options = infer.restore(p, guide, rgb, 0.1)
    assert len(options) == 1
    _, q = options[0]
    assert p.difference(q).equals(box(20, 20, 32, 37))
    assert q.difference(p).is_empty
    assert not infer.restore(p, p, rgb, 0.1)
    assert not infer.restore(p, None, rgb, 0.1)


def test_two_returns_must_improve():
    z = dict(score=0.8, minimum=0.02, new=0.31, old=0.1)
    assert infer.passes(z)
    assert not infer.passes(dict(z, minimum=-0.01))
    assert not infer.passes(dict(z, new=0.12))
    assert not infer.passes(dict(z, score=0.3))


def test_withheld_draft_gets_no_credit_and_lost_roof_counts():
    p = box(10, 10, 110, 110)
    q = p.difference(box(10, 10, 25, 25))
    row = dict(
        code="sample",
        frame="local",
        before=list(p.exterior.coords),
        holes=[],
        g=0.1,
        after=list(p.exterior.coords),
        draft=list(q.exterior.coords),
        route="review",
    )
    s = judge.local(row, q)["values"]
    assert s["before"] == s["after"] and s["guide"]["iou"] == 1
    row["after"] = row.pop("draft")
    assert judge.local(row, p)["values"]["after"]["falseCut"]
    assert not judge.local(row, q)["values"]["after"]["falseCut"]
    row["after"] = list(box(9, 10, 110, 110).exterior.coords)
    with pytest.raises(ValueError, match="Unsupported"):
        judge.local(row, q)


def test_native_sources_separate():
    trial = read("split")
    assert trial["groups"]["additional"] == [1737, 35]
    assert len({r[0] for r in trial["cases"]}) == 1737
    for split in ("local", "other", "additional", "cities"):
        with pytest.raises(ValueError, match="Not development"):
            fit.table(split)


def test_named_roofs_and_different_denominators():
    report = read("comparison")
    assert report["metrics"]["edited"]["before"]["misses"] == 48
    assert report["metrics"]["edited"]["after"]["misses"] == 47
    assert report["metrics"]["accepted"]["changes"] == 0
    assert report["metrics"]["accepted"]["before"]["n"] == 134
    assert report["metrics"]["edited"]["before"]["n"] == 56
    assert report["metrics"]["edited"]["after"]["falseCut"] == 0
    assert report["metrics"]["edited"]["after"]["falseAdd"] == 0
    assert report["levels"]["additional"]["dark"]["n"] == 25
    assert report["levels"]["additional"]["dark"]["after"]["found"] == 6
    assert report["levels"]["additional"]["dark"]["before"]["found"] == 3
    assert report["challenge"]["intact"]["after"]["falseCut"] == 2
    assert read("decision")["decision"] == "hold"


def test_protected_footprint_unchanged():
    poly = box(22, 22, 120, 120)
    row = dict(
        code="x",
        sha="mock",
        g=0.1,
        pad=0,
        holes=[],
        levels=dict(route="split"),
        frame="local",
        route="keep",
    )
    for args in (row, dict(row, levels={}, frame="shift")):
        result = infer.perimeter(args, poly, None, None)
        assert result["route"] == "protected" and result["before"] == result["after"]


def test_numerical_retrace_keeps_area_and_real_wings():
    from scripts.ml.training.export_eave_shade import finish

    p = Polygon([(0, 0), (10, 0), (10, 30), (10 - 1e-13, 10), (0, 10)])
    assert p.is_valid
    q = finish(p)
    assert q.is_valid and q.hausdorff_distance(box(0, 0, 10, 10)) < 1e-8
    assert q.symmetric_difference(p).area < 1e-6
    actual = Polygon([(0, 0), (10, 0), (10, 30), (9.999, 10), (0, 10)])
    assert finish(actual).equals(actual)
    courtyard = Polygon(box(0, 0, 10, 10).exterior, [box(2, 2, 3, 3).exterior])
    assert finish(courtyard).equals(courtyard)


def test_surveyed_boundary_replay():
    adjustments = read("surface-replay")["changes"]
    baden = next(v for k, v in adjustments.items() if k.startswith("ID_25E90555"))
    assert baden["prior"] == 11.1534 and baden["now"] == 0.5219
    assert sum(a["win"] for a in adjustments.values()) == 23
    assert not any(a["lost"] for a in adjustments.values())
    assert any(a["now"] - a["prior"] > 2 for a in adjustments.values())
