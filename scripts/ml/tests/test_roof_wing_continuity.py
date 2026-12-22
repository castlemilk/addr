"""Freeze the wider-image repairs, level veto and unchanged controls."""

import numpy as np
import pytest
from scripts.ml.roof_level_support import segments
from scripts.ml.roof_wing_continuity import (
    completions,
    eligible,
    evidence,
    refit_main,
    return_support,
)
from scripts.ml.training.replay_level_support import FRAMES, source
from scripts.ml.training.train_wing_continuity import LEVELS, OUT, digest, read
from shapely.geometry import Polygon


def cases():
    return {v["code"]: v for v in read(OUT / "cases.json")}


def inputs(n):
    v = cases()[str(n)]
    r = next(r for r in read(FRAMES)["cases"] if r["id"] == v["id"])
    img, o = source(r, True)
    rgb = img[:, :, ::-1].copy()
    lines = segments(rgb, r["g"]) - o
    return v, Polygon(v["before"]), rgb, lines, r["g"], o


def test_wide_case_refits_main_preserving_front_and_excluding_cover():
    v, p, _, lines, g, _ = inputs(231)
    fit = refit_main(p, v["panels"], lines, g)
    assert 10 < fit["angle"] < 12
    assert 0.9 < fit["front"] < 1.3
    assert min(fit["anchors"]) > 8
    assert Polygon(fit["ring"]).equals(Polygon(v["after"]))
    cover = Polygon(v["panels"][0]["points"])
    assert p.intersection(cover).area > 0
    assert Polygon(fit["ring"]).intersection(cover).area < 1e-6
    assert v["fit"]["edgeSupport"][0] < 0.12 and v["fit"]["edgeSupport"][1] > 0.7
    assert v["projection"]["new"]["iou"] > v["projection"]["prior"]["iou"]
    assert v["metrics"]["new"]["falseAddition"]
    assert not v["metrics"]["new"]["recovered"]
    assert refit_main(p, [], lines, g) is None
    assert refit_main(p, v["panels"], lines[:0], g) is None
    assert refit_main(p, [dict(v["panels"][0], display=False)], lines, g) is None


@pytest.mark.parametrize(
    "code,kind", [(230, "canopy"), (232, "rails"), (242, "rails"), (246, "bevel")]
)
def test_wide_recovery_uses_evidence_in_the_original_frame(code, kind):
    v, p, rgb, lines, g, o = inputs(code)
    choices = completions(p, lines, rgb, o, g)
    selected = next(x for x in choices if x["kind"] == kind)
    a = Polygon(selected["ring"])
    assert a.is_valid and a.equals(Polygon(v["after"]))
    assert v["metrics"]["new"]["iou"] > v["metrics"]["prior"]["iou"]
    assert not v["metrics"]["new"]["falseAddition"]
    assert not completions(p, lines[:0], rgb, o, g)
    if code == 230:
        assert not completions(p, lines, np.full_like(rgb, 140), o, g)
        assert a.exterior.is_simple and len(a.exterior.coords) == 7
        assert not v["metrics"]["new"]["recovered"]
    if code == 232:
        d, one, two, *_ = selected["info"]
        assert d == min(one, two) and max(one, two) > 2 * d


def test_weak_return_and_crossing_cannot_be_promoted():
    wing = dict(
        kind="wing", selector=0.99, imageScore=0.99, info=[0.9, 0.04], prob=0.85, returns=False
    )
    assert evidence(wing, 0.95, 0.15) == 0
    wing["score"] = evidence(wing, 0.95, 0.06)
    assert not eligible(wing, {"wing": 0.5})
    assert eligible(dict(wing, returns=True), {"wing": 0.5})
    assert not eligible(dict(wing, returns=True, prob=0.19), {"wing": 0.5})
    v = np.zeros(13)
    assert not return_support(v)
    v[10] = 0.9
    assert return_support(v)
    v[7] = 0.5
    assert not return_support(v)
    v[5] = 0.8
    assert return_support(v)


def test_disjoint_training_and_paired_replay():
    used = set()
    for group in ("train", "calibration", "survey", "repeat", "confirmation", "unseen"):
        ids = read(LEVELS / (group + "-ids.json"))
        assert not used.intersection(ids)
        used.update(ids)
    for name in ("fit", "selector"):
        assert read(OUT / (name + ".json"))["trainingIds"] == digest(LEVELS / "train-ids.json")
    lock = read(OUT / "predictions.json")
    assert lock["baseline"] == digest(LEVELS / "predictions.json")
    assert not used.intersection(lock["rows"])
    assert read(OUT / "results.json")["predictions"] == digest(OUT / "predictions.json")
    rows = cases()
    assert len(rows) == 190
    pending = [
        v for v in rows.values() if v["kind"] == "wing" and not v["metrics"]["prior"]["recovered"]
    ]
    assert len(pending) == 9
    assert {v["code"] for v in pending if v["metrics"]["new"]["recovered"]} == {"232", "242", "246"}
    controls = [v for v in rows.values() if v["group"] == "accepted"]
    assert len(controls) == 134 and all(v["after"] == v["before"] for v in controls)
    for v in rows.values():
        if v["metrics"]["prior"]["recovered"] or v["code"] in {"215", "227", "239", "250", "234"}:
            assert v["after"] == v["before"]
    for label, r in read(OUT / "survey.json").items():
        if label == "calibration":
            continue
        for k in r["new"]:
            assert r["new"][k]["falseAddition"] <= r["prior"][k]["falseAddition"]
            assert r["new"][k]["merged"] <= r["prior"][k]["merged"]
            assert r["new"][k]["hit"] >= r["prior"][k]["hit"]
