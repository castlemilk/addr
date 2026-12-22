"""Restore visible wings without moving accepted eaves or joining levels."""

import cv2
import numpy as np
import pytest
from scripts.ml.roof_wing_edges import refit
from scripts.ml.training.replay_wing_edges import base
from scripts.ml.training.train_wing_edges import (
    EARLIER,
    OUT,
    digest,
    read,
    roster,
    split_check,
    survey,
    weights,
)
from shapely.affinity import translate
from shapely.geometry import Polygon


@pytest.fixture(scope="module")
def params():
    return weights()


def native(code):
    k = next(r["id"] for r in read(OUT / "local.json")["scores"] if r["code"] == code)
    meta = read(base.ASSOCIATION / "predictions.json")["rows"][k]
    src = read(base.PREV / "predictions.json")["rows"][k]
    path = base.PREV / src["frame"]["src"]
    assert digest(path) == meta["source"]
    return (
        k,
        meta["origin"],
        translate(base.polygon(meta["footprint"]), *meta["origin"]),
        cv2.imread(str(path))[:, :, ::-1].copy(),
        src["g"],
    )


@pytest.mark.parametrize(
    "code,route", [("233", "rotated"), ("241", "steps"), ("213", "tip"), ("212", "tip")]
)
def test_whole_image_forecast(code, route, params):
    k, off, p, rgb, g = native(code)
    pred = read(OUT / "predictions.json")["changes"][k]
    expected = translate(Polygon(pred["outline"]), *off)
    for roof in (p, Polygon(list(p.exterior.coords)[::-1])):
        before = list(roof.exterior.coords)
        new, why = refit(roof, rgb, g, params)
        assert why["route"] == route
        assert new.is_valid and not new.interiors
        assert new.symmetric_difference(expected).area < 1e-5
        assert list(roof.exterior.coords) == before
        if code == "241":
            assert len(new.exterior.coords) == 11
            assert p.difference(new).area * g * g > 10
            assert new.difference(p).area * g * g > 2
            assert min(why["turns"]) > 0.12
        if code == "233":
            assert 8 < why["driftDegrees"] < 11 and why["inferred"]
    assert refit(p, np.zeros_like(rgb), g, params) is None
    assert refit(p, rgb, g, params, lines=np.empty((0, 2, 2))) is None


def test_refusals(params):
    _, _, p, rgb, g = native("191")
    assert refit(p, rgb, g, params) is None
    assert refit(p, rgb, float("nan"), params) is None
    assert refit(p, rgb, 0.0, params) is None
    assert refit(translate(p, -1300, 0), rgb, g, params) is None
    assert refit(p.difference(p.centroid.buffer(4)), rgb, g, params) is None
    assert refit(Polygon(), rgb, g, params) is None


def test_frozen_edits_and_control_population():
    out = read(OUT / "local.json")
    preds = read(OUT / "predictions.json")
    old = read(EARLIER / "predictions.json")
    assert out["predictions"] == digest(OUT / "predictions.json")
    assert preds["base"] == digest(EARLIER / "predictions.json")
    assert preds["model"] == digest(OUT / "model.json")
    assert out["references"] == digest(base.LOCAL / "local-labels.json")
    assert out["queue"] == digest(base.PRIOR / "skipped.json")
    assert all(preds["changes"][k] == v for k, v in old["changes"].items())
    human = {r["code"]: r for r in out["scores"] if r["group"] == "edited"}
    controls = [r for r in out["scores"] if r["group"] == "accepted"]
    assert len(human) == 56 and len(controls) == 134
    assert all(r["metrics"]["prior"] == r["metrics"]["new"] for r in controls)
    assert all(r["id"] not in preds["changes"] for r in controls)
    e = out["stats"]["edited"]
    assert e["prior"]["missed"] == {"wing": 5} and e["new"]["missed"] == {"wing": 2}
    assert e["new"]["better"] == 4 and not e["new"]["worse"]
    assert e["new"]["iou"] >= 0.8958 and not e["new"]["falseAddition"]
    assert sum(r["kind"] == "wing" for r in human.values()) == 15
    for code in ("233", "241", "213"):
        m = human[code]["metrics"]
        assert not m["prior"]["recovered"] and m["new"]["recovered"]
    for code in ("227", "230"):
        m = human[code]["metrics"]
        assert m["new"] == m["prior"] and m["reviewAfter"] == m["reviewBefore"]
    assert human["227"]["metrics"]["new"]["iou"] == pytest.approx(0.8264, abs=1e-4)


def test_survey_splits_and_controls():
    splits = split_check()
    model = read(OUT / "model.json")
    assert all(splits[k] == model[k]["split"] for k in ("train", "calibration"))
    assert model["train"]["roofs"] == 7645 and model["validation"]["auc"] > 0.9
    controls = read(OUT / "controls.json")
    assert controls["model"] == digest(OUT / "model.json")
    assert sum(x["roofs"] for x in controls["groups"].values()) == 3319
    assert not any(x["changes"] for x in controls["groups"].values())
    cases = read(OUT / "challenge.json")
    assert cases["source"] == controls["model"] and cases["split"] == splits
    assert len(cases["trials"]) == 850
    assert not any(x["false"] or x["worse"] for x in cases["totals"].values())
    assert cases["totals"]["canopy"]["recovered"] >= 100


@pytest.mark.parametrize("group,key", [("survey", "243CB910"), ("repeat", "DFB3E27F")])
def test_step_false_positive_regressions(group, key, params):
    row = next(s for _, s in roster(group) if s["input"]["id"][3:11] == key)
    p, _, rgb, g, _ = survey(row)
    assert refit(p, rgb, g, params) is None
