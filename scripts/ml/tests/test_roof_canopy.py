"""Checks on independent survey roofs and frozen local photo frames."""

import cv2
import numpy as np
import pytest
from scripts.ml.roof_canopy import eligible, interrupted_side
from scripts.ml.roof_level_support import segments
from scripts.ml.training import replay_canopy as replay
from scripts.ml.training.replay_canopy import base
from scripts.ml.training.train_canopy import (
    EARLIER,
    OUT,
    digest,
    read,
    roster,
    split_check,
    survey,
)
from shapely.affinity import translate
from shapely.geometry import Polygon


@pytest.fixture(scope="module", autouse=True)
def frozen():
    replay.start()


def test_disjoint_fit_and_exact_same_challenge():
    splits = split_check()
    fitted = read(OUT / "model.json")
    assert all(splits[k] == fitted[k]["split"] for k in ("train", "calibration"))
    assert fitted["check"]["negatives"] and not fitted["check"]["errors"]
    report = read(OUT / "benchmark.json")
    assert report["model"] == digest(OUT / "model.json")
    assert report["earlier"] == digest(EARLIER / "benchmark.json")
    assert report["trials"] == digest(OUT / "trials.json")
    cases = read(OUT / "trials.json")
    for c, early in zip(cases, read(EARLIER / "trials.json"), strict=True):
        assert (c["id"], c["vertex"], c["cover"], c["before"]) == (
            early["id"],
            early["vertex"],
            early["cover"],
            early["after"],
        )
        assert c["after"]["hit"] or not c["before"]["hit"]
        assert c["after"]["extra"] < 0.01
    dense = base.summary([c for c in cases if c["cover"] >= 0.6])
    assert dense == report["stats"]["dense"]
    assert dense["before"]["tests"] == 429 and dense["before"]["misses"] == 361
    assert dense["after"]["misses"] <= 208
    assert sum(g["roofs"] for g in report["groups"].values()) == 3319
    assert not any(g["changed"] for g in report["groups"].values())
    stress = read(OUT / "stress.json")
    assert not stress["errors"]
    assert stress["stats"]["diagonal"]["after"]["misses"] <= 3041
    assert stress["stats"]["step"]["after"]["misses"] <= 3227


def test_one_opposite_side_alone_cannot_license_a_corner():
    x = np.zeros((4, 434), dtype="f4")
    x[:, :2] = 0.5
    x[:, -20] = 0.6
    x[1, -20] = 0.49
    x[2, 61] = 0.9
    x[3, 0] = 0.02
    assert eligible(x, opposite=True).tolist() == [True, False, False, False]
    assert not eligible(x).any()


@pytest.mark.parametrize("group,key", [("survey", "291472F1"), ("unseen", "297D05AA")])
def test_preserve_true_recess_and_recover_cut_corner(group, key):
    row = next(r for _, r in roster(group) if r["input"]["id"][3:11] == key)
    p, _, rgb, g, _ = survey(row)
    lines = segments(rgb, g)
    assert replay.compare(p, rgb, g, lines) == ([], [])
    if key == "291472F1":
        clipped = dict(base.simulated_cuts(p, rgb, g))[7]
        prior, now = replay.compare(clipped, rgb, g, lines)
        assert not prior and now[0]["source"] == "canopy"
        assert base.measure_cut(p, clipped, now, g)["hit"]


def test_interrupted_eave_on_original_photo():
    row = next(z for z in read(OUT / "local.json")["scores"] if z["code"] == "216")
    info = read(base.ASSOCIATION / "predictions.json")["rows"][row["id"]]
    src = read(base.PREV / "predictions.json")["rows"][row["id"]]
    path = base.PREV / src["frame"]["src"]
    assert digest(path) == info["source"]
    p = translate(base.polygon(info["footprint"]), *info["origin"])
    rgb = cv2.imread(str(path))[:, :, ::-1].copy()
    g = src["g"]
    lines = segments(rgb, g)
    prior, now = replay.compare(p, rgb, g, lines)
    assert not prior and now[0]["source"] == "interrupted"
    revised = base.envelopes(p, now)["projected"]
    assert revised.is_valid and not revised.interiors
    assert p.difference(revised).area < 1e-6
    rev = Polygon(list(p.exterior.coords)[::-1])
    assert Polygon(interrupted_side(rev, rgb, g, lines)[0]["ring"]).equals(Polygon(now[0]["ring"]))
    assert not interrupted_side(p, rgb, g, [])
    assert not interrupted_side(p, np.repeat(rgb[:, :, :1], 3, axis=-1), g, lines)
    assert row["metrics"]["new"]["iou"] == pytest.approx(0.822152, abs=1e-5)


def test_local_controls_and_both_projections_preserved():
    report = read(OUT / "local.json")
    assert report["predictions"] == digest(OUT / "predictions.json")
    assert report["references"] == digest(base.LOCAL / "local-labels.json")
    controls = [t for t in report["scores"] if t["group"] == "accepted"]
    assert len(controls) == 134 and len(report["scores"]) == 190
    assert all(t["metrics"]["prior"] == t["metrics"]["new"] for t in controls)
    stats = report["stats"]["edited"]
    assert stats["new"]["missed"] == {"wing": 5}
    assert not stats["new"]["falseAddition"] and not stats["new"]["worse"]
    assert stats["new"]["iou"] > stats["prior"]["iou"]
    row = next(t for t in report["scores"] if t["code"] == "227")
    k = row["id"]
    assert (
        read(EARLIER / "predictions.json")["changes"][k]
        == read(OUT / "predictions.json")["changes"][k]
    )
    assert row["metrics"]["new"]["iou"] == pytest.approx(0.8264, abs=1e-4)
    assert row["metrics"]["reviewAfter"]["iou"] == pytest.approx(0.8734, abs=1e-4)


def test_manual_drafts_stay_in_native_frames_and_out_of_fit():
    review = read(OUT / "manual.json")
    assert not review["trainingEligible"]
    lookup = {item["code"]: item for item in review["cases"]}
    assert len(lookup) == 17 and "227" not in lookup
    for item in lookup.values():
        assert item["reviewOnly"] and item["referenceSeen"] and not item["trainingEligible"]
        assert digest(OUT / item["photo"]) == item["nativeSource"]
        for part in item["geometry"]:
            wide = np.asarray(part["wideRing"])
            assert Polygon(wide).is_valid
            assert np.all(wide >= 0) and np.all(wide < item["size"])
            assert all(0 <= e < len(wide) for e in part["uncertainEdges"])
            assert np.allclose(wide - item["offset"], part["frameRing"], atol=0.002)

    def world(code):
        item = lookup[code]
        return np.asarray(item["geometry"][0]["frameRing"]) + item["bounds"][:2]

    np.testing.assert_allclose(world("212"), world("213"), atol=0.002, rtol=0)
