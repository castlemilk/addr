"""Test the projected outlines in original photo coordinates."""

import cv2
import numpy as np
import pytest
from scripts.ml.roof_corner_completion import decision
from scripts.ml.roof_level_support import segments
from scripts.ml.training import replay_corner_completion as replay
from scripts.ml.training.train_corner_completion import (
    BASE,
    OUT,
    digest,
    read,
    roster,
    survey,
    weights,
)
from shapely.affinity import translate
from shapely.geometry import Polygon


@pytest.fixture(scope="module", autouse=True)
def frozen():
    replay.start()


def test_split_and_frozen_replay():
    # The original split files cover all IDs. The image and tile checks
    # run before extraction, while this test only needs the ID manifests.
    replay.splits()
    config = read(OUT / "model.json")
    assert config["train"]["roofs"] == 7596
    assert config["calibration"]["roofs"] == 1243
    assert all(not v["finalFalse"] for v in config["check"].values())
    report = read(OUT / "benchmark.json")
    assert report["model"] == digest(OUT / "model.json")
    assert report["source"] == digest(BASE / "controls.json")
    assert report["trials"] == digest(OUT / "trials.json")
    assert sum(r["roofs"] for r in report["groups"].values()) == 3319
    assert sum(r["setbacks"] for r in report["groups"].values()) == 648
    assert not any(r["changed"] for r in report["groups"].values())
    records = read(OUT / "trials.json")
    assert len({(s["id"], s["vertex"]) for s in records}) == 4644
    assert replay.summary(records) == report["stats"]["all"]
    assert all(r["after"]["hit"] or not r["before"]["hit"] for r in records)
    assert sum(not r["before"]["hit"] for r in records) == 3365
    assert sum(not r["after"]["hit"] for r in records) <= 1993
    assert all(r["after"]["extra"] < 0.01 for r in records)


def test_hidden_threshold_needs_anchored_eaves_and_an_obscured_tip():
    _, limits = weights()
    x = np.zeros((5, 434), dtype="f4")
    x[:, :2] = 0.65
    x[:, -23] = 0.45
    x[:, -11] = 0.8
    x[1, 1] = 0.10
    x[2, -11] = 0.05
    x[3, 61] = 0.90
    x[4, :2] = 0.01
    scores = np.full(len(x), limits["hidden"] + 0.01)
    ok, _ = decision(x, scores, limits)
    assert ok.tolist() == [True, False, False, False, False]


@pytest.mark.parametrize(
    "group,key", [("confirmation", "7DD12CB9"), ("unseen", "F9312CB5"), ("survey", "76EAC1BA")]
)
def test_surveyed_step_and_real_tree_pixels(group, key):
    row = next(r for _, r in roster(group) if r["input"]["id"][3:11] == key)
    p, _, rgb, g, _ = survey(row)
    lines = segments(rgb, g)
    assert replay.run(p, rgb, g, lines) == ([], [])
    if key == "76EAC1BA":
        clipped = dict(replay.simulated_cuts(p, rgb, g))[1]
        old, now = replay.run(clipped, rgb, g, lines)
        assert not old and now[0]["source"] == "learned"
        assert replay.measure_cut(p, clipped, now, g)["hit"]


@pytest.mark.parametrize(
    "code,source",
    [("199", None), ("200", None), ("223", "shaved"), ("225", "centred"), ("227", "original")],
)
def test_native_local_projection(code, source):
    data = read(OUT / "local.json")
    s = next(z for z in data["scores"] if z["code"] == code)
    k = s["id"]
    row = read(replay.ASSOCIATION / "predictions.json")["rows"][k]
    src = read(replay.PREV / "predictions.json")["rows"][k]
    off = row["origin"]
    path = replay.PREV / src["frame"]["src"]
    assert digest(path) == row["source"]
    rgb = cv2.imread(str(path))[:, :, ::-1].copy()
    p = translate(replay.polygon(row["footprint"]), *off)
    g = src["g"]
    prior, now = replay.run(p, rgb, g, segments(rgb, g))
    if source is None:
        assert not prior and not now
        return
    entry = next(c for c in data["cases"] if c["id"] == k)
    views = replay.envelopes(p, now)
    for key, version in [("new", "projected"), ("reviewAfter", "alternative")]:
        expected = translate(Polygon(entry["rings"][key]), *off)
        assert expected.symmetric_difference(views[version]).area < 1e-6
    if source == "original":
        assert now == prior and len(now) == 2
        assert (
            read(OUT / "predictions.json")["changes"][k]["patches"]
            == read(BASE / "predictions.json")["changes"][k]["patches"]
        )
        assert s["metrics"]["new"]["iou"] == pytest.approx(0.8264, abs=0.0001)
        assert s["metrics"]["reviewAfter"]["iou"] == pytest.approx(0.8734, abs=0.0001)
    else:
        assert not prior and len(now) == 1 and now[0]["source"] == source
        assert s["metrics"]["new"]["recovered"] and not s["metrics"]["prior"]["recovered"]
        assert s["metrics"]["new"]["iou"] > s["metrics"]["prior"]["iou"]


def test_local_totals_and_preserved_controls():
    results = read(OUT / "local.json")
    assert results["predictions"] == digest(OUT / "predictions.json")
    assert results["references"] == digest(replay.LOCAL / "local-labels.json")
    assert len(results["scores"]) == 190
    edited = results["stats"]["edited"]
    assert edited["prior"]["missed"] == {"wing": 5, "corner": 2}
    assert edited["new"]["missed"] == {"wing": 5}
    assert not edited["new"]["falseAddition"]
    controls = [r for r in results["scores"] if r["group"] == "accepted"]
    assert len(controls) == 134
    for r in controls:
        assert r["metrics"]["prior"] == r["metrics"]["new"]
    assert not set(r["id"] for r in controls) & read(OUT / "predictions.json")["changes"].keys()


def test_diagonal_model_recovers_an_unseen_cut_and_protects_a_visible_bevel():
    from scripts.ml.roof_corner_completion import diagonal_permission

    row = next(s for _, s in roster("survey") if s["input"]["id"].startswith("ID_B5F9D701"))
    records = replay.varying_cuts(row)
    result = next(t for t in records if t["vertex"] == 3 and t["kind"] == "diagonal")
    assert not result["before"]["hit"] and result["before"]["missing"] == pytest.approx(
        13.02, abs=0.01
    )
    assert result["after"]["hit"]
    features = np.zeros((3, 166))
    features[:, [1, -25, -13]] = 0.8
    features[1, -1] = 0.75
    features[2, -2] = 0.5
    assert diagonal_permission(features).tolist() == [True, False, False]
    challenge = read(OUT / "stress.json")
    assert challenge["model"] == digest(OUT / "model.json")
    assert not challenge["errors"]
    assert challenge["stats"]["diagonal"]["after"]["misses"] <= 3041
    assert challenge["stats"]["step"]["after"]["misses"] <= 3307


def test_never_fill_a_courtyard_or_extrapolate_without_a_frame():
    from scripts.ml.roof_corner_completion import complete_corners

    rgb = np.zeros((160, 160, 3), dtype=np.uint8)
    plain = Polygon([(15, 15), (15, 145), (145, 145), (145, 15)])
    courtyard = plain.difference(Polygon([(42, 42), (42, 94), (94, 94), (94, 42)]))
    for geom, g in ((plain, 0), (plain, np.nan), (courtyard, 0.1), (Polygon(), 0.1), (plain, 0.1)):
        assert complete_corners(geom, rgb, g, weights()) == ([], [])
