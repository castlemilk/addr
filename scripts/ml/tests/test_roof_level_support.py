"""Regression tests for paired eave recovery and the separate-cover review layer."""

from collections import Counter

import numpy as np
import pytest
from scripts.ml.roof_level_support import (
    axes,
    decide,
    edge_support,
    photo_features,
    segments,
    tapered_eave,
)
from scripts.ml.roof_missing_wings import Patch, proposals
from scripts.ml.training.replay_level_support import DRAWINGS, FRAMES, LOCAL, image, polygon
from scripts.ml.training.roof_redraw import source
from scripts.ml.training.train_level_support import OUT, SUPPORT, digest, read
from shapely.geometry import Polygon


def test_parallel_edges_do_not_double_count_visibility():
    corners = np.asarray([[0, 0], [50, 0], [50, 50], [0, 50]])
    lines = np.array(
        [
            [[0, 0], [25, 0]],
            [[0, 1], [20, 1]],
            [[50, 50], [50, 0]],
            [[0, 50], [30, 50]],
            [[30, 50], [50, 50]],
            [[10, 0], [10, 50]],
        ]
    )
    assert edge_support(lines, corners, 0.12) == pytest.approx([0.5, 1, 1, 0])


def recorded(n):
    frames = read(FRAMES)["cases"]
    meta = next(r for r in frames if r["n"] == n)
    key = meta["id"]
    entry = next(r for r in read(LOCAL / "local-inputs.json") if r["id"] == key)
    rgb = np.asarray(image(entry))
    g = entry["metresPerPixel"]
    p = polygon(read(DRAWINGS)[key]["after"])
    bigger, offset = source(meta, True)
    lines = segments(bigger[:, :, ::-1].copy(), g) - offset
    rotation = axes(segments(rgb, g), p.bounds)
    opts = proposals(rgb, p, g)
    old = read(SUPPORT / "predictions.json")["predictions"][key]
    trace = read(OUT / "predictions.json")["rows"][key]
    return p, g, lines, rotation, opts, old, trace


def test_cover_is_separate_even_with_a_strong_recovery_score():
    p, g, lines, basis, opts, old, trace = recorded(231)
    assert trace["index"] is None and trace["route"] == "separate"
    (cover,) = trace["panels"]
    assert cover["display"] and min(cover["support"]) > 0.8
    assert min(y for x, y in cover["points"]) < 0
    patch = opts[cover["option"]]
    model = read(OUT / "model.json")
    inputs = (p, g, [patch], np.ones((1, 10)), np.ones(1), np.zeros(1), model, None)
    assert decide(*inputs, np.empty((0, 2, 2)), None)["index"] == 0
    assert decide(*inputs, lines, basis)["index"] is None
    assert Polygon(trace["ring"]).equals(p)
    partial = recorded(86)[-1]
    assert not any(panel["display"] for panel in partial["panels"])


def test_taper_reaches_the_eave_and_only_one_vertex_moves():
    p, g, lines, basis, opts, old, trace = recorded(239)
    assert trace["route"] == "taper"
    patch = opts[trace["index"]]
    fit = tapered_eave(lines, basis, p, patch, g)
    assert fit and fit["ring"] == trace["adjustment"]["ring"]
    assert not tapered_eave(np.empty((0, 2, 2)), basis, p, patch, g)
    before = np.asarray(p.exterior.coords[:-1])
    after = np.asarray(fit["ring"])
    assert sum(np.linalg.norm(after - before, axis=1) > 0.01) == 1
    assert Polygon(after).is_valid
    assert 8 < fit["angle"] < 11
    assert trace["index"] != old["winner"]


def test_no_positive_evidence_from_a_constant_image():
    p = np.array([[20.0, 35.0], [20.0, 20.0], [45.0, 20.0], [45.0, 35.0]])
    z = photo_features(
        np.full((100, 100, 3), 97, np.uint8), 0.12, [Patch("wing", p, p), Patch("corner", p[:3], p)]
    )
    assert z.shape == (2, 294) and np.isfinite(z).all()
    assert axes(np.empty((0, 2, 2)), (0, 0, 100, 100)) is None


def test_rosters_and_saved_predictions_are_bound():
    seen = set()
    info = read(OUT / "model.json")
    for group in ("train", "calibration", "survey", "repeat", "confirmation", "unseen"):
        path = OUT / (group + "-ids.json")
        ids = read(path)
        assert not seen.intersection(ids)
        seen.update(ids)
        if group in ("train", "calibration"):
            assert digest(path) == info["trainingIds" if group == "train" else "calibrationIds"]
    for name, sha in info["heads"].items():
        assert sha == digest(OUT / (name + ".npz"))
    frozen = read(OUT / "predictions.json")
    assert not seen.intersection(frozen["rows"])
    assert frozen["before"] == digest(SUPPORT / "predictions.json")
    assert frozen["model"] == digest(OUT / "model.json")
    assert read(OUT / "results.json")["frozen"] == digest(OUT / "predictions.json")


def test_same_local_opportunities_and_no_new_level_merges():
    views = read(OUT / "cases.json")
    assert Counter(v["group"] for v in views) == {"edited": 56, "accepted": 134}
    assert sum(v["target"] is not None for v in views) == 20
    assert {
        v["code"]
        for v in views
        if v["metrics"]["new"]["recovered"] and not v["metrics"]["prior"]["recovered"]
    } == {"207", "239", "308"}
    for v in views:
        before = v["metrics"]["prior"]
        new = v["metrics"]["new"]
        assert new["iou"] + 1e-7 >= before["iou"]
        assert not new["falseAddition"]
        if before["recovered"] or v["group"] == "accepted":
            assert Polygon(v["before"]).equals(Polygon(v["after"]))
        if v["code"] == "239":
            assert new["iou"] > 0.949 and not new["exact"] and new["lost"] < 0.00001
        if v["code"] == "231":
            assert not new["recovered"] and v["projection"]["iou"] > 0.78
    for test in ("survey.json", "unseen.json"):
        for group, r in read(OUT / test).items():
            if group == "calibration":
                continue
            for kind, before in r["old"].items():
                assert r["new"][kind]["merged"] <= before["merged"]
                assert r["new"][kind]["falseAddition"] <= before["falseAddition"]
