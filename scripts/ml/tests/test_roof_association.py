"""Freeze the wider traces, canopy safeguards and original survey decisions."""

from itertools import combinations

import cv2
import numpy as np
import pytest
from scripts.ml.roof_association import canopy_extension, coupled_surfaces
from scripts.ml.roof_level_support import segments
from scripts.ml.training.replay_footprint_parts import LOCAL, PRIOR, splits
from scripts.ml.training.replay_roof_association import repair
from scripts.ml.training.train_roof_association import OUT, PREV, agree, load_model
from scripts.ml.training.train_wing_continuity import digest, read
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union


def inputs(code):
    v = next(t for t in read(OUT / "cases.json") if t["code"] == str(code))
    old = read(PREV / "predictions.json")["rows"][v["id"]]
    rgb = cv2.imread(str(OUT / v["src"]))[:, :, ::-1].copy()
    g = old["g"]
    off = np.array(v["offset"])
    z = repair(old, rgb, *load_model())
    assert Polygon(z["footprint"]["ring"]).equals_exact(Polygon(v["after"]), 1.0e-6)
    return old, v, rgb, off, segments(rgb, g) - off, g


def test_clipped_centre_recovered_without_a_solid_rectangle():
    prev, v, rgb, off, lines, g = inputs(227)
    assert v["decision"] == "connected group"
    polys = [Polygon(r) for r in [v["main"], *v["parts"]]]
    assert len(polys) == 4 and all(z.is_valid for z in polys)
    assert all(a.intersection(b).area < 1.0e-7 for a, b in combinations(polys, 2))
    assert unary_union(polys).equals(Polygon(v["after"]))
    assert len(v["evidence"]["inferred"]) == 2
    for pt in v["evidence"]["inferred"]:
        assert Point(pt).distance(Polygon(v["after"]).boundary) < 1.0e-6
    assert v["metrics"]["prior"]["iou"] < 0.13 and v["metrics"]["new"]["iou"] > 0.74
    assert not v["metrics"]["new"]["recovered"]
    assert not Polygon(v["after"]).covers(Polygon(v["target"]).centroid)
    block = prev["options"][0]["part"]
    seed = Polygon(prev["main"])
    assert coupled_surfaces(seed, block, lines[:0], rgb, off, g) is None
    assert coupled_surfaces(seed, block, lines, np.zeros_like(rgb), off, g) is None


def test_project_past_a_tree_to_the_side_eave_keep_the_height_unknown():
    prev, v, rgb, off, lines, g = inputs(215)
    main, strip = Polygon(prev["main"]), Polygon(prev["parts"][0])
    assert main.equals(Polygon(v["main"]))
    assert v["decision"] == "projected corner"
    assert v["metrics"]["new"]["iou"] > 0.99 and v["metrics"]["new"]["recovered"]
    assert v["delta"]["lost"] < 1.0e-6
    panel = Polygon(v["parts"][0])
    assert strip.difference(panel).area < 1.0e-6 and main.intersection(panel).area < 1.0e-6
    assert (
        panel.boundary.intersection(main.boundary).length
        > strip.boundary.intersection(main.boundary).length
    )
    assert Point(v["evidence"]["corner"]).distance(Polygon(v["after"]).boundary) < 1.0e-6
    assert Point(v["evidence"]["tip"]).distance(panel.boundary) < 1.0e-6
    assert canopy_extension(main, strip, rgb, off, lines[:0], g) is None
    gray = np.repeat(rgb.mean(2, keepdims=True).astype("uint8"), 3, axis=2)
    assert canopy_extension(main, strip, gray, off, lines, g) is None


@pytest.mark.parametrize("code", [215, 227])
def test_context_translation_preserves_geometry(code):
    prev, v, rgb, off, lines, g = inputs(code)
    # Offset the coordinate origin while retaining the exact native pixels.
    move = np.array([20.0, 27.0])
    if code == 215:
        main, part = (
            Polygon(np.array(prev["main"]) + move),
            Polygon(np.array(prev["parts"][0]) + move),
        )
        z, _ = canopy_extension(main, part, rgb, off - move, lines + move, g)
        assert z.hausdorff_distance(Polygon(np.array(v["parts"][0]) + move)) < 1.0e-5
    else:
        seed = Polygon(np.array(prev["main"]) + move)
        polys, _ = coupled_surfaces(
            seed, np.array(prev["options"][0]["part"]) + move, lines + move, rgb, off - move, g
        )
        assert unary_union(polys).hausdorff_distance(Polygon(np.array(v["after"]) + move)) < 1.0e-5


def test_same_human_edits_and_controls_and_no_loss_of_correct_candidates():
    rows = read(OUT / "cases.json")
    r = read(OUT / "results.json")
    pred = read(OUT / "predictions.json")
    assert len(rows) == len(pred["rows"]) == 190 and not splits().intersection(pred["rows"])
    assert pred["model"] == digest(OUT / "model.json")
    assert pred["source"] == digest(PREV / "predictions.json")
    assert r["predictions"] == digest(OUT / "predictions.json")
    assert r["references"] == digest(LOCAL / "local-labels.json")
    assert r["queue"] == digest(PRIOR / "skipped.json")
    assert r["cases"] == digest(OUT / "cases.json")
    assert sum(v["group"] == "accepted" for v in rows) == 134
    assert {v["code"] for v in rows if v["after"] != v["before"]} == {"215", "227"}
    for v in rows:
        assert v["metrics"]["new"]["iou"] >= v["metrics"]["prior"]["iou"] - 1.0e-7
        assert not v["metrics"]["new"]["falseAddition"]
        if v["metrics"]["prior"]["recovered"]:
            assert v["metrics"]["new"]["recovered"]
    assert r["stats"]["edited"]["new"]["missed"] == dict(wing=5, corner=2)


def test_earlier_attachment_trial_and_real_sections_retained():
    trial = read(OUT / "survey.json")
    model, _ = load_model()
    assert trial["source"] == digest(PREV / "attachment-trial.json")
    assert trial["model"] == digest(OUT / "model.json")
    assert trial["stats"]["roofs"] == 3319 and trial["stats"]["mixed"] == 398
    assert sum(g["stats"]["roofs"] for g in trial["groups"].values()) == trial["stats"]["roofs"]
    assert (
        sum(g["combined"]["falseAddition"] for g in trial["groups"].values())
        == trial["filtered"]["combined"]["falseAddition"]
    )
    assert len(trial["cases"]) == 17 and trial["earlier"]["falseAddition"] == 14
    for c in trial["cases"]:
        assert agree(model, c["prob"], c["texture"]) == c["retained"]
        if c["correct"]:
            assert c["retained"]
    assert trial["filtered"]["combined"]["falseAddition"] <= 5
    assert trial["filtered"]["combined"]["trueParts"] == 3
    assert trial["filtered"]["combined"]["recovered"] == 1
