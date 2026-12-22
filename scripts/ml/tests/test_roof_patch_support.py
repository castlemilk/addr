"""Safety and replay contracts for the offline corner and wing selector."""

import numpy as np
import pytest
from scripts.ml.roof_missing_wings import Patch
from scripts.ml.roof_patch_support import (
    choose,
    decide,
    detached_wing,
    restore_eave,
    supported_hip,
    verified_scores,
)
from scripts.ml.training.train_patch_support import OUT, PRIOR, digest, read, split
from shapely.geometry import Polygon, box


def test_wing_needs_outer_eave_and_real_missing_area():
    p = box(20, 40, 120, 120)

    def wing(depth):
        pts = np.array([[42, 40], [42, 40 - depth], [80, 40 - depth], [80, 40]])
        merged = p.union(Polygon(pts))
        return Patch("wing", pts, np.array(merged.exterior.coords[:-1])), merged

    patch, full = wing(20)
    assert restore_eave(p, patch, full, 0.125)
    for other in [None, p, wing(34)[1], box(42, 20, 80, 44)]:
        assert not restore_eave(p, patch, other, 0.125)
    thin, strip = wing(4)
    assert not restore_eave(p, thin, strip, 0.125)
    courtyard = Polygon(p.exterior, [box(35, 50, 65, 80).exterior])
    assert not restore_eave(courtyard, patch, full, 0.125)


def test_separate_cover_with_visible_gap_must_not_be_joined():
    house = box(20, 40, 120, 120)
    near = box(20, 47, 120, 120)
    pts = np.array([[42, 40], [42, 20], [80, 20], [80, 40]])
    wing = Patch("wing", pts, np.array(house.union(Polygon(pts)).exterior.coords[:-1]))
    assert detached_wing(wing, near, 0.125)
    assert not detached_wing(wing, house, 0.125)
    assert not detached_wing(wing, box(20, 41, 120, 120), 0.125)
    x = np.zeros((1, 440))
    x[0, [0, 2, -42]] = [1, 0.8, 0.5]
    args = (
        x,
        np.array([0.95]),
        np.array([0.8]),
        np.array([0.95, 0.60]),
        np.array([0.96, 0.70]),
        {"hipFloor": 0.92, "jointFloor": 0.50},
        house,
        [wing],
    )
    assert decide(*args, near, 0.125) == (None, "keep")
    assert decide(*args, house, 0.125) == (0, "confirmed")


def test_hip_needs_both_eaves_diagonal_and_occupied_patch():
    x = np.zeros((5, 440))
    x[:, [2, -42, -40, -39]] = [0.66, 0.19, 0.16, 0.6]
    for i, col in enumerate([2, -42, -40], 1):
        x[i, col] = 0.02
    x[4, 0] = 1
    assert supported_hip(x).tolist() == [True, False, False, False, False]
    assert choose(np.array([]), [], [0.95, 0.80]) is None
    assert choose(np.array([0.88, 0.78]), [1, 2], [0.95, 0.80]) is None
    assert choose(np.array([0.98, 0.88]), [1, 2], [0.95, 0.80]) == 0


def test_a_shadow_alone_must_not_veto_a_previous_winner():
    x = np.zeros((2, 440))
    x[1, [2, -42, -40, -39]] = [0.66, 0.19, 0.16, 0.6]
    args = (
        x,
        np.array([0.40, 0.94]),
        np.array([0.98, 0.03]),
        np.array([0.95, 0.60]),
        np.array([0.96, 0.70]),
        {"hipFloor": 0.92, "jointFloor": 0.50},
    )
    scores, *_ = verified_scores(*args)
    assert scores.argmax() == 0
    scores, *_ = verified_scores(*args, contradicted=np.array([True, False]))
    assert scores[0] < 0 < scores[1]
    x[1, -39] = 0.4
    assert verified_scores(*args, contradicted=np.array([True, False]))[0].max() < 0
    assert decide(*args, box(20, 40, 120, 120), [], None, 0.125) == (None, "keep")


def test_local_evaluation_is_separate_from_fit_and_calibration():
    manifest = read(OUT / "split.json")
    stages = split()
    assert manifest == {k: [r["id"] for r in part] for k, part in stages.items()}
    assert read(OUT / "pixels.json")["split"] == digest(OUT / "split.json")
    assert read(OUT / "selector.json")["pixel"] == digest(OUT / "roof.pt")
    local = read(OUT / "predictions.json")["predictions"]
    photos = {r["photo"] for r in local.values()}
    test = read(OUT / "confirmation-roofs.json")
    assert len(set(test)) == 513
    for part in stages.values():
        assert not {r["id"] for r in part}.intersection(local)
        assert not {r["photo"] for r in part}.intersection(photos)
        assert not {r["id"] for r in part}.intersection(test)


def test_exact_recoveries_and_false_additions():
    baseline = read(PRIOR / "skipped.json")
    report = read(OUT / "results.json")
    assert report["targets"] == digest(PRIOR / "skipped.json")
    assert report["drawings"] == digest(OUT / "predictions.json")
    rows = read(OUT / "cases.json")
    assert len({r["id"] for r in rows}) == 190
    edited = {r["n"]: r for r in rows if r["group"] == "edited"}
    assert len(edited) == 56
    assert {int(v["code"]) for v in baseline} == {
        n for n, r in edited.items() if r["target"] is not None
    }
    assert sum(r["new"]["recovered"] for r in rows) >= 5
    assert all(not r["new"]["falseAddition"] for r in rows)
    assert all(r["new"]["iou"] >= r["existing"]["iou"] - 1e-7 for r in rows)
    assert all(
        not r["new"]["changed"]
        for r in rows
        if r["group"] == "accepted" or r["n"] in {212, 236, 250}
    )
    r = edited[234]
    assert r["new"]["addition"] == r["target"] and r["new"]["recovered"]
    assert r["existing"]["missingM2"] - r["new"]["missingM2"] == pytest.approx(18.0, abs=0.01)
    assert r["new"]["iou"] > 0.993
    assert r["new"]["excessM2"] - r["existing"]["excessM2"] < 0.76
    p = read(OUT / "predictions.json")["predictions"][r["id"]]
    assert p["route"] == "hip" and p["winner"] == r["target"]
