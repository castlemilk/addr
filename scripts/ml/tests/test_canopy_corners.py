"""Hold a concealed eave, a real step and the frozen comparison."""

import cv2
import numpy as np
import pytest
from scripts.ml.roof_association import occluded_corners
from scripts.ml.roof_level_support import segments
from scripts.ml.training.replay_canopy_corners import (
    BASE,
    LOCAL,
    OUT,
    PREV,
    clipped_trials,
    digest,
    envelopes,
    propose,
    read,
    roster,
    survey,
)
from shapely.affinity import translate
from shapely.geometry import Polygon


def example():
    c = next(v for v in read(OUT / "results.json")["cases"] if v["code"] == "227")
    assert digest(OUT / c["src"]) == c["photo"]
    rgb = cv2.imread(str(OUT / c["src"]))[:, :, ::-1].copy()
    g = read(PREV / "predictions.json")["rows"][c["id"]]["g"]
    return c, Polygon(c["before"]), rgb, np.array(c["offset"]), g


def test_227_projection_retains_seams_and_stops_at_the_eave():
    c, p, rgb, off, g = example()
    patches = propose(p, rgb, off, g)
    views = envelopes(p, patches)
    assert len(patches) == 2
    assert {t["status"] for t in patches} == {"projected", "alternative"}
    strong = next(t for t in patches if t["status"] == "projected")
    assert strong["returns"] == [0, 0] and strong["canopy"] > 0.6
    assert strong["area"] == pytest.approx(18.36, abs=0.01)
    assert c["metrics"]["projected"]["iou"] > 0.82
    assert not c["metrics"]["projected"]["recovered"]
    assert c["metrics"]["alternative"]["recovered"]
    assert c["metrics"]["alternative"]["iou"] > 0.87
    for step in ("projected", "alternative"):
        assert views[step].equals(Polygon(c[step]))
        assert p.difference(views[step]).area < 1e-6
        for surface in (c["main"], *c["parts"]):
            assert Polygon(surface).difference(views[step]).area < 1.0e-6
    # Both projected corners lie at the endpoints of the same line.
    pts = np.array(views["alternative"].exterior.coords)
    a, b = map(np.asarray, [t["inferred"] for t in patches])
    assert any(
        np.allclose(x, a) and np.allclose(y, b) or np.allclose(x, b) and np.allclose(y, a)
        for x, y in zip(pts[:-1], pts[1:], strict=True)
    )


def test_227_winding_and_frame_independence():
    _, p, rgb, off, g = example()
    out = envelopes(p, propose(p, rgb, off, g))
    move = np.array([-9.0, 17.0])
    rev = translate(Polygon(p.exterior.coords[::-1]), *move)
    shifted = envelopes(rev, propose(rev, rgb, off - move, g))
    for key in out:
        assert translate(out[key], *move).hausdorff_distance(shifted[key]) < 1e-6


def test_no_corner_from_tree_alone_or_faint_geometry():
    _, p, rgb, off, g = example()
    p = translate(p, *off)
    lines = segments(rgb, g)
    assert not occluded_corners(p, rgb, g, lines[:0])
    assert not occluded_corners(p, np.zeros_like(rgb), g, lines)
    assert not occluded_corners(p, np.full_like(rgb, [30, 100, 30]), g, lines)
    assert not occluded_corners(p.buffer(-1).difference(p.buffer(-3)), rgb, g)
    # The partial upper return cannot trigger a projection on its own.
    missing = next(t for t in occluded_corners(p, rgb, g, lines) if t["status"] == "projected")
    fixed = p.union(Polygon(missing["ring"])).simplify(1.0e-8)
    assert not occluded_corners(fixed, rgb, g, lines)


def test_visible_setback_outside_nominal_edge_band_survives():
    group = read(OUT / "first-pass.json")["groups"]["confirmation"]
    bad = group["changes"][0]
    assert bad["id"].startswith("ID_7DD12CB9")
    row = next(r for _, r in roster("confirmation") if r["input"]["id"] == bad["id"])
    p, _, rgb, g, _ = survey(row)
    assert not occluded_corners(p, rgb, g)


def test_regression_counts_and_evidence():
    lock = read(OUT / "predictions.json")
    prev = read(BASE / "predictions.json")
    stats = read(OUT / "results.json")
    assert lock["base"] == digest(BASE / "predictions.json")
    assert len(prev["rows"]) == lock["count"] == 190
    assert stats["source"] == digest(OUT / "predictions.json")
    assert stats["references"] == digest(LOCAL / "local-labels.json")
    assert list(lock["changes"]) == [example()[0]["id"]]
    for k, v in stats["stats"].items():
        assert not v["alternative"]["worse"] and not v["projected"]["worse"]
        assert not v["alternative"]["falseAddition"]
        if k == "accepted":
            assert v["alternative"]["iou"] == 1.0 and v["projected"]["iou"] == 1.0
    check = read(OUT / "controls.json")["groups"]
    assert sum(v["roofs"] for v in check.values()) == 3319
    assert not any(v["changes"] for v in check.values())
    trials = [t for v in check.values() for t in v["trials"]]
    assert len(trials) == 4644
    assert sum(t["recovered"] for t in trials) > 379
    assert not any(t["extra"] > 0.01 for t in trials)


def test_visible_eave_can_complete_a_corner_on_another_roof():
    group = read(OUT / "controls.json")["groups"]["unseen"]
    success = next(t for t in group["trials"] if t["recovered"])
    row = next(r for _, r in roster("unseen") if r["input"]["id"] == success["id"])
    p, _, rgb, g, _ = survey(row)
    assert not occluded_corners(p, rgb, g)
    trials = list(clipped_trials(p, rgb, g))
    result = next(t for t in trials if t["vertex"] == success["vertex"])
    assert result["recovered"] and result["extra"] < 0.01
