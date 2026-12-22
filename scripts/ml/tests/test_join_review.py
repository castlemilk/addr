"""Replay live inferences on the source pixels, including protected and ambiguous joins."""

import cv2
import numpy as np
import pytest
from scripts.ml import (
    roof_contact_review as detector,
)
from scripts.ml import (
    roof_cover_extension as extra,
)
from scripts.ml import (
    roof_wall_sections as wall,
)
from scripts.ml.training.freeze_join_review import CHIPS, DEST, OUT, G, inputs, raster, read, src
from scripts.ml.training.score_join_review import check
from shapely import Polygon, from_wkt


@pytest.fixture(scope="module")
def models():
    return detector.load()


def scene(g, i):
    for job, (_, items, others, _) in zip(src.jobs(g), inputs(DEST / g), strict=True):
        if i >= len(items):
            i -= len(items)
            continue
        b = src.collected(job)[i]
        r = items[i]
        uid = r["uid"]
        assert b["uid"] == uid
        rgb = cv2.imread(str(CHIPS / (uid + ".png")))[:, :, ::-1].copy()
        return (
            from_wkt(r["p"]),
            rgb,
            dict(neighbours=others[uid], surface=raster(job[-1]), origin=b["origin"]),
        )
    raise KeyError(i)


@pytest.mark.parametrize(
    ("g", "i"),
    [
        ("wall", 54),
        ("wall", 113),
        ("wall", 140),
        ("wall", 178),
        ("abut", 114),
        ("offset", 96),
        ("outer", 518),
        ("oblique", 202),
    ],
)
def test_live_review_reloads(g, i, models):
    p, rgb, ctx = scene(g, i)
    r = detector.propose(p, rgb, G, models, **ctx)
    frozen = read(OUT / (g + "-drawings.json"))[str(i)]["proposed"]
    assert r["accepted"] is None
    pick = r["wallReview"]
    np.testing.assert_allclose(pick["outline"], frozen["outline"], atol=1e-4, rtol=0)
    assert pick["review"] and pick["level"] == "unverified"
    assert p.difference(Polygon(pick["outline"])).area < 1e-5
    assert all(Polygon(pick["part"]).distance(z) * G > 1.25 for z in ctx["neighbours"])
    if pick.get("corroborated"):
        assert r["separate"]["level"] == "unverified" and r["hold"] == "below acceptance"
    if i == 114:
        assert r["straightReview"]["review"]
        assert Polygon(pick["part"]).area > Polygon(r["straightReview"]["part"]).area
    if g == "wall" and i == 178:
        z = wall.grid(rgb, G, ctx["surface"], ctx["origin"], 0.5)
        add = extra.extend(rgb, z, G, pick, ctx["neighbours"])
        assert add["review"] and add["area"] == pytest.approx(14.775, abs=0.01)
        assert not extra.extend(rgb, None, G, pick, ctx["neighbours"])
        assert not extra.extend(rgb, z, G, pick, [Polygon(add["part"])])
        assert not extra.extend(rgb, z, G, pick, ctx["neighbours"], [Polygon(add["part"])])


def test_driveway_and_missing_context(models):
    p, rgb, ctx = scene("outer", 66)
    r = detector.propose(p, rgb, G, models, **ctx)
    assert not r["accepted"] and not r.get("wallReview")
    p, rgb, ctx = scene("wall", 113)
    for opts in (
        dict(protected=True),
        dict(incomplete=True),
        dict(neighbours=None),
        dict(surface=None),
        dict(scope="level"),
    ):
        assert "wallReview" not in (detector.propose(p, rgb, G, models, **dict(ctx, **opts)) or {})


def test_protections_and_split():
    check()
    records = read(OUT / "local.json")["scores"]
    assert len(records) == 190 and all(
        r["metrics"]["prior"] == r["metrics"]["new"] for r in records
    )
    assert {
        r["code"]: round(r["metrics"]["new"]["iou"] * 100, 2)
        for r in records
        if r["code"] in ("227", "238")
    } == {"227": 82.64, "238": 91.16}
    training = read(OUT / "fit.json")
    uids = set(training["roofs"])
    for g in ("abut", "offset"):
        for t, entries, _, _ in inputs(DEST / g):
            assert t not in training["tiles"]
            fresh = {a["uid"] for a in entries}
            assert fresh.isdisjoint(uids)
            uids.update(fresh)
    assert not detector.candidates(None, [], 1, None, [], [], [], dict())
    assert not extra.agreement(None, None)
