"""Re-run real source images and test the revised outline and clearance on both sides."""

import cv2
import numpy as np
import pytest
from scripts.ml import roof_return_detector as detector
from scripts.ml.training.collect_return_profiles import DEV, PAST, records
from scripts.ml.training.contact_heights import ORIGINS, SOURCES
from scripts.ml.training.judge_return_drawings import check
from scripts.ml.training.lower_section_neighbours import exclusions
from scripts.ml.training.reserve_lower_ends import DEST, GROUPS, PREVIOUS, WORK, prev, read
from scripts.ml.training.train_lower_returns import raster
from shapely import LineString, Polygon, from_wkt


@pytest.fixture(scope="module")
def model():
    return detector.load()


def scene(index):
    r = records("survey")[0][index]
    uid = r["uid"]
    photo = read(prev.bank.WORK / "survey-images.json")["photos"][uid]
    rgb = cv2.imread(photo["path"])[:, :, ::-1].copy()
    loc = read(ORIGINS / (photo["tile"] + ".json"))[uid]
    grid = raster(read(SOURCES)["tiles"][photo["tile"]])
    return (
        r,
        from_wkt(r["p"]),
        rgb,
        dict(
            neighbours=exclusions("survey")[uid],
            surface=grid,
            origin=np.asarray(loc["lo"]) * r["g"],
        ),
    )


@pytest.mark.parametrize(
    "index,expected", [(1174, "refit"), (40, "complete"), (196, "complete"), (943, "separate")]
)
def test_live_with_clearance(model, index, expected):
    r, p, rgb, ctx = scene(index)
    result = detector.propose(p, rgb, r["g"], model, **ctx)
    stored = read(WORK / "survey-endpoints.json")[str(index)]["fitted"]
    if expected == "separate":
        assert not result["accepted"] and result["draft"]
        np.testing.assert_allclose(
            result["separate"]["part"], stored["separate"]["part"], atol=1e-4
        )
        return
    assert result["decision"] == expected
    assert result["accepted"]["review"] and not result["draft"]
    ring = result["accepted"]["part"]
    np.testing.assert_allclose(ring, stored["pick"]["part"], atol=1e-4)
    assert p.difference(Polygon(result["accepted"]["outline"])).area < 1e-6
    assert all(Polygon(ring).distance(o) * r["g"] > 1.25 for o in ctx["neighbours"])
    if index == 1174:
        assert result["shift"] == pytest.approx([1.7, 0, 0])
        # Only the moved side touches this invented seam. Keep the original eave.
        side = LineString(ring[:2])
        assert not side.intersects(Polygon(r["ring"]))
        for opts in (dict(seams=[side]), dict(neighbours=[side.buffer(0.1)])):
            fit = detector.ev.evidence(
                p,
                r["edge"],
                r["ring"],
                rgb,
                r["g"],
                ctx["surface"],
                ctx["origin"],
                0.5,
                model[1],
                opts.get("neighbours", []),
                opts.get("seams", ()),
            )
            assert fit is None


def test_no_new_joins_without_map_or_grid(model):
    r, p, rgb, ctx = scene(1174)
    for options in [
        dict(neighbours=ctx["neighbours"]),
        dict(ctx, incomplete=True),
        dict(ctx, neighbours=None),
    ]:
        a = detector.previous.propose(p, rgb, r["g"], model[0], **options)
        b = detector.propose(p, rgb, r["g"], model, **options)
        assert (
            a["decision"] == b["decision"]
            and b["accepted"] == a["accepted"]
            and "separate" not in b
        )
    assert detector.propose(p, rgb, r["g"], model, **ctx, protected=True) is None
    assert detector.propose(p, rgb, r["g"], model, **ctx, scope="unit") is None


def test_separation_and_outcomes():
    seen = set()
    for g in (*DEV, *PAST, *GROUPS):
        if g not in DEV:
            check(g)
        ids = {r["uid"] for r in records(g)[0]}
        assert seen.isdisjoint(ids)
        seen.update(ids)
    assert (
        read(DEST / "predictions.json")["changes"] == read(PREVIOUS / "predictions.json")["changes"]
    )
    scores = read(DEST / "local.json")["scores"]
    assert len(scores) == 190 and all(r["metrics"]["new"] == r["metrics"]["prior"] for r in scores)
    assert {
        r["code"]: r["metrics"]["new"]["iou"] for r in scores if r["code"] in ("227", "238")
    } == pytest.approx({"227": 0.8264, "238": 0.911605}, abs=1e-5)
    sets = read(DEST / "trial" / "scores.json")
    assert sets["drafts"]["level"]["n"] == 23
    assert sets["drafts"]["level"]["fitted"]["recovered"] == 4
    confirm = read(DEST / "confirm" / "scores.json")["confirm"]
    assert confirm["level"]["fitted"]["misses"] == 210
    assert confirm["level"]["fitted"]["false"] == 1 and confirm["intact"]["fitted"]["false"] == 4
    for s in [*sets.values(), confirm]:
        assert all(z["fitted"]["neighbour"] == 0 for z in s.values())


def test_shared_wall_retains_baseline_and_dark_join_is_held():
    rows, base = records("trial")
    stored = read(WORK / "trial-endpoints.json")
    for key in ("F74D4422", "281E6199", "8FCA62C2"):
        i = next(i for i, r in enumerate(rows) if r["uid"][3:11] == key and str(i) in stored)
        assert stored[str(i)]["isolated"] is False
        assert "fitted" not in stored[str(i)]
    assert "533" not in read(WORK / "repeat-endpoints.json")
