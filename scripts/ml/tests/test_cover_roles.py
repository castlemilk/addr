"""Recovery, blocked joins, detached objects, frozen replay and persistence."""

from contextlib import nullcontext

import cv2
import numpy as np
import pytest
from scripts.ml import roof_cover_layers as model
from scripts.ml import roof_cover_route as routing
from scripts.ml.training import check_cover_layers as run
from scripts.ml.training.collect_cover_options import old
from scripts.ml.training.reserve_contact_check import read
from scripts.ml.training.reserve_cover_roofs import OUT as first
from shapely import Polygon, box, from_wkt


@pytest.fixture(scope="module")
def models():
    return model.load()


def case(group, index):
    with run.active() if group == run.NAME else nullcontext():
        for job, items, near in run.data.frames(group):
            if index >= len(items):
                index -= len(items)
                continue
            row = items[index]
            uid = row["uid"]
            b = old.prior.src.collected(job)[index]
            assert uid == b["uid"]
            rgb = cv2.imread(str(old.prior.CHIPS / (uid + ".png")))[:, :, ::-1].copy()
            return (
                from_wkt(row["p"]),
                rgb,
                dict(surface=old.prior.raster(job[-1]), neighbours=near[uid], origin=b["origin"]),
            )
    raise IndexError(index)


@pytest.mark.parametrize(
    "group,key",
    [
        ("veranda", 2886),
        ("veranda", 665),
        ("veranda", 3806),
        ("veranda", 1850),
        ("covers", 524),
        ("covers", 1645),
        ("covers", 1451),
        ("shelter", 928),
        ("shelter", 219),
        ("shelter", 310),
        ("abut", 167),
    ],
)
def test_live_review(models, group, key):
    p, rgb, kw = case(group, key)
    out = model.propose(p, rgb, 0.125, models, **kw)
    target = read(run.OUT / (group + ".json"))[str(key)]
    assert not out.get("accepted")
    draft = out.get("footprintReview")
    assert bool(draft) == bool((target["layers"] or {}).get("parts"))
    if draft:
        assert draft["review"] and draft["level"] == "unverified"
        np.testing.assert_allclose(draft["outline"], target["layers"]["outline"], rtol=0, atol=1e-4)
        shape = Polygon(draft["outline"])
        assert shape.is_valid and p.difference(shape).area < 1e-5
        assert all(shape.difference(p).intersection(q).area < 1e-5 for q in kw["neighbours"])
        if key == 2886:
            assert len(draft["parts"]) == 2 and out.get("wallReview")
            assert len({q["edge"] for q in draft["parts"]}) == 2
            assert Polygon(out["wallReview"]["outline"]).difference(shape).area < 1e-5
    other = out.get("separateCovers", [])
    assert len(other) == len(target["separate"])
    for q, expected in zip(other, target["separate"], strict=True):
        np.testing.assert_allclose(q["part"], expected["part"], atol=0.0001, rtol=0)
        assert q["possibleUse"] == expected["possibleUse"]
        assert q["relation"] == "unresolved" and "outline" not in q


def test_review_guards(models):
    p, rgb, kw = case("veranda", 2886)
    q = Polygon(read(run.OUT / "veranda.json")["2886"]["layers"]["parts"][1]["part"])
    for change in (
        dict(surface=None),
        dict(protected=True),
        dict(scope="level"),
        dict(incomplete=True),
        dict(neighbours=None),
        dict(seams=[q]),
        dict(neighbours=[q]),
    ):
        res = model.propose(p, rgb, 0.125, models, **dict(kw, **change)) or {}
        assert not res.get("footprintReview") and not res.get("separateCovers")
    r = read(run.OUT / "veranda.json")["2886"]["layers"]
    assert routing.assemble(p, r["parts"] * 2, 0.125) is None
    assert routing.assemble(p, [dict(r["parts"][0], clearance="close")], 0.125) is None
    assert not routing.companion(dict(r["parts"][1], height=12), r["parts"][0])


def test_detached_uses_are_only_questions(models):
    main = box(20, 30, 100, 100)
    patch = box(140, 140, 176, 176)
    network = models[1][1]
    rgb = np.full((240, 240, 3), [65, 140, 75], dtype="u1")
    rgb[140:177, 140:177] = 120
    hint = model.detached_hint(main, patch, rgb, 0.125, network)
    assert "gazebo" in hint["question"]
    assert hint["relation"] == "separate" and not hint["confirmed"] and "outline" not in hint
    assert model.detached_hint(main, box(105, 105, 140, 140), rgb, 0.125, network) is None
    assert model.detached_hint(main, box(0, 150, 45, 195), rgb, 0.125, network) is None
    hint = model.detached_hint(main, patch, np.full_like(rgb, 158), 0.125, network)
    assert "garage" in hint["question"] and not hint["confirmed"]


def test_provenance_and_regressions():
    run.check()
    meta = read(run.OUT / "report.json")
    assert meta["local"] == read(first / "report.json")["local"]
    for name in ("confirmation", "first", "replay", "earlier"):
        for side in ("level", "intact"):
            assert meta[name][side]["layers"]["neighbour"] == 0


def test_detached_review_has_no_house_edits():
    from pathlib import Path

    from scripts.ml.training import check_detached_covers as audit
    from scripts.ml.training.reserve_contact_check import digest

    report = read(run.OUT / "detached.json")
    assert report["script"] == digest(Path(audit.__file__))
    rows = report["records"]
    assert len(rows) == len({r["uid"] for r in rows}) == 1216
    assert sum(r["cohort"] == "small" for r in rows) == 317
    questions = [r for r in rows if "hint" in r]
    assert any("gazebo" in r["status"] for r in questions)
    assert any("garage" in r["status"] for r in questions)
    for r in questions:
        proposal = r["hint"]
        assert r["gap"] > 1.25 and proposal["relation"] == "separate"
        assert proposal["review"] and not proposal["confirmed"] and "outline" not in proposal
        assert Polygon(proposal["part"]).is_valid and 0 <= proposal["canopyScore"] <= 1
