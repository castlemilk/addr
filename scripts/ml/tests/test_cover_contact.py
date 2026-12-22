"""Retain the two useful drafts, the counterexample and the non-release decision."""

import csv

import numpy as np
import pytest
from scripts.ml import roof_cover_contact as model
from scripts.ml.tests.test_surface_edges import frame
from scripts.ml.training import audit_cover_contact as audit
from scripts.ml.training import freeze_cover_contact as run
from scripts.ml.training import preview_cover_contact as preview
from shapely import Polygon


@pytest.fixture(scope="module")
def models():
    return model.load()


@pytest.mark.parametrize("index", [400, 973])
def test_low_cover_is_an_unconfirmed_draft_only(index, models):
    p, rgb, args = frame("surfaceEdges", index)
    pixels = rgb.copy()
    old = model.parent.propose(p, rgb, 0.125, models[0], **args)
    assert old["sectionReview"]["stepM"] < 3 and not old.get("footprintReview")
    result = preview.propose(p, rgb, 0.125, models, **args)
    q = result["footprintReview"]
    assert q["review"] and not q["confirmed"] and q["level"] == "unverified"
    assert not result.get("accepted") and not result.get("sectionReview")
    assert q["source"] == model.SOURCE
    assert Polygon(q["outline"]).is_valid and p.difference(Polygon(q["outline"])).area < 1e-5
    saved = run.read(run.OUT / "surfaceEdges.json")[str(index)]["corroborated"]
    np.testing.assert_allclose(q["part"], saved["part"])
    np.testing.assert_array_equal(rgb, pixels)


def test_reject_contact_with_existing_decision():
    for attr in ["accepted", "wallReview", "footprintReview", "separateCovers"]:
        assert not model.available({attr: {"confirmed": True}})
    assert not model.available(dict(sectionReview=dict(confirmed=True)))
    with pytest.raises(ValueError):
        model.decide([], [], {}, (None, {}, {}), "unexpected")


def test_protected_and_missing_evidence(models):
    p, rgb, kw = frame("surfaceEdges", 400)
    wall = Polygon(run.read(run.OUT / "surfaceEdges.json")["400"]["corroborated"]["part"])
    for mask in [
        dict(protected=True),
        dict(incomplete=True),
        dict(neighbours=None),
        dict(seams=[wall.boundary]),
        dict(neighbours=[wall]),
        dict(surface=None),
        dict(origin=None),
        dict(origin=(np.nan, 1)),
        dict(spacing=0),
        dict(origin=[]),
    ]:
        args = kw | mask
        for mode in ["contact", "corroborated"]:
            result = preview.propose(p, rgb, 0.125, models, mode=mode, **args) or {}
            assert (result.get("footprintReview") or {}).get("source") != model.SOURCE
    kw.pop("origin")
    result = preview.propose(p, rgb, 0.125, models, **kw)
    kw.pop("surface")
    assert run.footprint(result) == run.footprint(
        model.parent.propose(p, rgb, 0.125, models[0], **kw)
    )


@pytest.mark.parametrize(
    "group,index", [("shelter", 709), ("sectionCheck", 8), ("surfaceTowns", 1983)]
)
def test_preserves_previous_geometry(group, index, models):
    p, rgb, kw = frame(group, index)
    old = model.parent.propose(p, rgb, 0.125, models[0], **kw)
    for mode in ["contact", "corroborated"]:
        result = model.propose(p, rgb, 0.125, models, mode=mode, **kw)
        assert run.footprint(result) == run.footprint(old)


def test_no_leakage_or_refit():
    for g in run.GROUPS:
        with pytest.raises(ValueError, match="Development only"):
            run.train.collect(g)
    for g in (*run.GROUPS, "validation"):
        with pytest.raises(ValueError, match="Only augment"):
            run.profiles.augment((g,), None, None, None, None, None, None)
    with pytest.raises(ValueError, match="Preserve locked run"):
        run.train.train()


def test_full_depth_separates_two_roofs_from_a_single_step():
    grid = np.zeros((160, 160), dtype="f4")
    grid[:30] = 7
    grid[30:110] = 3
    box = [(20, 30), (20, 110), (100, 110), (100, 30)]
    continuous = audit.depth_profile(grid, box, 0.125)
    grid[33:80] = 0.6
    broken = audit.depth_profile(grid, box, 0.125)
    assert continuous["length"] == broken["length"] == 10
    assert continuous["m"][14] == 3 and broken["m"][14] == pytest.approx(0.6)
    assert continuous["m"][40] == broken["m"][40] == 3
    assert audit.depth_profile(grid, [(0, 1), (0, 10), (2, 10), (2, 1)], 0.125) is None


def test_replay_admission_requires_gain_and_no_losses():
    trial = dict(misses=2, newFalse=0, lost=0, joins=0)
    comparison = dict(before=dict(misses=3), draft=trial)
    assert not audit.decision(comparison, comparison, "draft")
    for field in ("newFalse", "lost", "joins"):
        worse = dict(comparison, draft={**trial, field: 1})
        assert audit.decision(comparison, worse, "draft") == ["replay " + field + " 1"]
    assert audit.decision(dict(comparison, before=trial), comparison, "draft")


def test_intact_counterexample_blocks_adoption(models):
    # A correct use hint is insufficient. The reference excludes this grey strip.
    p, rgb, args = frame("sectionCheck", 70)
    output = model.propose(p, rgb, 0.125, models, **args)
    assert not output["accepted"]
    assert output["footprintReview"]["review"]
    assert output["footprintReview"]["source"] == model.SOURCE
    run.verify()
    report = run.read(run.OUT / "report.json")
    assert report["stamp"] == run.digest(run.LOCK)
    assert report["earlier"]["corroborated"]["newFalse"] == 1
    assert (
        report["previous"]["corroborated"]["misses"] == report["previous"]["before"]["misses"] - 2
    )
    assert report["new"]["corroborated"] == report["new"]["before"]
    with (run.OUT / "scores.csv").open() as f:
        rows = list(csv.DictReader(f))
    bad = [r for r in rows if r["corroborated_false"] == "True" and r["before_false"] == "False"]
    assert [(r["uid"][3:11], r["kind"]) for r in bad] == [("6A88A92B", "intact")]
    assert all(r["corroborated_neighbour"] == "False" for r in rows)
