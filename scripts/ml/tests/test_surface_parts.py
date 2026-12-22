"""Behavioural checks for photo registration, surface fitting and unassigned covers."""

import cv2
import numpy as np
import pytest
from scripts.ml import roof_surface_parts as candidate
from scripts.ml.training import check_surface_parts as run
from shapely import Polygon, box, from_wkt


@pytest.fixture(scope="module")
def models():
    return candidate.load()


def frame(g, i):
    for j in run.bank.jobs(g):
        items, near, folder = run.data.inputs(j)
        if i >= len(items):
            i -= len(items)
            continue
        a = items[i]
        rgb = cv2.imread(str(folder / (a["uid"] + ".png")))[:, :, ::-1].copy()
        return (
            from_wkt(a["p"]),
            rgb,
            dict(
                surface=run.data.raster(j[-1]),
                origin=run.data.collected(j)[i]["origin"],
                neighbours=near[a["uid"]],
            ),
        )
    raise IndexError(i)


def test_register_only_on_opposite_walls():
    z = np.zeros((270, 270), dtype=np.float32)
    p = box(70, 80, 190, 182)
    z[72:175, 74:195] = 6.0
    aligned, delta = candidate.detector.register(p, z, 0.125)
    # An ideal discontinuity gives four equal responses across the 0.5 m
    # difference stencil. The nearest-to-zero tie break can lose half a cell.
    np.testing.assert_allclose(delta, [0.5, -1], atol=0.25)
    assert aligned[82, 73] == 6 and aligned[79, 45] == 0
    # Measure the tighter target separately after the actual 0.5 m -> 0.125 m
    # registration path. Ground truth is unchanged.
    raw = cv2.resize(z, (68, 68), interpolation=cv2.INTER_AREA)
    sample = cv2.resize(raw, (270, 270), interpolation=cv2.INTER_LINEAR)
    aligned, delta = candidate.detector.register(p, sample, 0.125)
    np.testing.assert_allclose(delta, [0.5, -1], atol=0.15)
    assert aligned[95, 90] > 5.99 and aligned[79, 45] == 0
    # Remove two sides and leave one long, bright height discontinuity.
    z[:] = 0
    z[:175] = 6
    original, delta = candidate.detector.register(p, z, 0.125)
    assert original is z
    np.testing.assert_array_equal(delta, [0, 0])


def test_surface_without_wall_or_map():
    z = np.zeros((280, 280), dtype=np.float32)
    z[120:164, 80:140] = 3
    parts = list(candidate.detector.components(z, 0.125))
    assert parts and max(a for _, a, _ in parts) > 20
    p = box(80, 55, 140, 120)
    rgb = np.zeros((*z.shape, 3), "u1")
    assert not candidate.detector.detect(p, rgb, 0.125, z, None)
    assert not candidate.detector.detect(p, rgb, 0.125, None, [])
    assert not candidate.detector.detect(p, rgb, 0.125, np.full_like(z, np.nan), [])
    assert not candidate.detector.detect(p, rgb, 0.125, np.zeros_like(z), [])


@pytest.mark.parametrize("index,label", [(179, "independent surface"), (680, "pitched infill")])
def test_replay_of_first_misses(index, label, models):
    p, rgb, kw = frame("sectionRest", index)
    z = candidate.detector.runs.wall.grid(rgb, 0.125, kw["surface"], kw["origin"], 0.5)
    assert not candidate.detector.runs.candidates(p, rgb, 0.125, z, kw["neighbours"])
    out = candidate.propose(p, rgb, 0.125, models, **kw)
    assert not out["accepted"]
    draft = out["footprintReview"]
    assert draft["support"] == label and draft["review"] and not draft["confirmed"]
    expected = run.read(run.OUT / "sectionRest.json")[str(index)]["draft"]
    np.testing.assert_allclose(draft["outline"], expected["outline"])
    assert Polygon(draft["outline"]).covers(p.buffer(-1e-5))
    assert all(Polygon(draft["part"]).distance(n) * 0.125 > 1.25 for n in kw["neighbours"])
    if index == 179:
        assert -1.25 < draft["alignmentM"][1] < -1
        assert not list(candidate.detector.adjacent(p, z, 0.125))
    else:
        assert min(draft["edgeSupport"]) == 0


@pytest.mark.parametrize(
    "index,reason", [(8, "possible shared driveway cover"), (33, "check shallow cover")]
)
def test_shared_and_shallow_stay_unassigned(index, reason, models):
    p, rgb, kw = frame("sectionCheck", index)
    out = candidate.propose(p, rgb, 0.125, models, **kw)
    q = out["sectionReview"]
    assert not out["accepted"] and not out.get("footprintReview")
    assert q["relation"] == "unresolved" and not q["confirmed"]
    assert q["reason"] == reason and "outline" not in q
    assert Polygon(q["part"]).is_valid


def test_protected_or_divided_footprint(models):
    p, rgb, kw = frame("sectionRest", 179)
    draft = run.read(run.OUT / "sectionRest.json")["179"]["draft"]
    n = Polygon(draft["part"])
    for arg in (
        dict(surface=None),
        dict(neighbours=None),
        dict(protected=True),
        dict(incomplete=True),
        dict(scope="level"),
        dict(neighbours=[n]),
        dict(seams=[n]),
    ):
        out = candidate.propose(p, rgb, 0.125, models, **dict(kw, **arg)) or {}
        assert not out.get("footprintReview")
        assert not out.get("sectionReview")


def test_retains_prior_draft(models):
    p, rgb, kw = frame("eaveTransfer", 38)
    result = candidate.propose(p, rgb, 0.125, models, **kw)
    assert result["footprintReview"]["support"] == "driveway"


def test_reference_boundary_and_denominators():
    run.verify()
    scores = run.read(run.OUT / "report.json")
    assert scores["stamp"] == run.digest(run.LOCK)
    assert scores["replay"]["missingCandidate"]["n"] == 43
    assert scores["replay"]["level"]["before"]["misses"] == 74
    assert scores["replay"]["level"]["after"]["misses"] < 74
    for g in run.COHORTS:
        for kind in ["intact", "level"]:
            r = scores[g][kind]
            assert r["after"]["neighbour"] == 0
            assert r["before"]["changed"] <= r["after"]["changed"]
    assert scores["unseen"]["level"]["n"] == 235
    assert scores["unseen"]["intact"]["n"] == 3558


def test_no_training_on_holdouts():
    from scripts.ml.training import train_surface_parts as fit

    for group in run.GROUPS:
        with pytest.raises(ValueError, match="Training and calibration"):
            fit.collect(group)


def test_future_overlap_and_shortlist():
    scores = run.read(run.OUT / "report.json")
    for group in ("replay", "unseen", "archive"):
        cohort = scores[group]
        assert cohort["level"]["after"]["iou"] >= cohort["level"]["before"]["iou"]
        assert cohort["level"]["after"]["misses"] < cohort["level"]["before"]["misses"]
        for kind in ("level", "intact"):
            assert cohort[kind]["after"]["false"] <= cohort[kind]["before"]["false"]
            assert not cohort[kind]["after"]["worse"]


def test_shadow_recovery_in_new_town(models):
    p, rgb, kw = frame("surfaceTowns", 1983)
    out = candidate.propose(p, rgb, 0.125, models, **kw)
    draft = out["footprintReview"]
    assert not out["accepted"] and draft["review"] and not draft["confirmed"]
    assert draft["source"] == "height component"
    expected = run.read(run.OUT / "surfaceTowns.json")["1983"]["draft"]
    np.testing.assert_allclose(draft["outline"], expected["outline"])
