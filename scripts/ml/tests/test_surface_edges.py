"""Fixed regression examples. Reference geometry is only used after inference."""

import cv2
import numpy as np
import pytest
from scripts.ml import roof_surface_edges as model
from scripts.ml.training import check_surface_edges as run
from shapely import Polygon, from_wkt


@pytest.fixture(scope="module")
def models():
    return model.load()


def frame(group, index):
    for j in run.jobs(group):
        items, near, folder = run.data.inputs(j)
        if index >= len(items):
            index -= len(items)
            continue
        a = items[index]
        rgb = cv2.imread(str(folder / (a["uid"] + ".png")))[:, :, ::-1].copy()
        args = dict(
            surface=run.data.raster(j[-1]),
            origin=run.data.collected(j)[index]["origin"],
            neighbours=near[a["uid"]],
        )
        return from_wkt(a["p"]), rgb, args
    raise IndexError(index)


def test_shadow_is_not_an_open_joint():
    c = np.full((4, 25, 33, 3), 154, np.float32)
    h = np.zeros(c.shape[:3], np.float32)
    c[3, :, 16:] = 26
    assert not model.separated(dict(cues=model.filters.profile(c, h)[0]))
    c[3, :, 19:] = 158
    assert model.separated(dict(cues=model.filters.profile(c, h)[0]))


def test_single_signal_does_not_tilt_an_edge():
    score = np.zeros((4, 25, 17))
    for i, t in enumerate(model.filters.T):
        score[0, i, round(8 + 10 * (t - 0.5))] = 1
    assert model.filters.estimate(score, score * 0, score) is None
    assert model.filters.estimate(score, score[:, :, ::-1], score) is None
    assert model.filters.estimate(score, score, score) is not None
    score[:, :8] = 0
    assert model.filters.estimate(score, score, score) is None


@pytest.mark.parametrize(
    "group,index",
    [("surfaceTowns", 1983), ("surfaceTowns", 3154), ("surfaceTowns", 1029), (run.NAME, 939)],
)
def test_replay(group, index, models):
    p, rgb, args = frame(group, index)
    before = rgb.copy()
    out = model.propose(p, rgb, 0.125, models, **args)
    q = out["footprintReview"]
    assert q["review"] and not q["confirmed"] and not out["accepted"]
    assert Polygon(q["outline"]).is_valid and p.difference(Polygon(q["outline"])).area < 1e-5
    expected = run.read(run.OUT / (group + ".json"))[str(index)]["change"]
    np.testing.assert_allclose(q["part"], expected["part"])
    np.testing.assert_array_equal(rgb, before)
    if index == 1983:
        left, right = q["frontChangeM"]
        assert left > 0.25 and right < -0.25 and min(q["sideChangeM"]) < -0.35
    if index == 3154:
        assert q["support"] == "ambiguous parent" and q["clearanceM"] > 2


@pytest.mark.parametrize("index", [400, 973])
def test_low_drop_kept_unassigned(index, models):
    p, rgb, args = frame(run.NAME, index)
    out = model.propose(p, rgb, 0.125, models, **args)
    q = out["sectionReview"]
    assert not out.get("footprintReview") and not out["accepted"]
    assert "outline" not in q and q["relation"] == "unresolved"
    assert q["stepM"] < 3 and not q["confirmed"]


def test_previous_false_join_and_shared_strip(models):
    for group, index in [("shelter", 709), ("sectionCheck", 8)]:
        p, rgb, args = frame(group, index)
        out = model.propose(p, rgb, 0.125, models, **args)
        assert not out.get("footprintReview") and not out["accepted"]


def test_parent_seam_and_existing_decisions(models):
    p, rgb, kw = frame("surfaceTowns", 3154)
    q = run.read(run.OUT / "surfaceTowns.json")["3154"]["change"]
    n = Polygon(q["part"])
    for args in [
        {"seams": (n.boundary,)},
        {"neighbours": [n]},
        {"surface": None},
        {"protected": True},
        {"incomplete": True},
        {"neighbours": None},
    ]:
        current = kw | args
        new = model.propose(p, rgb, 0.125, models, **current) or {}
        assert (new.get("footprintReview") or {}).get("source") != "filtered surface"
    fake = dict(q, source="height component", confirmed=True)
    assert model.revise(fake, [], [], [], 0) is None


def test_separate_training_and_frozen_comparison():
    for split in run.GROUPS:
        with pytest.raises(ValueError, match="Training and validation only"):
            run.trainer.collect(split)
    run.verify()
    report = run.read(run.OUT / "report.json")
    assert report["stamp"] == run.last.digest(run.LOCK)
    assert report["fresh"]["tiles"] == 16
    assert report["fresh"]["level"]["n"] == 91
    assert report["fresh"]["intact"]["n"] == 1126
    for name in run.COHORTS:
        value = report[name]
        for kind in ("level", "intact"):
            a, b = value[kind]["before"], value[kind]["after"]
            assert a["false"] >= b["false"] and not b["neighbour"] and not b["worse"]
        assert value["level"]["before"]["misses"] >= value["level"]["after"]["misses"]
