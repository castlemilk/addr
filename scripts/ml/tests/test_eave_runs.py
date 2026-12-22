"""Review-only outputs from native aerials, refusal cases and locked score integrity."""

import numpy as np
import pytest
from scripts.ml import roof_eave_material as current
from scripts.ml import roof_eave_runs as runs
from scripts.ml.tests.test_cover_roles import case
from scripts.ml.training import check_eave_transfer as test
from shapely import Polygon, box


@pytest.fixture(scope="module")
def models():
    return current.rank.load()


def sample(g, i):
    with test.active(g):
        return case(g, i)


@pytest.mark.parametrize(
    "g,i,kind",
    [
        ("shelter", 928, "two walls"),
        ("shelter", 219, "continued cover"),
        ("covers", 1461, "two walls"),
        ("veranda", 3672, "continued draft"),
        ("eaves", 68, "aerial and height"),
        ("eaveTransfer", 817, "continued draft"),
    ],
)
def test_review_produces_saved_drawing(models, g, i, kind):
    p, rgb, ctx = sample(g, i)
    result = current.propose(p, rgb, 0.125, models, **ctx)
    assert not result.get("accepted")
    draft = result["footprintReview"]
    assert draft["level"] == "unverified" and draft["review"] and draft["support"] == kind
    full = Polygon(draft["outline"])
    assert full.is_valid and not full.interiors and p.difference(full).area < 1e-5
    assert all(
        Polygon(q["part"]).intersection(Polygon(draft["part"])).area < 1e-5
        for q in result.get("separateCovers", [])
    )
    frozen = test.read(test.OUT / (g + ".json"))[str(i)]["final"]
    np.testing.assert_allclose(frozen["outline"], draft["outline"], atol=1e-5, rtol=0)


def test_real_rejections(models):
    p, rgb, ctx = sample("shelter", 928)
    patch = Polygon(test.read(test.OUT / "shelter.json")["928"]["final"]["part"])
    for change in (
        {"neighbours": [patch]},
        {"seams": [patch]},
        {"surface": None},
        {"protected": True},
        {"scope": "level"},
        {"incomplete": True},
    ):
        out = current.propose(p, rgb, 0.125, models, **dict(ctx, **change)) or {}
        assert not out.get("footprintReview")
    for g, i in [("shelter", 273), ("eaves", 191), ("sidewalls", 56)]:
        p, rgb, ctx = sample(g, i)
        out = current.propose(p, rgb, 0.125, models, **ctx) or {}
        assert not out.get("footprintReview")


def test_height_changes_and_plain_ground():
    p = box(100, 100, 190, 190)
    z = np.zeros((320, 320), "f4")
    z[100:190, 100:190] = 7
    rgb = np.full((320, 320, 3), 110, "u1")
    assert not runs.candidates(p, rgb, 0.125, z, [])
    z[125:224, 190:236] = 3
    ok = runs.candidates(p, rgb, 0.125, z, [])
    assert any(q["run"] > 3 and Polygon(q["outline"]).covers(box(205, 198, 220, 210)) for q in ok)
    assert not runs.candidates(p, rgb, 0.125, z, [box(236, 125, 278, 200)])
    assert not runs.candidates(p, rgb, 0.125, z, None)
    z[126, 192] = np.nan
    assert not runs.candidates(p, rgb, 0.125, z, [])


def test_preservation_and_metrics():
    test.verify()
    report = test.read(test.OUT / "report.json")
    assert report["local"] == test.read(test.first.old.OUT / "report.json")["local"]
    assert report["last"]["level"]["final"]["misses"] < report["last"]["level"]["before"]["misses"]
    for k in test.COHORTS:
        for population in ("level", "intact"):
            assert not report[k][population]["final"]["neighbour"]
