"""Confirm the archived decisions with live geometry, fail-closed checks and untouched inputs."""

import numpy as np
import pytest
from scripts.ml import roof_section_planes as final
from scripts.ml.tests.test_cover_roles import case
from scripts.ml.training import check_section_planes as trial
from shapely import Polygon


@pytest.fixture(scope="module")
def models():
    return final.roles.load()


def sample(group, index):
    with trial.active(group):
        return case(group, index)


@pytest.mark.parametrize(
    "group,index,expected",
    [
        ("eaveTransfer", 38, "driveway"),
        ("eaveTransfer", 123, "offset driveway"),
        ("eaveTransfer", 456, "full wall"),
        ("sectionRoles", 60, "sloping wing"),
        ("sectionRoles", 92, "corner return"),
        ("covers", 583, "wide return"),
        ("offset", 14, "wide return"),
        ("shelter", 928, "two walls"),
        ("eaveTransfer", 817, "continued draft"),
    ],
)
def test_proposals_match_live_inputs(group, index, expected, models):
    p, rgb, context = sample(group, index)
    frozen = trial.read(trial.OUT / (group + ".json"))[str(index)]["planes"]
    result = final.propose(p, rgb, 0.125, models, **context)
    assert not result["accepted"]
    draft = result["footprintReview"]
    assert draft["support"] == expected and draft["review"] and draft["level"] == "unverified"
    np.testing.assert_allclose(draft["outline"], frozen["outline"], atol=1e-5, rtol=0)
    full = Polygon(draft["outline"])
    assert full.is_valid and not full.interiors and p.difference(full).area < 1e-5
    assert all(Polygon(draft["part"]).distance(n) * 0.125 > 1.25 for n in context["neighbours"])
    if expected == "sloping wing":
        assert draft["slope"] < 0 and draft["planeSupport"] > 0.85
        assert result["supportingCovers"] and not result.get("separateCovers")
    if expected == "full wall":
        assert min(draft["cornerCutsM"]) > 0 and len(draft["part"]) >= 7


def test_single_bay_stays_a_question(models):
    p, rgb, context = sample("sectionRoles", 266)
    earlier = final.roles.propose(p, rgb, 0.125, models, **context)
    now = final.propose(p, rgb, 0.125, models, **context)
    assert earlier["footprintReview"]["support"] == "driveway"
    assert not now.get("footprintReview") and not now["accepted"]
    assert now["sectionReview"]["relation"] == "unresolved"
    assert now["sectionReview"]["possibleUse"] == "garage or carport"
    assert not now["sectionReview"]["confirmed"]
    assert now["sectionReview"]["part"] == earlier["footprintReview"]["part"]


def test_shadows_and_gaps(models):
    p, rgb, kw = sample("eaveTransfer", 495)
    out = final.propose(p, rgb, 0.125, models, **kw)
    assert out["sectionReview"]["reason"] == "check exposed ends"
    assert not out.get("footprintReview")
    p, rgb, kw = sample("eaveTransfer", 38)
    area = Polygon(trial.read(trial.OUT / "eaveTransfer.json")["38"]["planes"]["part"])
    for delta in (
        dict(neighbours=[area]),
        dict(seams=[area]),
        dict(surface=None),
        dict(protected=True),
        dict(scope="level"),
        dict(incomplete=True),
        dict(neighbours=None),
    ):
        out = final.propose(p, rgb, 0.125, models, **dict(kw, **delta)) or {}
        assert not out.get("footprintReview") and not out.get("sectionReview")


def test_real_gap_cannot_be_filled():
    m = dict(
        gap=0.3,
        step=3,
        flat=1.0,
        green=0.0,
        sides=[1.0] * 3,
        shared=7.0,
        contact=1.0,
        extraCorners=2,
    )
    assert final.roles.route(dict(x=[1.0] * 204), m) is None
    assert not final.possible(dict(x=[1.0] * 204), m, 1.0, 0.35)


def test_no_corner_cut_from_colour_or_one_displaced_edge():
    im = np.full((130, 130, 3), 180, "u1")
    y, x = np.indices(im.shape[:2])
    im[x + y < 95] = 0
    z = np.full(im.shape[:2], 4.0, "f4")

    def estimate():
        return final.roles.context.cutback(
            im, z, 0.125, np.array([40.0, 40.0]), np.array([1.0, 0]), np.array([0.0, 1.0]), 4.0, 2.3
        )

    assert estimate() == 0
    z[x < 47] = 0
    assert estimate() == 0
    z[:] = 4.0
    z[x + y < 95] = 0
    assert estimate() > 1


def test_lock_and_overlap_protection():
    trial.verify()
    scores = trial.read(trial.OUT / "report.json")
    assert scores["archivedLocal"] == trial.read(trial.prior.OUT / "report.json")["local"]
    for cohort in trial.COHORTS:
        for group in ("level", "intact"):
            result = scores[cohort][group]
            assert not result["planes"]["neighbour"]
            assert result["planes"]["false"] <= result["before"]["false"]
    seen = dict(ids=set(), photos=set(), tiles=set())
    original = [dict(sha="photo", uid="id", tile="tile")]
    trial.first.check_split(original, seen)
    for field in original[0]:
        new = {k: "other" if k != field else v for k, v in original[0].items()}
        with pytest.raises(ValueError, match="Overlapping evaluation data"):
            trial.first.check_split([new], {k: set(v) for k, v in seen.items()})


def test_confirmation_covers_unused_tiles():
    from scripts.ml.training import confirm_section_planes as last

    last.verify()
    report = trial.read(last.OUT / "report.json")["allNew"]
    assert report["level"]["n"] == 86 and report["intact"]["n"] == 1432
    for key in ("level", "intact"):
        assert report[key]["planes"]["neighbour"] == 0
        assert report[key]["planes"]["false"] <= report[key]["before"]["false"]
        assert report[key]["planes"]["iou"] >= report[key]["before"]["iou"]
    # A viable but skipped candidate never gets counted as a successful prediction.
    for group in (trial.NAME, last.NAME):
        rows = trial.read(trial.bank.CACHE / (group + "-planes.json"))
        for row in rows:
            if row["question"]:
                assert not row["planes"]["changed"]


@pytest.mark.parametrize("group,index", [("sectionCheck", 39), ("sectionRest", 142)])
def test_uncertain_case_on_unseen_roofs(group, index, models):
    from unittest.mock import patch

    from scripts.ml.training import confirm_section_planes as last

    if group == last.NAME:
        with patch.multiple(last.allocation, NAME=group, OUT=last.OUT):
            p, rgb, kw = sample(group, index)
    else:
        p, rgb, kw = sample(group, index)
    out = final.propose(p, rgb, 0.125, models, **kw)
    assert not out.get("footprintReview")
    assert out["sectionReview"]["review"] and not out["sectionReview"]["confirmed"]
