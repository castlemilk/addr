"""An exact survey match must not mask an aerial discrepancy or authorise a move."""

import csv
import hashlib

import cv2
import numpy as np
import pytest
from scripts.ml import roof_photo_alignment as photo
from scripts.ml.training import freeze_cover_spans as covers
from shapely import Polygon, box
from shapely.affinity import translate

G = 0.125


@pytest.fixture(scope="module")
def audit():
    # Import the replay driver after pytest has collected the archived cohort.
    from scripts.ml.training import check_photo_alignment

    return check_photo_alignment


@pytest.fixture
def rect():
    im = np.full((290, 350, 3), 36, np.uint8)
    im[65:180, 110:265] = [135, 148, 168]
    return im, box(109.5, 64.5, 264.5, 179.5)


def test_translation_requires_opposite_sides(rect):
    im, p = rect
    pixels = im.copy()
    stable = photo.assess(im, p, G)
    assert stable["status"] == "supported" and stable["proposal"] is None
    for dx, dy in [(0, 12), (-9, 8)]:
        q = translate(p, dx, dy)
        result = photo.assess(im, q, G)
        assert result["status"] == "offset"
        assert result["after"]["opposing"] and result["after"]["sides"] == 4
        fix = Polygon(result["proposal"])
        assert fix.area == pytest.approx(q.area)
        assert fix.hausdorff_distance(p) * G < 0.25
    np.testing.assert_array_equal(pixels, im)


def test_only_the_disputed_eave_moves(rect):
    im, p = rect
    q = box(109.5, 64.5, 272.5, 179.5)
    r = photo.assess(im, q, G)
    assert r["status"] == "edge_fit" and r["shift"] == [0, 0]
    assert r["before"]["sides"] == 3 and r["after"]["sides"] == 4
    fixed = Polygon(r["proposal"])
    assert fixed.hausdorff_distance(p) * G < 0.25
    assert fixed.bounds[:2] == q.bounds[:2] and fixed.bounds[3] == q.bounds[3]


def test_do_not_cross_a_neighbour(rect, audit):
    im, p = rect
    r = audit.assessment(translate(p, 0, 12), im, [box(110, 65, 260, 70)])
    assert r["reason"] == "neighbour conflict" and r["status"] == "review"
    assert r["shift"] == [0, 0] and not r["proposal"] and r["before"] == r["after"]
    assert all(e["after"] == e["supported"] for e in r["edges"])


def test_missing_or_weak_evidence_cannot_pass(rect):
    im, p = rect
    for a, b, g in [
        (None, p, G),
        (im[:, :, 0], p, G),
        (im, p, np.nan),
        (im, p, 0),
        (im, Polygon(), G),
        (im, translate(p, -107, 0), G),
    ]:
        r = photo.assess(a, b, g)
        assert r["status"] == "unavailable" and r["proposal"] is None
    blank = photo.assess(np.zeros_like(im), p, G)
    assert blank["status"] == "review" and blank["proposal"] is None


def test_garden_survey_is_exact_but_aerial_is_displaced(audit):
    case = audit.read(audit.OUT / "example.json")
    uid = case["uid"]
    assert uid[3:11] == "DD972CD7"
    row = next(r for r in audit.read(audit.OUT / "checks.json") if r["uid"] == uid and r["upper"])
    rgb = cv2.imread(str(covers.data.CHIPS / (uid + ".png")))[:, :, ::-1].copy()
    assert hashlib.sha256(rgb.tobytes()).hexdigest() == row["sha"] == case["sha"]
    upper = Polygon(row["upper"]["ring"])
    r = photo.assess(rgb, upper, G)
    assert r == row["upper"]["check"]
    assert r["status"] == "offset" and r["shift"] == [0.2, 1.5]
    assert (r["before"]["sides"], r["after"]["sides"]) == (2, 4)
    trace = Polygon(case["trace"])
    assert upper.hausdorff_distance(trace) * G > 1.6
    assert Polygon(r["proposal"]).hausdorff_distance(trace) * G < 0.3
    with (audit.OUT / "queue.csv").open() as f:
        score = next(s for s in csv.DictReader(f) if s["uid"] == uid and s["kind"] == "intact")
    assert float(score["surveyIou"]) == 1 and score["sourceHold"] == "True"
    assert score["photo"] == row["views"]["combined"]["status"] == "offset"
    assert score["main"] == r["status"]


def test_frozen_scores_and_suggestions_replay(audit):
    audit.score()
    with pytest.raises(ValueError, match="Check already frozen"):
        audit.prepare()
