"""Portable survey fixtures and geometry checks for the proposed eave selector."""

from copy import deepcopy

import numpy as np
import pytest
from PIL import Image
from scripts.ml import roof_strip_junctions as engine
from scripts.ml.training import check_eave_junctions as replay
from shapely.geometry import box


def test_mask_matches_rectified_image_coordinates():
    # A four-metre strip on a long rectangle. Using width as depth used
    # to clip the inboard half of the mask and drop this candidate.
    g = 0.125
    roof = box(16, 16, 136, 80)
    photo = np.full((100, 160, 3), 160, np.uint8)
    photo[:, :48] = 40
    frame, rim = next(engine.strips.directions(roof, g))
    assert frame.length == pytest.approx(15)
    s = engine.strips.features(photo, frame, rim, g, align_mask=True)
    k = np.where(s.depths == 4)[0].item()
    assert s.features[k, 3] == pytest.approx(4 / 15)
    assert s.features[k, 12] == pytest.approx(1)
    assert s.features[k, 25] == 1


def test_cross_section_keeps_an_open_recess():
    rim = np.array([(0, 0), (12, 0), (12, 10), (0, 10), (0, 7), (4, 7), (4, 3), (0, 3)])
    low, high, actual, crossings = engine.interval(rim, np.array([1, 6]))
    assert (high - low).tolist() == [10, 10]
    assert actual.tolist() == [6, 10]
    assert crossings.tolist() == [4, 2]


def test_stop_at_two_matching_returns_only():
    frame = engine.strips.Frame(np.zeros(2), np.eye(2), 16, 12, 0)
    roof = box(4, 0, 16, 12).union(box(0, 2, 5, 10))
    assert engine.corner_stop(roof, 1, frame, 4.6) == pytest.approx(3.875)
    assert engine.corner_stop(roof, 1, frame, 3.4) == pytest.approx(3.4)
    one = box(4, 0, 16, 12).union(box(0, 0, 5, 10))
    assert engine.corner_stop(one, 1, frame, 4.6) == pytest.approx(4.6)


def test_flat_or_human_roof_is_left_alone():
    roof = box(16, 16, 136, 80)
    for flags in [
        dict(humanEdited=True),
        dict(checked=True),
        dict(locked=True),
        dict(lines=[dict(source="manual")]),
        dict(roofForm=dict(family="low-slope")),
        dict(roofFaces=[dict(checked=True)]),
        dict(eaveKeypoints=dict(applied=True)),
    ]:
        graph = {"source": "aerial", "roofForm": {"family": "pitched"}, "lines": [], **flags}
        original = deepcopy(graph)
        assert engine.review(graph, None, roof, 0.125) is None
        assert graph == original


def test_irregular_geometry_and_unlit_roofs_can_abstain():
    photo = Image.new("RGB", (160, 110), "#333333")
    roof = box(16, 16, 136, 80)
    assert engine.scan(photo, roof, 0.125)["reason"] == "no edge"
    hole = roof.difference(box(32, 32, 90, 65))
    assert engine.scan(photo, hole, 0.125)["reason"] == "no edge"


def test_same_depth_on_wrong_side_is_no_confirmation():
    lower = box(0, 0, 2, 10)
    features = np.zeros(125)
    prior = {"lower": engine.strips.polygon(box(8, 0, 10, 10))}
    assert engine.veto(features, 0.80, 2, prior, lower)
    prior["lower"] = engine.strips.polygon(lower)
    assert engine.veto(features, 0.80, 2, prior, lower) is None


def test_regression_check_tracks_each_roof():
    pair = [{"proposal": None}, {"proposal": {"depthM": 2}}]
    expected = replay.decisions({"a": {"1": pair, "2": pair[::-1]}})
    flipped = replay.decisions({"a": {"1": pair[::-1], "2": pair}})
    with pytest.raises(ValueError, match="Changed decision"):
        replay.check_predictions(flipped, expected)


def test_harmful_and_lost_positives_stay_visible():
    def result(outcome):
        return {"outcome": outcome}

    rows = {
        "1": [result("improved"), result("unchanged"), None],
        "2": [result("unchanged"), result("upper loss"), None],
        "3": [result("unchanged"), result("uncertain"), None],
    }
    assert replay.blockers({"sample": rows}) == {
        "1": "lost improvement",
        "2": "upper loss",
        "3": "uncertain",
    }


@pytest.mark.parametrize(
    "case", replay.read(replay.OUT / "portable.json"), ids=lambda case: case["row"]["id"][3:11]
)
def test_portable_photos(case):
    row, label = case["row"], case["reference"]
    uid, cohort = row["id"], case["cohort"]
    pair = replay.predict(row)
    expected = replay.read(replay.OUT / "lock.json")["decisions"][cohort][uid]
    assert replay.decisions({cohort: {uid: pair}})[cohort][uid] == expected
    a, b = [replay.previous.grade(row, label, p) for p in pair]
    assert b["outcome"] not in replay.BAD
    if a["outcome"] in replay.BAD:
        assert a["after"]["lost"] > b["after"]["lost"]
    if b["outcome"] == "improved":
        graph = {"source": "aerial", "roofForm": {"family": "mixed"}, "lines": []}
        archived = deepcopy(graph)
        proposed = engine.review(
            graph,
            replay.previous.image(row),
            replay.previous.footprint(row["eave"]),
            row["metresPerPixel"],
        )
        assert proposed == pair[1]["proposal"]
        assert graph == archived
