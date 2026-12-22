import copy

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw
from scripts.ml.experiments.roof_benchmark import (
    fold_coverage,
    roof_graph_review,
    roof_network_fit,
    roof_plan_text,
)
from shapely.geometry import LineString, box


def test_partial_linework_coverage_is_split_invariant_and_orientation_sensitive():
    half = [[(0, 0), (5, 0)], [(5, 0), (10, 0)]]
    guess = [[(1, 0.2), (8, 0.2)]] * 2 + [[(4, -3), (4, 3)]]
    result = fold_coverage.coverage(half, guess)
    assert result["human"]["matchedM"] == pytest.approx(7)
    assert result["proposed"]["matchedM"] == pytest.approx(7)
    assert result["human"]["totalM"] == 10
    assert result["proposed"]["totalM"] == 13
    assert fold_coverage.coverage([], [])["human"]["fraction"] is None


def test_branch_junction_and_candidate_crossing_the_end_of_a_valley():
    folds = [
        {"id": "crest", "kind": "ridge", "points": [(10, 30), (90, 30)]},
        {"id": "return", "kind": "valley", "points": [(50, 30), (85, 85)]},
    ]
    nodes = roof_graph_review.junctions(folds, 0.1)
    assert [(n["point"], n["arms"]) for n in nodes] == [([50.0, 30.0], 3)]
    locked = [LineString(f["points"]) for f in folds]
    assert roof_graph_review._cuts_fold({"points": [(20, 60), (70, 10)]}, locked, 0.1)
    assert roof_graph_review._cuts_fold({"points": [(25, 5), (75, 55)]}, locked[1:], 0.1)
    assert not roof_graph_review._cuts_fold({"points": [(20, 60), (49, 30)]}, locked, 0.1)


def test_network_fit_requires_two_independent_directions_to_relocate_a_branch(monkeypatch):
    im = Image.new("RGB", (110, 110), "#808080")
    lines = [
        {"id": str(i), "kind": kind, "points": [[50, 50], end]}
        for i, (end, kind) in enumerate(
            [([10, 50], "ridge"), ([90, 50], "ridge"), ([50, 90], "valley")]
        )
    ]
    original = copy.deepcopy(lines)

    def one_profile(light, mask, a, b, gsd):
        if b[1] > a[1]:
            return np.array([1.0, 0.0]), 0.25, 4.0

    monkeypatch.setattr(roof_network_fit, "_shift", one_profile)
    single = roof_network_fit.fit(im, box(5, 5, 104, 104), lines, 0.1)
    assert single["status"] == "original" and single["lines"] == original
    assert all(line["points"][0] == [50, 50] for line in single["lines"])

    def two_profiles(light, mask, a, b, gsd):
        return (np.array([1.0, 0.0]) if b[1] > a[1] else np.array([0.0, 1.0])), 0.25, 4.0

    monkeypatch.setattr(roof_network_fit, "_shift", two_profiles)
    supported = roof_network_fit.fit(im, box(5, 5, 104, 104), lines, 0.1)
    assert len(set(tuple(r["points"][0]) for r in supported["lines"])) == 1
    assert supported["lines"][0]["points"][0] != [50, 50]
    assert supported["maximumMoveM"] <= roof_network_fit.MAX_SHIFT_M
    assert lines == original


def test_tiled_ocr_preserves_page_coordinates_and_deduplicates_one_source(tmp_path):
    path = tmp_path / "plan.png"
    im = Image.new("RGB", (1311, 1050), "white")
    ImageDraw.Draw(im).rectangle((1040, 764, 1146, 785), fill="black")
    im.save(path)

    def engine(im):
        gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        y, x = np.where(gray < 50)
        if not len(x):
            return None, None
        x0, x1 = x.min(), x.max()
        y0, y1 = y.min(), y.max()
        return [([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], "GARAGE", 0.99)], None

    found = roof_plan_text.extract(path, "floor_plan", "", engine=engine)
    assert len(found["readings"]) == 1
    assert found["readings"][0]["passes"] == ["whole", "detail"]
    assert found["combined"]["components"][0]["box"] == [1040.0, 764.0, 1146.0, 785.0]
    assert not found["combined"]["addressRead"]


def test_component_address_and_structural_callouts_have_separate_meanings():
    rows = [
        {"text": "127 Cambridge Rd, Mooroolbark", "box": [1, 5, 150, 20]},
        {"text": "DOUBLE GARAGE", "box": [60, 80, 140, 100]},
        {"text": "6.1 x 5.9", "box": [72, 100, 128, 118]},
        {"text": "RIDGE", "box": [220, 40, 268, 61]},
    ]
    floor = roof_plan_text.summarize(rows, "floor_plan", "27 Cambridge Road, Mooroolbark")
    assert not floor["addressRead"] and not floor["roofCallouts"]
    assert floor["components"][0]["printedDimensions"]["printedPair"] == [6.1, 5.9]
    assert roof_plan_text.summarize(rows, "roof_plan", "127 Cambridge Road, Mooroolbark")[
        "roofCallouts"
    ]
    assert not roof_plan_text.summarize(
        [{"text": "127", "box": [0, 0, 20, 10]}], "street_photo", "27 Cambridge Road"
    )["streetNumberRead"]


def test_merge_needs_images_bound_to_the_same_address_and_selected_end():
    address = "27 Example Road, Mooroolbark"
    leg = {"id": "leg", "points": [[0, 0], [2, 4]]}
    end = {"endId": "e", "endEave": [[0, 0], [5, 0]], "lines": [leg]}
    review = {"ends": [end], "candidates": [], "reviewAlternatives": [leg], "contextDecisions": []}
    packet = {
        "aerialSha256": "a",
        "address": address,
        "plan": {
            "kind": "floor_plan",
            "address": address,
            "sourceSha256": "p",
            "combined": {"addressRead": True, "components": [{"component": "garage"}]},
        },
        "photo": {
            "kind": "street_photo",
            "address": address,
            "sourceSha256": "s",
            "combined": {"streetNumberRead": True},
        },
        "observation": {
            "planSha256": "p",
            "photoSha256": "s",
            "kind": "visible_gable_front",
            "endId": "e",
            "endEave": end["endEave"],
            "component": "garage",
            "assessment": "Triangular end wall above roller door.",
            "reviewer": "agent",
        },
    }
    actual = roof_graph_review.apply_gable_observation(review, packet, "a")
    assert not actual["reviewAlternatives"] and review["reviewAlternatives"]
    assert actual["contextDecisions"][0]["withheldHipIds"] == ["leg"]
    other = copy.deepcopy(packet)
    other["observation"]["endEave"] = [[30, 30], [40, 30]]
    with pytest.raises(ValueError, match="observed end"):
        roof_graph_review.apply_gable_observation(review, other, "a")
    with pytest.raises(ValueError, match="must match"):
        roof_graph_review.apply_gable_observation(review, packet, "other-roof")
