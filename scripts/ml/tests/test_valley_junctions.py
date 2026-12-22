"""The two checks must represent distinct measured roof arms, including reflected returns."""

import json
from pathlib import Path

import numpy as np
from PIL import Image
from scripts.ml import fold_retrace, valley_junctions
from scripts.ml.experiments.roof_benchmark.reviews import line_match_pairs
from scripts.ml.scene_roof_network import grid
from scripts.ml.tiles import tile_xy_to_lonlat
from shapely.geometry import Polygon

DOCS = Path(__file__).resolve().parents[3] / "docs/mooroolbark-residential"


def test_reflected_ridge_ends_require_observed_arms_and_an_existing_seam():
    roof = Polygon([(0, 0), (110, 0), (110, 110), (0, 110)])

    def junction(node, direction):
        return np.asarray(
            [[node, node + direction * np.array(step)] for step in ((18, 0), (16, 16), (16, -16))]
        )

    first = junction(np.array([35, 30]), -1)
    second = junction(np.array([40, 65]), 1)
    lines = np.concatenate((first, second))
    appearance = np.full((len(lines), 1), 22.0)

    def picks(points, outline):
        context, mates = valley_junctions.junction_features(points, appearance, outline, 0.19)
        assert valley_junctions.recurring_arms(points, context, mates, [], 0.19) == []
        return set(valley_junctions.recurring_arms(points, context, mates, [points[1]], 0.19))

    assert picks(lines, roof) == {1, 2, 4, 5}
    angle = 0.56
    rotation = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
    assert picks(lines[:, ::-1] @ rotation, Polygon(np.array(roof.exterior.coords) @ rotation)) == {
        1,
        2,
        4,
        5,
    }
    # When the ridge extends away from both diagonals, the geometry describes a hip end.
    convex = lines.copy()
    convex[[0, 3], 1] = 2 * convex[[0, 3], 0] - convex[[0, 3], 1]
    assert not picks(convex, roof)


def test_registered_middle_arm_replays_with_only_the_frozen_measurements():
    folder = DOCS / "255a-manchester"
    fixture = json.loads((folder / "source.json").read_bytes())
    scene, roof = fixture["scene"], fixture["object"]
    image = Image.new("RGB", (scene["image_width"], scene["image_height"]))
    with Image.open(folder / "native.png") as chip:
        image.paste(chip, tuple(fixture["crop"][:2]))
    x, y = 121285568 / 256, 82335680 / 256
    w, n = tile_xy_to_lonlat(x, y, 19)
    e, s = tile_xy_to_lonlat(x + image.width / 256, y + image.height / 256, 19)
    scene = {**scene, "region": {"provider": "google", "imagery_zoom": 19, "bounds": [w, s, e, n]}}
    opts = dict(detail_cache=DOCS / "valley-training/imagery")
    before = fold_retrace.scene_prediction(scene, roof, image, junctions=False, **opts)
    after = fold_retrace.scene_prediction(scene, roof, image, endpoints=False, **opts)
    assert before["lines"] == after["lines"]
    result = json.loads((DOCS / "valley-junctions/255a.json").read_bytes())
    truth = [(np.array(r["points"]) * grid(scene)[1]).tolist() for r in result["referenceSeams"]]
    for count, trace in ((5, before), (6, after)):
        marks = [r for r in trace["visibleSeams"] if r.get("possibleKind") == "valley"]
        assert len(marks) == 6
        assert (
            len(
                line_match_pairs(
                    truth, [(np.array(r["points"]) * grid(scene)[1]).tolist() for r in marks]
                )
            )
            == count
        )
    changed = [r for r in after["visibleSeams"] if r.get("refinedBy") == "registeredReturn"]
    assert len(changed) == 1 and changed[0]["points"] != changed[0]["previousPoints"]
    # The next model should reach the two observed step edges on the same frozen pixels.
    from scripts.ml.experiments.roof_benchmark.fold_coverage import coverage

    current = fold_retrace.scene_prediction(scene, roof, image, **opts)
    restored = next(r for r in current["visibleSeams"] if r["id"] == changed[0]["id"])
    reference = next(
        r["points"] for r in result["referenceSeams"] if r["id"] == "middle-west-return"
    )
    gsd = grid(scene)[1]
    fit = coverage(
        [(np.asarray(reference) * gsd).tolist()], [(np.asarray(restored["points"]) * gsd).tolist()]
    )
    assert fit["human"]["matchedM"] > 2.95
    assert {e["receivingLine"] for e in restored["endpointFit"]["ends"]} == {
        "step corner",
        "face edge",
    }
    assert current["lines"] == after["lines"]


def test_local_budget_and_mark_identities():
    report = json.loads((DOCS / "valley-junctions/human-edits.json").read_bytes())
    assert report["afterModel"]["junctionCheckpointSha256"] == valley_junctions.checkpoint()[1]
    for row in report["perRoof"]:
        assert (
            len(row["review"]["before"]["shortlist"])
            == len(row["review"]["after"]["shortlist"])
            == 2
        )
        assert row["beforeAuto"] == row["afterAuto"]
    row = next(r for r in report["perRoof"] if r["scene"] == "house-25822")
    assert sorted(row["matchedMarks"]["afterAll"]) == [1, 2, 3, 4]
    assert len(row["matchedMarks"]["afterTwo"]) == 2
    assert len(set(row["matchedMarks"]["afterTwo"]) - set(row["matchedMarks"]["beforeTwo"])) == 2


def test_displacement_never_shortens_the_previous_two_check_budget(monkeypatch):
    from scripts.ml import valley_priority

    short = [[3.0, 0.0], [6.0, 0.0]]
    long = [[0.0, 0.0], [12.0, 0.0]]
    other = [[1.0, 4.0], [8.0, 4.0]]
    previous = [
        dict(id="long", points=long, source="surveyRanking", score=0.2),
        dict(id="other", points=other, source="surveyRanking", score=0.2),
    ]
    monkeypatch.setattr(valley_priority, "survey_checks", lambda *args: previous)
    candidate = dict(id="new", points=other, source="junctionRanking", score=0.8)
    trace = dict(junctionChecks=[candidate], retainSurveyScore=0.75, visibleSeams=[])
    result = valley_priority.next_checks(
        None, None, 1, [], [dict(kind="valley", points=short)], trace
    )
    assert result == previous
