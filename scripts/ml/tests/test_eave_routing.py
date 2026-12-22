"""Guard whole-image, single-edge and separate-map-part decisions."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from scripts.ml import roof_capture_review as capture
from scripts.ml import roof_eave_routing as engine
from scripts.ml import roof_shared_eaves as shared
from shapely import Polygon, box

ROOT = Path(__file__).resolve().parents[3]
D = ROOT / "docs/roof-model-loops/eave-routing"


def read(name):
    return json.loads((D / f"{name}.json").read_text())


def test_whole_coverage_by_different_directions():
    seeds = engine.centres()
    np.testing.assert_allclose(np.linalg.norm(seeds, axis=1), 3.7)
    theta = np.arange(360) * np.pi / 180
    dest = 4 * np.column_stack([np.cos(theta), np.sin(theta)])
    assert (np.linalg.norm(dest[:, None] - seeds, axis=-1) < engine.photo.WINDOW).sum(
        1
    ).min() >= 2


def test_b11_inverse_seed_alone_is_insufficient():
    row = next(r for r in read("predictions")["archive"] if r["code"] == "B11")
    path = ROOT / ".run/roof-model-loop/eave-alternatives/blind/B11.png"
    if not path.is_file():
        pytest.skip("Local B11 source missing")
    img = cv2.imread(str(path))[:, :, ::-1]
    assert hashlib.sha256(img.tobytes()).hexdigest() == row["sha"]
    p = Polygon(row["p"])

    def route(wide):
        return engine.route(
            p,
            img,
            row["g"],
            [],
            prior=row["actions"]["review"],
            registration_px=[-24, -27],
            wide=wide,
        )

    assert route(False)["proposal"] is None
    choice = route(True)
    assert choice["votes"]["wide"] >= 2
    assert Polygon(choice["proposal"]).area == pytest.approx(p.area)
    assert choice["proposal"] == row["actions"]["route"]["proposal"]


def test_missing_or_unsafe_context_cannot_move_a_roof():
    p = box(100, 100, 180, 200)
    rgb = np.ones((300, 300, 3), dtype=np.uint8)
    assert engine.route(p, rgb, 0.1, None)["reason"] == "neighbour evidence missing"
    assert engine.route(p, rgb.astype(float), 0.1, [])["status"] == "unavailable"
    assert engine.route(p, rgb, 0.1, [], registration_px=[np.nan, 2])["status"] == "unavailable"
    step = p.union(box(140, 200, 160, 220))
    assert engine.route(step, rgb, 0.1, [])["reason"] == "complex or clipped outline"
    assert engine.route(p, rgb, 0.1, [box(180, 100, 240, 200)])["reason"].startswith("shared")
    prior = dict(
        proposal=list(box(120, 100, 200, 200).exterior.coords), status="offset", reason="earlier"
    )
    q = box(210, 100, 242, 200)
    assert (
        engine.route(p, rgb, 0.1, [q], prior=prior, registration_px=[20, 0])["reason"]
        == "neighbour conflict"
    )
    assert (
        engine.route(p, rgb, 0.1, [box(192, 100, 242, 200)], prior=prior)["reason"]
        == "neighbour conflict"
    )


def test_display_alignment_needs_two_consistent_sources():
    image = np.random.default_rng(42).integers(1, 255, (196, 196), dtype=np.uint8)
    chip = image[19:183, 11:175]
    c = capture.compare(chip, image)
    assert c["shift"] == [-5, 3] and c["votes"] == 4
    assert capture.review(c["shift"], c, [-0.5, 0.3], 0.1) == dict(
        state="display alignment", displayPx=[-5, 3]
    )
    assert capture.review(None, c, [-0.5, 0.3], 0.1)["displayPx"] is None
    assert capture.review([5, 5], c, [-0.5, 0.3], 0.1)["displayPx"] is None
    assert capture.compare(chip, np.ones_like(image))["shift"] is None
    assert capture.compare(chip, image[:100])["shift"] is None
    assert capture.compare(image[:164, :164], image)["shift"] is None
    chip = chip.copy()
    chip[:82] = image[11:93, 19:183]
    assert capture.compare(chip, image)["reason"] == "inconsistent regions"


def test_whole_visible_roof_is_only_a_view():
    p, q = box(70, 80, 150, 200), box(150, 80, 230, 200)
    im = np.full((300, 300, 3), 30, dtype=np.uint8)
    assert shared.compare(p, [q], im, 0.1)["envelope"] is None
    im[80:200, 70:230] = 190
    item = shared.compare(p, [q], im, 0.1)
    assert item["status"] == "compare"
    assert Polygon(item["envelope"]).equals(p.union(q))
    assert {tuple(x) for x in item["seam"]} == {(150, 80), (150, 200)}
    assert "proposal" not in item and p.area == q.area == 9600
    for other in (
        None,
        [],
        [box(154, 80, 234, 200)],
        [box(150, 85, 230, 205)],
        [box(150, 200, 230, 320)],
        [q, box(-10, 80, 70, 200)],
        [box(160, 80, 220, 145)],
    ):
        assert shared.compare(p, other, im, 0.1)["envelope"] is None


def test_locked_harms_stay_visible():
    report = read("report")
    assert hashlib.sha256((D / "locked.json").read_bytes()).hexdigest() == report["lock"]
    assert (
        hashlib.sha256((D / "predictions.json").read_bytes()).hexdigest()
        == read("locked")["forecast"]
    )
    groups = report["totals"]
    assert groups["diagonal"]["route"]["falseAdd"] == 1
    assert groups["clean"]["route"]["misses"] == 0
    assert groups["local_accepted"]["route"]["misses"] == 10
    assert all(x["pair"]["displayPx"] is None for x in read("review")["answers"])


def test_a_long_colour_run_is_never_a_map_edit():
    from scripts.ml.roof_eave_continuation import continuation

    rgb = np.full((200, 400, 3), 20, dtype=np.uint8)
    rgb[70:111, 60:320] = 180
    p = box(60, 70, 200, 110)
    flags = continuation(p, rgb, 0.1)
    assert len(flags) == 1 and "proposal" not in flags[0]
    assert 11.7 < flags[0]["continuousM"] < 12.1
    assert not flags[0]["endsAtWindow"]
    assert continuation(p, rgb[:, :250], 0.1)[0]["endsAtWindow"]
    # A garden followed by the same material must stop the run at once.
    rgb[:, 206:220] = 30
    assert not continuation(p, rgb, 0.1)
    assert not continuation(p, np.full_like(rgb, 180), 0.1)


def test_visible_scope_holds_a_third_section_and_recovers_a_tile_return():
    answers = read("contact")["results"]["replay"]
    assert answers["R11"]["envelope"] is None
    assert answers["R11"]["reason"] == "check full row beyond this pair"
    assert answers["R31"]["secondId"].startswith("ID_2193A35F")
    assert answers["R31"]["isolated"] and answers["R31"]["sides"] == 4
    # Recovery after inspection must never change the frozen score.
    for phase, expected in (("scope-score", False), ("contact-score", True)):
        scored = read(phase)["results"]["replay"]["scored"]
        record = next(a for a in scored if a["code"] == "R31")
        assert (record["values"]["view"]["maxM"] < 0.35) == expected


def test_invalid_neighbour_never_repaired_across_a_conflict():
    from scripts.ml.training.contact_eave_routing import safe_parts

    broken = Polygon([(10, 10), (20, 20), (20, 10), (10, 20), (10, 10)])
    assert safe_parts([broken], 0.1) is None
    hole = Polygon(box(50, 50, 100, 100).exterior.coords, holes=[[(65, 60), (65, 75), (65, 60)]])
    areas, debris = safe_parts([hole], 0.1)
    assert areas[0].area == hole.area and len(debris) >= 2


def test_human_extent_and_emitted_geometry_are_separate():
    scores = read("strip-score")
    assert not scores["applied"] and scores["checked"] == 190
    assert scores["rows"][1]["hypothetical"]["falseAdd"]
    assert not any(a["group"] == "accepted" for a in scores["rows"])
    audit = read("extent")["audit"]
    assert len(audit) == 190
    assert [a["number"] for a in audit if a["outsideM2"]] == [232]
    assert not any(a["afterM2"] for a in audit)
    draws = {a["code"]: a for a in read("predictions")["local"]}
    assert all(
        draws[a["code"]]["action"]["proposal"] is None
        for a in audit
        if a["number"] in [227, 232, 238]
    )
