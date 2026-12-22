"""Coverage for partial returns, protected neighbours and preserved local edits."""

import numpy as np
import pytest
from scripts.ml import roof_lower_guard as guard
from scripts.ml.roof_lower_sections import offers
from scripts.ml.roof_lower_selection import draw
from scripts.ml.training.collect_lower_sections import OUT, PREVIOUS, SOURCE, WORK, digest, read
from shapely.geometry import LineString, Polygon, box


def scene():
    p = Polygon([(25, 100), (185, 100), (185, 180), (25, 180)])
    q = np.array([[55.0, 100], [55, 45], [125, 45], [125, 100]])
    return p, q


@pytest.mark.parametrize("reverse", [False, True])
def test_partial_span_is_one_join(reverse):
    p, q = scene()
    if reverse:
        p = Polygon(list(p.exterior.coords[:-1])[::-1])
    z = draw(p, 0, q)
    assert z.equals(p.union(Polygon(q))) and z.covers(p)
    q[0, 1] -= 0.1
    assert draw(p, 0, q) is None


def test_recover_visible_partial_width():
    p, q = scene()
    rgb = np.full((220, 224, 3), 23, dtype=np.uint8)
    rgb[45:100, 55:125] = 177
    rgb[100:180, 25:185] = 102
    choices = offers(p, rgb, 0.1)
    truth = Polygon(q)
    assert any(
        Polygon(z).intersection(truth).area / Polygon(z).union(truth).area > 0.9
        for i, z, _ in choices
        if i == 0
    )
    assert not offers(p, rgb, np.nan)
    assert not offers(p, np.zeros_like(rgb), 0.1)
    assert not offers(Polygon(p.exterior, [box(52, 118, 69, 142).exterior]), rgb, 0.1)


def test_subpixel_clash_and_real_attachment():
    p, q = scene()
    buildings = [box(10, 40, 55.05, 112), box(125, 40, 170, 112)]
    safe = guard.clear_sides(q, buildings, 0.1, 0.25)
    assert safe is not None
    assert all(Polygon(safe).distance(b) > 0.25 / 0.1 for b in buildings)
    assert draw(p, 0, safe).covers(p)
    assert guard.clear_sides(q, [box(65, 52, 110, 88)], 0.1, 0.25) is None
    assert guard.clear_sides(q, [box(50, 20, 130, 45)], 0.1, 0.25) is None


def test_cannot_switch_to_rival_or_cross_unit_line():
    p, q = scene()
    args = (
        p,
        [0, 0],
        [q, q],
        np.array([0.92, 0.91]),
        0.1,
        dict(mapped=0.56, aerial=0.75, clearance=0.25),
        None,
        None,
    )
    assert guard.reviewed(*args, neighbours=[box(55, 45, 125, 98)]) == dict(
        score=0.92, index=0, deferred="neighbour"
    )
    assert (
        guard.reviewed(*args, neighbours=[], seams=[LineString([[40, 80], [140, 80]])])["deferred"]
        == "shared boundary"
    )
    assert guard.reviewed(*args, neighbours=[])["review"]


def test_unknown_or_incomplete_inventory_uses_aerial_check():
    p, q = scene()
    rgb = np.full((240, 240, 3), 190, np.uint8)
    rgb[92:108] = 20
    args = (
        p,
        [0],
        [q],
        np.array([0.94]),
        0.1,
        dict(mapped=0.57, aerial=0.73, clearance=0.25),
        None,
        lambda: rgb,
    )
    assert guard.reviewed(*args)["deferred"] == "obscured join"
    assert guard.reviewed(*args, neighbours=[], incomplete=True)["deferred"] == "obscured join"
    for flag in [dict(protected=True), dict(scope="unit"), dict(scope="level")]:
        assert guard.propose(p, rgb, 0.1, {}, **flag) is None


def test_fixed_local_outlines_and_metrics():
    pred = read(OUT / "predictions.json")
    base = read(PREVIOUS / "predictions.json")
    scores = read(OUT / "local.json")
    assert digest(OUT / "predictions.json") == scores["predictions"]
    by_code = {r["code"]: r for r in scores["scores"]}
    for code, expected in [("227", 0.8264), ("238", 0.911605)]:
        row = by_code[code]
        assert pred["changes"][row["id"]] == base["changes"][row["id"]]
        assert row["metrics"]["new"]["iou"] == pytest.approx(expected, abs=0.00001)
    assert by_code["227"]["metrics"]["reviewAfter"]["iou"] == pytest.approx(0.873409, abs=0.00001)
    assert pred["checks"][by_code["131"]["id"]]["reason"] == "opposing eave"
    assert len(by_code) == 190
    for stats in scores["stats"].values():
        assert stats["new"]["iou"] >= stats["prior"]["iou"] and not stats["new"]["worse"]
        assert stats["new"]["falseAddition"] <= stats["prior"]["falseAddition"]


def test_real_lower_benchmark_is_bounded():
    result = read(OUT / "stress.json")
    assert result["forecast"] == digest(OUT / "stress-predictions.json")
    full = result["summary"]["intact"]
    low = result["summary"]["level"]
    assert full["n"] == 3150 and full["mapped"]["changed"] == 0
    assert low["n"] == 185 and low["before"]["recovered"] == 1
    assert low["mapped"]["recovered"] >= 10
    assert low["mapped"]["iou"] > low["before"]["iou"]
    for row in (full, low):
        for method in ("aerial", "mapped"):
            assert not row[method]["neighbour"] and not row[method]["false"]


def test_reload_and_replay_partial_span():
    if not (WORK / "survey-images.json").exists():
        pytest.skip("Local photo archive required")
    from scripts.ml.training.calibrate_lower_sections import weights
    from scripts.ml.training.lower_section_neighbours import exclusions
    from scripts.ml.training.predict_shadow_eaves import image
    from shapely import from_wkt

    data = read(OUT / "stress.json")
    result = next(
        r for r in data["rows"] if r["uid"].startswith("ID_509DD56C") and r["kind"] == "level"
    )
    group = result["group"]
    key = result["key"]
    uid = result["uid"]
    rec = read(SOURCE / (group + ".json"))["items"][int(key)]
    rgb = np.asarray(
        image(dict(id=uid, image=read(WORK / (group + "-images.json"))["photos"][uid]))
    )
    forecast = guard.propose(
        from_wkt(rec["start"]), rgb, rec["g"], weights(), neighbours=exclusions(group)[uid]
    )
    old = read(OUT / "stress-predictions.json")["groups"][group]["proposals"][key]["mapped"]
    np.testing.assert_allclose(forecast["outline"], old["outline"], atol=1e-6)
    assert forecast["review"] and forecast["level"] == "unverified"


def test_lower_scores_need_all_exposed_edges(monkeypatch):
    p, q = scene()
    x = np.ones((1, 332))
    args = (
        p,
        [0],
        [q],
        np.array([0.65]),
        0.1,
        dict(mapped=0.57, aerial=0.73, clearance=0.25, stats={"joint": {"mapped": {"cut": 0.7}}}),
        x,
        None,
    )
    monkeypatch.setattr(guard.engine, "rank", lambda matrix, model: np.array([0.85]))
    assert guard.reviewed(*args) is None
    assert guard.reviewed(*args, neighbours=[])["review"]
    x[0, 17] = 0
    assert "outline" not in guard.reviewed(*args, neighbours=[])


def test_external_challenge_retains_known_failure_count():
    report = read(OUT / "wide.json")
    assert report["forecast"] == digest(OUT / "wide-predictions.json")
    low, full = [report["summary"][k] for k in ("level", "intact")]
    assert (low["n"], full["n"]) == (113, 2980)
    assert low["mapped"]["neighbour"] + full["mapped"]["neighbour"] == 0
    assert low["mapped"]["false"] + full["mapped"]["false"] <= 14
    assert low["mapped"]["recovered"] >= 2
    assert low["mapped"]["iou"] > low["before"]["iou"]
    assert len({r["uid"] for r in report["changed"] if r["mapped"]["false"]}) <= 13
