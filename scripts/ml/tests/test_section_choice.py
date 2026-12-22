"""Lower-level ranking, photographic alignment and independent split guards."""

import numpy as np
import pytest
from scripts.ml import roof_colour_eaves as colour
from scripts.ml import roof_section_choice as choice
from scripts.ml import roof_section_detector as model
from scripts.ml import roof_section_support as check
from scripts.ml.training.section_rank_data import OUT, PREV, bank, digest, read
from shapely import from_wkt
from shapely.geometry import LineString, Polygon, box


def fragment():
    return (
        Polygon([(40, 100), (200, 100), (200, 180), (40, 180)]),
        [[60, 100], [60, 40], [165, 40], [165, 100]],
    )


def test_screen_the_whole_strip_and_shared_wall():
    p, ring = fragment()
    policy = read(OUT / "scale.json")["policy"]
    z = np.full((1, 4), 0.92)

    def pick(others, **kwargs):
        return choice.choose(p, [0], [ring], z, 0.1, policy, neighbours=others, **kwargs)

    assert pick(None)["accepted"] is None
    win = pick([])
    assert win["accepted"] and Polygon(win["accepted"]["outline"]).covers(p)
    for v in (pick([box(55, 30, 80, 90)]), pick([], seams=[LineString([(80, 15), (80, 103)])])):
        assert not v["accepted"] and not v["top"]
    # The colour sample can pick up an adjacent roof without intersecting it.
    near = [box(90, 5, 120, 34)]
    assert (
        pick(near)["accepted"] and not check.review(p, pick(near), z, near, 0.1, policy)["accepted"]
    )
    z[0, -1] = 0.07
    assert pick([])["top"] == [0] and not pick([])["accepted"]
    z[:] = np.nan
    assert not pick([])["accepted"]


@pytest.mark.parametrize("reverse", [False, True])
def test_eave_colour_tracks_roof_material_at_a_shadow(reverse):
    rgb = np.full((210, 220, 3), 22, dtype=np.uint8)
    rgb[44:160, 50:170] = [208, 155, 102]
    p = Polygon([(50, 50), (170, 50), (170, 160), (50, 160)])
    if reverse:
        p = Polygon(list(p.exterior.coords)[::-1])
    fit = colour.trace(p, rgb, 0.1)
    assert fit and fit["review"]
    assert Polygon(fit["outline"]).bounds[1] == pytest.approx(44, abs=1.5)
    assert not colour.trace(p, rgb, 0.1, neighbours=[box(54, 25, 120, 43)])
    assert not colour.trace(p, rgb, 0.1, seams=[LineString([(56, 40), (56, 52)])])
    assert not colour.trace(p, rgb[:, :, 0], 0.1)
    assert not colour.trace(p, np.zeros_like(rgb), 0.1)
    assert not colour.trace(box(1, 2, 120, 140), rgb, 0.1)


def test_review_blocks_protected_scopes():
    p, _ = fragment()
    rgb = np.zeros((210, 240, 3), dtype=np.uint8)
    for args in [dict(protected=True), dict(scope="level"), dict(scope="unit")]:
        assert model.propose(p, rgb, 0.1, None, **args) is None
    assert model.propose(p, rgb, 0.1, None)["accepted"] is None


def test_keeps_local_outlines_and_reduces_wide_errors():
    loc = read(OUT / "local.json")
    assert loc["predictions"] == digest(OUT / "predictions.json")
    assert read(PREV / "predictions.json")["changes"] == read(OUT / "predictions.json")["changes"]
    assert len(loc["scores"]) == 190
    for grp in loc["stats"].values():
        assert grp["prior"]["iou"] == grp["new"]["iou"] and not grp["new"]["worse"]
    summary = []
    for name in ("stress", "wide"):
        data = read(OUT / (name + ".json"))
        assert data["forecast"] == digest(OUT / "checked.json")
        s = data["summary"]
        assert s["level"]["before"]["misses"] > s["level"]["after"]["misses"]
        assert s["level"]["before"]["iou"] < s["level"]["after"]["iou"]
        assert s["intact"]["before"]["false"] >= s["intact"]["after"]["false"]
        assert not (s["lost"] or s["contacts"])
        assert not any(s[k]["after"]["neighbour"] for k in ("level", "intact"))
        summary.append(s)
    assert summary[0]["unpicked"]["n"] == 108
    assert summary[0]["unpicked"]["top"]["first"] > summary[0]["unpicked"]["old"]["first"]
    assert summary[1]["intact"]["after"]["false"] < summary[1]["intact"]["before"]["false"]


def test_photo_variant_is_separate():
    vis = read(OUT / "photo.json")
    assert vis["forecast"] == digest(OUT / "checked.json")
    row = next(
        r
        for r in vis["groups"]["survey"]
        if r["uid"][3:11] == "509DD56C" and len(r["original"]) > 6
    )
    p, q = Polygon(row["original"]), Polygon(row["outline"])
    assert q.difference(p).area * 0.125**2 == pytest.approx(8.8, abs=0.1)
    edge = next(c for c in row["edges"] if c["shiftM"] > 0.5)
    assert edge["samples"] >= 75 and edge["afterM"] < 0.2 and edge["beforeM"] > 0.5
    assert row["review"] and q.is_valid


@pytest.mark.parametrize("code", ["509DD56C", "FE9041B7"])
def test_reload_from_aerial(code):
    if not (bank.WORK / "survey-images.json").exists():
        pytest.skip("Requires local imagery")
    from scripts.ml.training.lower_section_neighbours import exclusions
    from scripts.ml.training.predict_shadow_eaves import image

    rec = next(
        r
        for r in read(OUT / "stress.json")["rows"]
        if r["uid"][3:11] == code and r["kind"] == "level"
    )
    g = rec["group"]
    uid = rec["uid"]
    frame = read(bank.WORK / (g + "-images.json"))["photos"][uid]
    rgb = np.asarray(image(dict(id=uid, image=frame)))
    original = from_wkt(read(bank.SOURCE / (g + ".json"))["items"][int(rec["key"])]["start"])
    refs = read(OUT / "checked.json")["groups"][g]
    reference = next(r for r in refs if r["key"] == rec["key"])
    result = model.propose(original, rgb, 0.125, model.load(), neighbours=exclusions(g)[uid])
    assert result["decision"] == reference["decision"]
    np.testing.assert_allclose(result["accepted"]["outline"], reference["accepted"]["outline"])
    if code == "509DD56C":
        assert result["visual"] and result["visual"]["outline"] != result["accepted"]["outline"]


def test_inverse_winding_matches_the_same_photographic_edge():
    audit = read(OUT / "gradients.json")
    assert audit["photo"] == digest(OUT / "photo.json")
    variants = [r for r in audit["rows"] if r["uid"][3:11] == "509DD56C"]
    assert len(variants) == 2
    for row in variants:
        assert row["before"]["within20cm"] < 10 and row["after"]["within20cm"] > 75
    assert audit["within20cm"]["before"] < audit["within20cm"]["after"]


def test_large_prior_requires_clearance_and_cannot_trigger_a_new_join():
    p = Polygon([(60, 120), (260, 120), (260, 220), (60, 220)])
    q = [[95, 120], [95, 60], [195, 60], [195, 120]]
    policy = read(OUT / "scale.json")["policy"]
    a = np.array([[0.85, 0.9, 0.5, 0.52]])
    old = choice.make(p, [0], [q], 0, 0.1, [], [], 0.25, 0.89)
    v = choice.choose(p, [0], [q], a, 0.1, policy, neighbours=[], previous=old)
    assert check.review(p, v, a, [], 0.1, policy)["accepted"]
    assert not check.review(p, v, a, [box(120, 40, 135, 59)], 0.1, policy)["accepted"]
    assert not choice.choose(p, [0], [q], a, 0.1, policy, neighbours=[])["accepted"]


def test_independent_wider_replays_remain_separate():
    used = set()
    tiles = set()
    for t in ["confirm", "replication"]:
        pred = read(OUT / (t + "-predictions.json"))
        data = read(OUT / (t + ".json"))
        assert digest(OUT / (t + "-predictions.json")) == data["forecast"]
        assert digest(OUT / "scale.json") == pred["scale"]
        ids = {r["uid"] for r in pred["rows"]}
        assert ids.isdisjoint(used) and tiles.isdisjoint(pred["tiles"])
        used.update(ids)
        tiles.update(pred["tiles"])
        assert len(ids) == data["summary"]["intact"]["n"]
        assert all(b["after"]["neighbour"] == 0 for b in data["summary"].values())
