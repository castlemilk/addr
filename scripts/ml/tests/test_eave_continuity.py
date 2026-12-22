"""Aerial evidence may repair one interruption but cannot decide tenancy."""

import numpy as np
import pytest
from scripts.ml import roof_eave_continuity as model
from scripts.ml.roof_eave_alignment import tilt_options
from scripts.ml.training.train_eave_continuity import OUT, PREVIOUS, digest, read, weights
from shapely.geometry import LineString, Polygon, box


@pytest.fixture
def loud(monkeypatch):
    # Even an arbitrarily strong score must respect the structural vetoes.
    monkeypatch.setattr(model, "logits", lambda a, _: np.full(len(a), 12.0))
    monkeypatch.setattr(model, "segments", lambda rgb, g: np.array([[[20.0, 40.0], [150.0, 40.0]]]))
    return np.zeros((180, 180, 3), np.uint8), dict(
        weights=None, threshold={"fill": 1.0, "trim": 1.0}
    )


def fixture_ring():
    return np.array(
        [[20, 40], [60, 40], [76, 58], [96, 59], [96, 40], [150, 40], [150, 140], [20, 140]],
        dtype=float,
    )


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("outward", [False, True])
def test_restore_only_between_existing_eaves(loud, reverse, outward):
    im, head = loud
    a = fixture_ring()
    if outward:
        a[2:4, 1] = 80 - a[2:4, 1]
    p = Polygon(a[::-1] if reverse else a)
    restored, ev = model.assess_breaks(p, im, 0.1, head)
    assert restored.equals(box(20, 40, 150, 140))
    assert ev["route"] == ("trim" if outward else "restore")
    assert "dark area" in ev["review"]
    assert model.assess_breaks(restored, im, 0.1, head) is None


def test_ambiguity_and_unit_boundaries(loud):
    im, head = loud
    ring = fixture_ring()
    p = Polygon(ring)
    assess = model.assess_breaks
    assert not assess(p, im, 0.1, head, scope="tenancy")
    assert not assess(p, im, 0.1, head, seams=[LineString([(67, 31), (77, 62)])])
    assert not assess(p, im, 0.1, head, neighbours=[box(80, 12, 105, 57)])
    assert assess(p, im, 0.1, head, neighbours=[box(20, 4, 27, 10)])
    ring[2, 0] = 60
    assert not assess(Polygon(ring), im, 0.1, head)
    assert not assess(
        Polygon(p.exterior.coords, [box(70, 70, 80, 80).exterior.coords]), im, 0.1, head
    )
    assert not assess(p, im, np.nan, head)
    assert not assess(Polygon(fixture_ring() - 30), im, 0.1, head)


def test_competing_gap_cannot_remove_edge_of_stepped_wing(loud):
    im, head = loud
    p = Polygon(
        [
            (20, 40),
            (60, 40),
            (60, 30),
            (87, 30),
            (96, 36),
            (96, 40),
            (110, 40),
            (110, 30),
            (148, 30),
            (148, 145),
            (20, 145),
        ]
    )
    proposals = list(model.options(p, im, 0.1))
    assert any(b.structured and not b.fill for b in proposals)
    assert any(not b.structured and b.fill for b in proposals)
    assert not model.assess_breaks(p, im, 0.1, head)


def test_preserve_measured_eaves_and_corners():
    # The fascia was directly measured. Never rotate it from an inferred axis.
    assert not list(tilt_options(None, None, None, None, None, {"continuous": 0.93}))
    old = read(PREVIOUS / "sensitivity.json")["trials"]
    current = read(OUT / "sensitivity.json")["trials"]
    broken = [(a, b) for a, b in zip(old, current, strict=True) if a.get("corners", {}).get("lost")]
    assert len(broken) == 2
    for before, after in broken:
        assert after["corners"]["lost"] == 0
        assert after["after"]["iou"] > before["after"]["iou"]
        assert after["outline"][6:-1] == before["outline"][6:-1]


def test_training_and_backtests():
    pack = read(OUT / "model.json")
    assert pack["parent"] == digest(PREVIOUS / "model.json")
    assert weights()["threshold"] == pack["threshold"]
    for key in ("genuine", "partial"):
        assert pack["calibrationResults"][key]["accepted"] == 0
    for key in ("challenge", "sensitivity", "controls", "commercial", "contexts", "setbacks"):
        assert read(OUT / (key + ".json"))["model"] == digest(OUT / "model.json")
    stats = read(OUT / "challenge.json")["totals"]
    assert stats["stairs"]["before"] == stats["stairs"]["after"]
    assert stats["focus"]["after"]["missed"] == 0
    assert stats["canopy"]["after"]["missed"] < stats["canopy"]["before"]["missed"]
    assert stats["canopy"]["after"]["false"] == stats["canopy"]["worse"] == 0
    rows = read(OUT / "contexts.json")["trials"]
    assert len({r["id"] for r in rows}) == len(rows)
    assert not {r["id"] for r in rows}.intersection(
        r["id"] for r in read(OUT / "challenge.json")["trials"]
    )
    for data in read(OUT / "contexts.json")["totals"].values():
        assert data["after"]["overlap"] >= data["before"]["overlap"]
        assert data["after"]["false"] <= data["before"]["false"]
    assert not any(r["after"] < r["before"] for r in read(OUT / "setbacks.json")["trials"])


def test_archived_coverage_and_local_protection():
    sites = read(OUT / "commercial.json")["sites"]
    assert len(sites) == 5
    assert sum(s["count"]["after"] for s in sites) == 56
    assert all(s["count"]["different"] == 0 and not s["changed"] for s in sites)
    assert next(s["distinct"] for s in sites if s["site"] == "C") == 1
    rows = read(OUT / "local.json")["scores"]
    assert len(rows) == 190
    assert all(r["metrics"]["prior"] == r["metrics"]["new"] for r in rows)
    old = read(PREVIOUS / "predictions.json")
    current = read(OUT / "predictions.json")
    k = next(r["id"] for r in rows if r["code"] == "227")
    assert current["changes"][k] == old["changes"][k]
    assert not any(r["changes"] for r in read(OUT / "controls.json")["groups"].values())


def test_native_review_contains_entire_edit_and_preserves_holes():
    import csv
    import json

    from PIL import Image

    data = json.loads((OUT / "review.js").read_text()[14:-2])
    queue = list(csv.DictReader((OUT / "local-review.csv").open()))
    by_id = {r["id"]: r for r in data if r.get("local")}
    assert {r["Case"] for r in queue} == set(by_id) and len(queue) == 56
    assert any(r["refHoles"] for r in by_id.values())
    for row in by_id.values():
        with Image.open(OUT / row["photo"]) as image:
            assert list(image.size) == row["size"]
        for name in ("before", "after", "ref"):
            coords = np.asarray(row[name])
            assert coords.min() >= 0 and (coords < row["size"]).all()
    scores = read(OUT / "ablation.json")
    assert scores["model"] == digest(OUT / "model.json")
    assert scores["scores"]["full"]["results"] == read(OUT / "model.json")["calibrationResults"]
