"""Frozen checks for identity, corner restoration, and the independent evaluation."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from scripts.ml import roof_eave_identity as guard
from scripts.ml import roof_eave_ownership as model
from shapely import Polygon, box

ROOT = Path(__file__).resolve().parents[3]
D = ROOT / "docs/roof-model-loops/eave-ownership"
PARENT = D.parent / "stepped-eaves"


def read(name):
    return json.loads((D / (name + ".json")).read_text())


def test_same_roof_is_not_its_own_neighbour():
    a = guard.Observation("same", "photo", ("roof",))
    mapping = {
        "target": a,
        "duplicate": a,
        "other": guard.Observation("same", "photo", ("other",)),
    }
    p = box(0, 0, 10, 10)
    q = box(0, 0, 14, 10)
    neighbour = box(12, 2, 25, 6)
    keep, aliases = guard.occupancy(
        "target", p, mapping, [("duplicate", q), ("other", neighbour)]
    )
    assert aliases == ["duplicate"] and keep == [neighbour]
    assert model.contact(p, q, 0.1, keep) == (None, "crossing")
    assert model.contact(p, q, 0.1, [])[0].equals(q)


@pytest.mark.parametrize(
    "scene,photo,ids",
    [
        ("x", "photo", ("roof",)),
        ("same", "y", ("roof",)),
        ("same", "photo", ()),
        ("same", "photo", ("roof", "unit")),
        ("same", "photo", ("different",)),
    ],
)
def test_overlapping_box_cannot_override_source_identity(scene, photo, ids):
    p = box(1, 2, 18, 22)
    a = guard.Observation("same", "photo", ("roof",))
    b = guard.Observation(scene, photo, ids)
    other = box(11, 2, 25, 22)
    result = guard.occupancy(
        "a", p, {"a": a, "b": b, "far": a}, [("b", p), ("unknown", p), ("far", other)]
    )
    assert result == ([p, p, other], [])


def test_wall_can_continue_but_cannot_turn_into_a_new_join():
    p = box(10, 10, 50, 50)
    q = box(10, 10, 50, 61)
    assert model.contact(p, q, 0.1, [box(50, 10, 80, 77)])[1] == "nearby"
    assert model.contact(p, q, 0.1, [box(50, 61, 80, 77)])[0] is None
    assert model.contact(p, q, 0.1, None)[0] is None
    assert model.contact(p, q, 0.1, [None])[0] is None
    assert model.contact(p, q, 0.1, [box(45, 51, 75, 80)])[0] is None


def test_shape_continues_the_actual_sides():
    rgb = np.zeros((160, 160, 3), np.uint8)
    rgb[30:120, 30:120] = 180
    p = Polygon([(30, 30), (120, 30), (120, 95), (96, 95), (96, 120), (30, 120)])
    options = model.edits(p, rgb, 0.1)
    assert any(v.kind == "corner" and v.shape.equals(box(30, 30, 120, 120)) for v in options)
    assert not model.edits(p.difference(box(50, 50, 60, 60)), rgb, 0.1)
    assert not model.edits(p, None, 0.1)
    assert model.recover(p, rgb, 0.1, [], {}, True)[1]["reason"] == "protected"
    assert model.recover(p, rgb, 0.1, None, {})[1]["reason"] == "no context"


def test_both_ends_and_middle_or_original_detector():
    p = box(0, 0, 15, 15)
    q = box(0, 0, 16, 15)
    signal = dict(support=[0.04, 1, 0, 1, 0.99, 0.85, 0.92])
    assert guard.corroborate(p, q, 0.12, signal)[0]
    for i in (4, 5, 6):
        weak = dict(support=list(signal["support"]))
        weak["support"][i] = 0.38
        assert not guard.corroborate(p, q, 0.12, weak)[0]
        assert guard.corroborate(p, q, 0.12, weak, q)[0]
    assert not guard.corroborate(q, p, 0.12, signal, q)[0]
    assert not guard.corroborate(p, q, 0.12, signal, q, True)[0]


def test_model_and_split_integrity():
    fit = read("support")
    assert fit["sha"] == hashlib.sha256((D / "support.npz").read_bytes()).hexdigest()
    groups = json.loads((PARENT / "splits.json").read_text())
    groups["repeat"] = json.loads((PARENT / "replication.json").read_text())["manifest"]
    groups.update({k: read(k)["cases"] for k in ("roster", "holdout", "replica")})
    for j in range(3):
        seen = set()
        for rows in groups.values():
            here = {r[j] for r in rows if r[j]}
            assert not here & seen
            seen.update(here)


def test_only_two_local_extensions_and_no_new_cut():
    changes = {v["code"]: v for v in read("isolated-local") if "trial" in v["actions"]}
    labels = {
        r["number"]: r["code"]
        for r in json.loads((D.parent / "eave-routing/extent.json").read_text())["audit"]
    }
    assert changes.keys() == {labels[226], labels[243]}
    assert changes[labels[243]]["aliases"] == [labels[None]]
    assert not changes[labels[226]]["aliases"]
    for r in changes.values():
        assert (
            Polygon(r["before"]).difference(Polygon(r["actions"]["trial"])).area * r["g"] ** 2
            <= 0.01
        )
    for n in (227, 238, 229, 315, 76, 88, 135, 136, 232, 308):
        assert labels[n] not in changes


def test_aggregate_overlap_cannot_hide_whole_roof_failures():
    report = read("isolated-report")
    assert report["veto"]
    for name, block in report["metrics"].items():
        assert not block["crossings"] and not block["conflict"]
        if name.endswith(("_accepted", "_clean", "_intact")):
            assert not block["drawn"]
    local = report["metrics"]["local_edited"]["metrics"]
    assert local["input"]["misses"] == local["trial"]["misses"] == 52
    assert local["trial"]["iou"] > local["input"]["iou"]
    assert report["metrics"]["replica_archived"]["drawn"] == 0
    corner = report["metrics"]["replica_corner"]
    assert len(corner["passGains"]) == 127 and corner["drawn"] == 128
    assert corner["metrics"]["trial"]["extra"] > 0


def test_first_trial_must_keep_its_negative_examples():
    earlier = read("report")["metrics"]
    assert earlier["local_accepted"]["metrics"]["trial"]["falseCut"] == 4
    assert earlier["local_edited"]["metrics"]["trial"]["falseAdd"] == 1
    combined = read("comparison")["metrics"]
    assert combined["cities_intact"]["metrics"]["trial"]["falseAdd"] == 2
    assert len(combined["previous_wing"]["passGains"]) == 9
    assert combined["previous_wing"]["conflict"] == ["repeat-361-wing"]


def test_upper_roof_is_a_separate_target():
    diag = read("diagnosis")
    cases = diag["rows"]
    assert len(cases) == 360
    assert sum(r["policy"] == "separate" for r in cases) == 177
    assert all(r["policy"] == "separate" for r in cases if r["passOptions"])
    assert len([r for r in cases if r["fullGap"] <= 0.35]) == 133


def test_shift_can_raise_overlap_and_still_add_false_area():
    stress = read("stress")
    bad = [v for v in stress["changes"] if v["trial"]["falseAdd"]]
    assert len(bad) == 2
    assert all(
        v["kind"] == "shift"
        and v["trial"]["iou"] > v["before"]["iou"]
        and v["trial"]["maxM"] == v["before"]["maxM"] == 1.5
        for v in bad
    )
    assert stress["metrics"]["clean"]["worse"] == 0
    assert stress["metrics"]["cut"]["false"] == 0
