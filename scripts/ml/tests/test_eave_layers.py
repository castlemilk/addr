"""Geometry, rejection and reproducible cohort tests for the eave layer trial."""

import json
from pathlib import Path

import numpy as np
import pytest
from scripts.ml import roof_eave_layers as model
from scripts.ml.training import predict_eave_layers as engine
from scripts.ml.training.score_eave_layers import compare, surface
from shapely import Polygon, box

DOC = Path(__file__).resolve().parents[3] / "docs/roof-model-loops/eave-layers"
IMAGE = np.full((200, 200, 3), 110, np.uint8)
CORE = box(36, 46, 144, 130)
LOW = box(60, 130, 100, 165)
WHOLE = CORE.union(LOW)


def load(key):
    return json.loads((DOC / (key + ".json")).read_text())


def item():
    return dict(
        code="case",
        before=engine.coords(CORE),
        holes=[],
        full=engine.coords(WHOLE),
        decision="rear cover",
        overlap=0.0,
        g=0.1,
        frame=dict(state="local"),
    )


def test_separate_perimeter_and_layers():
    parts = model.splits(WHOLE, 0.1)
    assert any(a.patch.equals(LOW) for a in parts)
    assert model.splits(CORE, 0.1) == []
    assert model.splits(CORE.difference(box(40, 55, 60, 80)), 0.1) == []
    for a in parts:
        high, low = engine.projection(WHOLE, a)
        assert high.union(low).equals(WHOLE)
        assert high.intersection(low).area == 0


def test_full_recovery_earns_no_credit_for_an_unconfirmed_partition():
    r = item()
    r["layers"] = dict(proposed=engine.coords(CORE), cover=engine.coords(LOW), status="review")
    assert compare(r, WHOLE)["values"]["after"]["iou"] == 1
    t = surface(r, CORE, WHOLE)
    assert not t["found"] and t["values"]["after"]["iou"] < 1
    r["layers"]["status"] = "split"
    t = surface(r, CORE, WHOLE)
    assert t["found"] and t["values"]["after"]["iou"] == 1
    assert surface(r, WHOLE, WHOLE)["wrong"]
    r["layers"]["cover"] = engine.coords(box(60, 127, 100, 165))
    with pytest.raises(ValueError, match="Partition"):
        surface(r, CORE, WHOLE)


def test_false_add_and_cut():
    r = item()
    assert compare(r, CORE)["values"]["after"]["falseAdd"]
    assert not compare(r, WHOLE)["values"]["after"]["falseAdd"]
    r["full"] = engine.coords(box(40, 46, 144, 130))
    with pytest.raises(ValueError, match="cut"):
        compare(r, WHOLE)


@pytest.mark.parametrize("source", [None, np.zeros((24, 20, 3), dtype=np.uint8)])
def test_missing_or_cropped_photo(source):
    z = engine.predict(CORE, source, 0.1, [], {})
    assert z["decision"] == "unavailable" and "full" not in z


def test_protections_precede_any_extension(monkeypatch):
    monkeypatch.setattr(engine, "check_frame", lambda *_: dict(state="local"))
    monkeypatch.setattr(engine, "expand", lambda *_: (WHOLE, {}))
    monkeypatch.setattr(engine, "divide", lambda *_: {})
    assert "full" not in engine.predict(CORE, IMAGE, 0.1, None, {})
    assert "full" not in engine.predict(CORE, IMAGE, 0.1, [], {}, protected=True)
    assert "full" not in engine.predict(CORE, IMAGE, 0.1, [box(65, 135, 100, 158)], {})
    assert Polygon(engine.predict(CORE, IMAGE, 0.1, [], {})["full"]).equals(WHOLE)
    monkeypatch.setattr(engine, "check_frame", lambda *_: dict(state="shift"))
    assert engine.predict(CORE, IMAGE, 0.1, [], {})["decision"] == "check alignment"


def test_separate_tiles_photos_buildings():
    groups = load("split")["groups"]
    for field in (0, 1, 2):
        seen = set()
        for rows in groups.values():
            keys = {r[field] for r in rows if r[field] is not None}
            assert not seen.intersection(keys)
            seen.update(keys)


def test_sealed_replay_covers_every_local_record():
    rows = load("local")
    assert len({r["code"] for r in rows}) == len(rows) == 190
    for r in rows:
        if r["decision"] == "protected" or r["frame"]["state"] != "local":
            assert "full" not in r and "layers" not in r
        assert r["overlap"] == 0
        if "full" in r:
            assert Polygon(r["before"]).difference(Polygon(r["full"])).area * r["g"] ** 2 <= 0.01
    packet = load("packet")
    by_id = {r["code"]: r for r in rows}
    assert all(by_id[r["k"]]["sha"] == r["sha"] for r in packet.values())
    for spec in packet.values():
        if spec["n"] in (308, 232):
            r = by_id[spec["k"]]
            assert r["frame"]["halves"] > 1 and r["frame"]["state"] == "local"
            assert "full" in r and r["layers"]["status"] == "review"


def test_anchor_keeps_two_original_edges_in_either_direction():
    from scripts.ml.training import stable_eave_layers as stable
    from shapely.affinity import translate

    assert stable.anchored(CORE, WHOLE)
    assert stable.anchored(CORE, WHOLE.reverse())
    assert not stable.anchored(CORE, translate(WHOLE, 0.01, 0.01))
    assert not stable.anchored(CORE, box(36, 46, 151, 150))


def test_subpixel_void_is_preserved_on_both_surfaces():
    from scripts.ml.training import stable_eave_layers as stable

    hole = box(65, 129.7, 65.3, 130.1)
    source = WHOLE.difference(hole)
    assert stable.visible_shell(source).equals(WHOLE)
    hi, lo = stable.pieces(
        source, dict(status="split", proposed=engine.coords(CORE), cover=engine.coords(LOW))
    )
    assert hi.union(lo).equals(source)
    assert lo.intersection(hole).area == hi.intersection(hole).area == 0
    assert stable.visible_shell(WHOLE.difference(box(55, 67, 61, 78))) is None


def test_instability_blocks_a_split(monkeypatch):
    from scripts.ml.training import stable_eave_layers as stable

    item = dict(cover=engine.coords(LOW), proposed=engine.coords(CORE), status="split")
    monkeypatch.setattr(engine, "divide", lambda *_: dict(status="review"))
    decision = stable.stable(WHOLE, IMAGE, 0.1, item, {})
    assert decision["status"] == "review" and len(decision["checks"]) == 4
    assert item["status"] == "split"
    assert stable.pieces(WHOLE, decision)[0].equals(WHOLE)


def test_regressions_are_visible_and_held():
    x = load("comparison")
    assert x["metrics"]["accepted"]["changes"] == 0
    assert x["metrics"]["edited"]["first"]["falseAdd"] == 1
    assert x["metrics"]["edited"]["after"]["falseAdd"] == 0
    assert x["metrics"]["edited"]["after"]["misses"] == 50
    assert x["metrics"]["edited"]["worse"] == 0
    assert x["pooled"]["intact"]["after"]["wrong"] == 1
    assert sum(x["stages"].values()) == 50
    packet = {s["n"]: s["k"] for s in load("packet").values()}
    finals = {r["code"]: r for r in load("stable-local")}
    assert finals[packet[244]]["decision"] == "check other edges"
    assert "full" not in finals[packet[244]]
    assert "full" in finals[packet[245]] and "full" in finals[packet[218]]
    c = load("challenge")
    assert c["counts"]["crossing vetoes"] == 4
    assert all(
        e["frame"]["state"] == "shift" and not e["changed"]
        for e in c["examples"]
        if e["case"] == "shift"
    )
