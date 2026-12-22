"""Protect existing projections and independent roof splits."""

import cv2
import numpy as np
import pytest
from scripts.ml.roof_step_chain import (
    contact,
    cross_check,
    exposed_sides,
    frame,
    join_sides,
    repeating,
    side_inputs,
    signal,
)
from scripts.ml.training.replay_step_chain import base, wing_head
from scripts.ml.training.train_step_chain import OUT, PREVIOUS, digest, read, split_check
from shapely.geometry import Polygon


def local(code):
    case = next(r for r in read(OUT / "local.json")["cases"] if r["code"] == code)
    change = read(OUT / "predictions.json")["changes"][case["id"]]
    rgb = cv2.imread(str(OUT / case["src"]))[:, :, ::-1].copy()
    assert digest(OUT / case["src"]) == change["photo"]
    src = read(base.PREV / "predictions.json")["rows"][case["id"]]
    return case, change, rgb, src["g"]


@pytest.mark.parametrize("code,route", [("230", "tree return"), ("241", "contact")])
def test_native_direction_and_registration(code, route):
    case, change, rgb, g = local(code)
    contacts = read(OUT / "contacts.json")["rows"].get(case["id"], [])
    shared = [c["shared"] for c in contacts]
    head = wing_head()[0]
    pts = np.asarray(case["rings"]["prior"][:-1]) + case["offset"]
    for a in (pts, np.roll(pts[::-1], 2, axis=0)):
        options = [
            (origin, basis, s)
            for s, _, (_, basis, origin, *_) in side_inputs(Polygon(a), rgb, g, head, shared)
            if s
        ]
        assert len(options) == 1
        o, b, (raw, info) = options[0]
        assert info["route"] == route
        assert np.allclose(
            raw @ b / g + o, np.array(case["rings"]["new"][:-1]) + case["offset"], atol=0.01
        )
        assert change["review"]
        if code == "230":
            assert 1.0 < info["riseM"] < 1.15
            assert np.allclose((raw @ b / g + o)[1:3], [[266, 179], [264, 170]], atol=0.6)
            fit = exposed_sides(Polygon(raw @ b / g + o), rgb, g)
            assert np.allclose(fit["wideRing"], change["registration"]["wideRing"])
            assert np.allclose(fit["wideRing"][:4], (raw @ b / g + o)[:4])
            assert all(0.6 < edge["insetM"] < 0.9 for edge in fit["edges"].values())
        else:
            assert 1.0 < info["moveM"] < 1.2 and info["otherEdgeM"] > 0.5
            assert "1 MILLS PLACE" in contacts[0]["neighbour"]["address"]
            assert contacts[0]["main"]["property"] != contacts[0]["neighbour"]["property"]
            assert not list(s for s, _, _ in side_inputs(Polygon(a), rgb, g, head) if s)


def test_contact_needs_two_long_visible_edges():
    q = np.array([[0.0, 0.0], [10, 0], [10, 4], [0, 4]])
    ls = np.array([[[1, -1], [9, -1]], [[1, -1.6], [9, -1.6]]])
    shared = [[0, -1], [10, -1]]
    assert contact(q, ls[:1], shared) is None
    assert contact(q, ls, [[0, -2], [10, -2]]) is None
    updated, evidence = contact(q, ls, shared)
    assert np.allclose(updated[:2], shared)
    assert evidence["otherEdgeM"] == pytest.approx(0.6)


def test_no_single_corner_or_unstable_sides():
    q = np.array([[0.0, 0.0], [10, 0], [12, 1], [0, 3]])
    assert join_sides(q, q[:2]) is None
    assert signal(np.ones(80), np.ones(80)) == 0
    limits = read(OUT / "model.json")["limits"]
    steps = np.array([[0, -1], [5, -1], [5, 0], [7, 0], [7, 1], [10, 1]], float)
    assert not cross_check(steps, np.stack([steps[:2], steps[1:3]]), dict(signal=20), limits)
    assert repeating(q) is None
    assert np.allclose(frame(q, 1.0)[0], q)


def test_local_results_are_replayable():
    score = read(OUT / "local.json")
    pred = read(OUT / "predictions.json")
    older = read(PREVIOUS / "predictions.json")
    assert score["predictions"] == digest(OUT / "predictions.json")
    assert pred["base"] == digest(PREVIOUS / "predictions.json")
    assert pred["model"] == digest(OUT / "model.json")
    assert pred["contacts"] == digest(OUT / "contacts.json")
    assert score["references"] == read(PREVIOUS / "local.json")["references"]
    assert len({r["id"] for r in score["scores"]}) == 190
    assert sum(r["group"] == "edited" for r in score["scores"]) == 56
    rows = {r["code"]: r for r in score["scores"]}
    for code, r in rows.items():
        m = r["metrics"]
        if code not in ("230", "241"):
            assert m["prior"] == m["new"]
            assert m["reviewAfter"] == m["reviewBefore"]
    k = rows["227"]["id"]
    assert pred["changes"][k] == older["changes"][k]
    assert rows["241"]["metrics"]["new"]["falseAddition"]
    assert score["stats"]["accepted"]["new"]["iou"] == pytest.approx(1.0)
    assert score["stats"]["edited"]["prior"]["missed"] == {"wing": 2}
    assert score["stats"]["edited"]["new"]["missed"] == {"wing": 3}


def test_previous_fit_cannot_change_levels():
    p = Polygon([(0, 0), (4, 0), (4, 4), (0, 4)], holes=[[(1, 1), (2, 1), (2, 2), (1, 2)]])
    with pytest.raises(ValueError, match="protected"):
        base.forecast(p, {"outline": list(p.exterior.coords)})
    with pytest.raises(ValueError, match="Invalid"):
        base.forecast(Polygon(p.exterior), {"outline": [[0, 0], [1, 1], [1, 0], [0, 1]]})


def test_training_split_and_replay():
    model = read(OUT / "model.json")
    groups = split_check()
    assert model["sha"] == digest(OUT / "profile.npz")
    assert all(model[k]["split"] == groups[k] for k in ["train", "calibration"])
    assert model["limits"]["n"] == model["validation"]["straight"]["n"]
    assert model["validation"]["foliage"]["after"] < model["validation"]["foliage"]["before"]
    run = read(OUT / "challenge.json")
    assert run["earlier"] == digest(PREVIOUS / "challenge.json")
    assert run["split"] == groups
    assert len(run["trials"]) == 850
    a = run["totals"]["stairs"]
    assert (a["trials"], a["roofs"], a["before"]["missed"]) == (57, 33, 56)
    assert a["after"]["missed"] <= 35 and a["after"]["false"] == 0
    assert run["totals"]["canopy"]["worse"] == 0
    assert run["verified"]["stairs"]["worse"] == 0
    assert all(
        t["checked"][s][k] == t[s][k]
        for t in run["trials"]
        for s in ("before", "after")
        for k in ("hit", "false")
    )
    controls = read(OUT / "controls.json")
    assert run["source"] == controls["model"] == digest(OUT / "model.json")
    assert sum(group["roofs"] for group in controls["groups"].values()) == 3319
    assert not any(group["changes"] for group in controls["groups"].values())


def test_reload_profile_and_predict_without_vertex_hint():
    """Exercise the actual persisted weights in the training environment."""
    torch = pytest.importorskip("torch")
    from scripts.ml.roof_step_chain import predict_batch
    from scripts.ml.training.train_step_chain import WORK, weights
    from shapely import from_wkt

    torch.set_num_threads(2)
    net = weights()
    challenge = read(OUT / "challenge.json")
    test = read(WORK / "baseline.json")
    assert test["earlier"] == challenge["earlier"]
    probes = {"ED7ADF7B": 8, "164A268C": 14, "C303308C": 1}
    rows = []
    expected = []
    for b, r in zip(test["rows"], challenge["trials"], strict=True):
        if probes.get(b["id"][3:11]) != b["vertex"]:
            continue
        if b["kind"] != ("canopy" if "C303308C" in b["id"] else "stairs"):
            continue
        rgb = cv2.imread(b["image"]["path"])[:, :, ::-1].copy()
        old = from_wkt(b["old"])
        a = np.array(old.exterior.coords[:-1])
        for points in [a, np.roll(a[::-1], 3, axis=0)]:
            rows.append((Polygon(points), rgb, b["g"], [], None))
            expected.append(r)
    assert len(rows) == 6
    for result, r in zip(predict_batch(rows, net, wing_head()[0]), expected, strict=True):
        if "C303308C" in r["id"]:
            assert result is None
        else:
            assert result and r["after"]["hit"]
            assert result[0].hausdorff_distance(Polygon(r["outline"])) < 0.03
