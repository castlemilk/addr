"""Geometric evidence, independent splits and cold inference on original photos."""

import cv2
import numpy as np
import pytest
from scripts.ml.roof_turns import (
    WIDTH,
    Y,
    batch,
    labels,
    solve,
    straight_support,
    strength,
    transverse_offsets,
)
from scripts.ml.training.train_roof_turns import (
    CACHE,
    OUT,
    PRIOR,
    digest,
    profile_net,
    read,
    split_check,
    weights,
)
from shapely import from_wkt
from shapely.geometry import Polygon


def test_turn_targets_and_straight_edges():
    slopes = np.linspace(-1, 1, WIDTH)
    steps = np.repeat([-1.0, 0.0, 1.0], [20, 40, 20])
    mask = labels(np.stack([slopes, steps]))
    assert not mask[0].any()
    assert mask[1, 0, :, 19].max() > 200
    assert mask[1, 1, :, 59].max() > 200
    assert not mask[1, 1, :, 40].any()
    row = np.exp(-0.5 * ((Y[:, None] - steps) / 0.13) ** 2)
    fit = solve(np.vstack([(row / row.sum(0))[None], mask[1] / 255]), 12)
    assert fit and strength(fit[1]) > 0
    assert np.allclose(fit[1]["changes"], [3, 9], atol=0.16)
    tilted = np.array([[[0, -0.6], [4, -0.2]], [[4, -0.2], [10, 0.4]]])
    assert straight_support(10, tilted) > 0.98
    assert straight_support(10, tilted + [[[0, 0]], [[0, 1]]]) < 0.7


def test_shift_requires_different_perpendicular_edges():
    q = np.array([[0, 0], [12, 0], [12, 8], [9, 8], [9, 4], [6, 4], [6, 8], [3, 8], [3, 4], [0, 4]])
    ls = np.array([q[i : i + 2] + [0.65, 0] for i in (3, 5, 7)])
    assert transverse_offsets(q, ls) == pytest.approx((0.65, 3))
    assert transverse_offsets(q, np.repeat(ls[:2], 5, axis=0)) is None
    assert transverse_offsets(q, np.vstack([ls, ls - [1.2, 0]])) is None


def test_replay_hashes_and_splits():
    model = read(OUT / "model.json")
    head = read(OUT / "selector.json")
    assert model["parent"] == digest(PRIOR / "model.json")
    assert model["weights"] == digest(OUT / "returns.npz")
    assert head["model"] == digest(OUT / "model.json")
    assert 0.5 <= head["straightCutoff"] <= head["cutoff"] < 1
    assert head["calibration"]["straight"] == 0
    groups = split_check()
    assert model["training"]["split"] == groups["train"]
    assert model["calibration"]["split"] == groups["calibration"]
    run = read(OUT / "challenge.json")
    assert run["earlier"] == digest(PRIOR / "challenge.json")
    assert run["split"] == groups
    stress = read(OUT / "sensitivity.json")
    controls = read(OUT / "controls.json")
    pred = read(OUT / "predictions.json")
    for obj in [run, pred, controls, stress]:
        assert obj["selector"] == digest(OUT / "selector.json")
        assert obj.get("source", obj.get("model")) == head["model"]
    assert sum(g["roofs"] for g in controls["groups"].values()) == 3319
    assert not any(g["changes"] for g in controls["groups"].values())
    assert len(run["trials"]) == 850
    assert all(x["checked"][k] == x["after"][k] for x in run["trials"] for k in ("hit", "false"))
    stairs = run["totals"]["stairs"]
    assert (stairs["trials"], stairs["roofs"], stairs["before"]["missed"]) == (57, 33, 35)
    assert stairs["after"]["missed"] <= 25 and not stairs["after"]["false"] and not stairs["worse"]
    assert sum("diagnosis" in r for r in run["trials"]) == stairs["after"]["missed"]
    assert all(t["wholeRoof"]["improved"] for t in run["trials"] if t["evidence"])
    assert run["totals"]["canopy"]["before"] == run["totals"]["canopy"]["after"]
    s = stress["totals"]
    assert s["trials"] == 113 and s["after"]["false"] <= s["before"]["false"]
    assert s["after"]["iou"] > s["before"]["iou"] and s["worse"] <= 1


def test_gate_counts_roof_lost_elsewhere():
    from scripts.ml.training.check_roof_turns import whole_roof

    base = dict(missing=18.0, extra=19.0, iou=0.89)
    wrong = dict(missing=36.0, extra=10.0, iou=0.86, hit=True, false=False)
    report = whole_roof(base, wrong)
    assert report["missingChangeM2"] == 18 and not report["improved"]
    assert not whole_roof(base, dict(wrong, missing=2, iou=0.96, false=True))["improved"]
    assert whole_roof(base, dict(wrong, missing=2, iou=0.96))["improved"]


def test_keep_local_levels_and_contact_proposals():
    pred = read(OUT / "predictions.json")
    local = read(OUT / "local.json")
    assert local["predictions"] == digest(OUT / "predictions.json")
    assert pred["base"] == digest(PRIOR / "predictions.json")
    assert local["references"] == read(PRIOR / "local.json")["references"]
    assert len(local["scores"]) == 190
    assert sum(r["group"] == "edited" for r in local["scores"]) == 56
    assert all(r["metrics"]["new"] == r["metrics"]["prior"] for r in local["scores"])
    earlier = read(PRIOR / "predictions.json")
    for code in ("227", "230", "241"):
        uid = next(r["id"] for r in local["scores"] if r["code"] == code)
        assert pred["changes"][uid] == earlier["changes"][uid]


def test_reload_all_sides_without_target_hint():
    torch = pytest.importorskip("torch")
    torch.set_num_threads(2)
    raw = read(CACHE / "baseline.json")["rows"]
    previous = read(PRIOR / "challenge.json")["trials"]
    challenge = read(OUT / "challenge.json")["trials"]
    probes = {"ED7ADF7B": 9, "D9E259D4": 6, "164A268C": 8, "4A18F7C0": 3}
    rows = []
    expected = []
    for x, b, r in zip(raw, previous, challenge, strict=True):
        if r["kind"] != "stairs" or probes.get(r["id"][3:11]) != r["vertex"]:
            continue
        rgb = cv2.imread(x["image"]["path"])[:, :, ::-1].copy()
        prior = Polygon(b["outline"]) if b["outline"] else None
        a = np.asarray(from_wkt(x["old"]).exterior.coords[:-1])
        for pts in (a, np.roll(a[::-1], 3, axis=0)):
            rows.append((Polygon(pts), rgb, x["g"], prior))
            expected.append(r)
    assert len(rows) == 8
    result = batch(
        rows,
        profile_net(),
        weights(),
        read(OUT / "model.json")["limit"],
        read(OUT / "selector.json"),
    )
    for output, r in zip(result, expected, strict=True):
        if not r["evidence"]:
            assert output is None
        else:
            assert output and r["after"]["hit"]
            assert output[0].hausdorff_distance(Polygon(r["outline"])) < 0.04
            if "ED7ADF7B" in r["id"]:
                assert output[1]["otherSides"] >= 3 and output[1]["supersedes"]
