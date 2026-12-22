"""Disjoint data, cold end-to-end selection and whole-footprint safeguards."""

import cv2
import numpy as np
import pytest
from scripts.ml.roof_turn_endpoints import finish, hip_junctions
from scripts.ml.roof_turn_selection import candidates, select
from scripts.ml.training.replay_turn_selection import targets
from scripts.ml.training.train_turn_selection import (
    OUT,
    PREV,
    digest,
    profile_net,
    read,
    split_check,
    weights,
)
from shapely import from_wkt
from shapely.geometry import Polygon


def test_archive_and_training_partitions():
    model = read(OUT / "model.json")
    assert model["splits"] == split_check()
    assert model["parent"] == digest(PREV / "model.json")
    assert model["weights"] == digest(PREV / "returns.npz")
    assert model["train"]["roofs"] == 7458 and model["calibration"]["roofs"] == 1232
    assert model["train"]["fits"] == model["whole"]["training"] == 1858
    for name in ("local", "challenge", "sensitivity", "controls"):
        result = read(OUT / (name + "-selected.json"))
        assert result["base"] == digest(
            PREV / ("predictions.json" if name == "local" else name + ".json")
        )
        assert result["model"] == digest(OUT / "model.json")


def test_227_and_all_controls_survive():
    pred = read(OUT / "predictions.json")
    local = read(OUT / "local.json")
    assert pred["base"] == digest(PREV / "predictions.json")
    assert local["predictions"] == digest(OUT / "predictions.json")
    assert local["references"] == read(PREV / "local.json")["references"]
    assert len({r["id"] for r in local["scores"]}) == 190
    assert sum(r["group"] == "edited" for r in local["scores"]) == 56
    case = next(r for r in local["cases"] if r["code"] == "227")
    assert pred["changes"][case["id"]] == read(PREV / "predictions.json")["changes"][case["id"]]
    for k, old in [("new", "prior"), ("reviewAfter", "reviewBefore")]:
        assert case["rings"][k] == case["rings"][old]
        assert all(r["metrics"][k] == r["metrics"][old] for r in local["scores"])
    controls = read(OUT / "controls.json")["groups"]
    assert sum(r["roofs"] for r in controls.values()) == 3319
    assert not any(r["changes"] for r in controls.values())


def test_patch_success_requires_other_corners_and_whole_roof():
    experiment = read(OUT / "challenge.json")
    stairs = experiment["totals"]["stairs"]
    assert stairs["before"]["missed"] == 25 and stairs["after"]["missed"] <= 18
    assert not stairs["after"]["false"] and not stairs["worse"]
    assert experiment["totals"]["canopy"]["after"] == experiment["totals"]["canopy"]["before"]
    focus = [t for t in experiment["trials"] if t["focus"]]
    assert len(focus) == 6
    assert all(t["after"]["hit"] and not t["before"]["hit"] for t in focus)
    for t in experiment["trials"]:
        if t["evidence"]:
            assert not t["corners"]["lost"] and t["wholeRoof"]["improved"]
            assert t["checked"]["hit"] and not t["checked"]["false"]
    moved = read(OUT / "sensitivity.json")["totals"]
    assert moved["trials"] == 113 and moved["before"]["false"] == moved["after"]["false"]
    assert moved["after"]["missed"] < moved["before"]["missed"] and not moved["worse"]


def test_oblique_endpoint_needs_both_hips_and_an_eave():
    heights = np.array([8.0, 1.0, 0.0])
    x = np.array([3.0, 9.0])
    lines = np.array(
        [[[11.0, 0.0], [14.0, 2.0]], [[11.0, 1.0], [12.0, 2.4]], [[11.0, 0.0], [16.0, 0.0]]]
    )
    assert np.allclose(hip_junctions(x, heights, lines), [3, 11])
    for i in range(3):
        assert np.allclose(hip_junctions(x, heights, np.delete(lines, i, axis=0)), x)


def test_cold_selection_no_side_hint_and_competing_fits():
    torch = pytest.importorskip("torch")
    torch.set_num_threads(2)
    model = read(OUT / "model.json")
    cases = read(OUT / "challenge.json")["trials"]
    examples = []
    desired = []
    for (x, _, _), t in zip(targets(), cases, strict=True):
        if t["kind"] != "stairs":
            continue
        good = t["focus"] or bool(t["evidence"])
        negative = (x["id"][3:11], x["vertex"]) in {
            ("C8BAE01B", 2),
            ("C7BF1435", 0),
            ("4A18F7C0", 4),
        }
        if not good and not negative:
            continue
        rgb = cv2.imread(x["image"]["path"])[:, :, ::-1].copy()
        a = np.array(from_wkt(x["old"]).exterior.coords[:-1])
        for ring in [a, np.roll(a[::-1], 2, axis=0)]:
            examples.append((Polygon(ring), rgb, x["g"]))
            desired.append(t)
    assert len(examples) == 20
    options = candidates(examples, profile_net(), weights())
    for context, items, t in zip(examples, options, desired, strict=True):
        out = finish(*context, items, model)
        if not t["evidence"]:
            assert out is None
            continue
        assert select(items + items, model) is None
        assert out is not None
        assert out[0].hausdorff_distance(Polygon(t["outline"])) < 0.04
        assert out[1]["route"] == t["evidence"]["route"]
        assert out[0].is_valid
        p, rgb, g = context
        assert candidates([(p, rgb, float("nan"))], None, None) == [[]]
