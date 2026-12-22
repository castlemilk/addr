"""Regression cases for stepped outlines, including cases where the trial must stay off."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from scripts.ml import roof_stepped_eaves as engine
from shapely import Polygon, box

ROOT = Path(__file__).resolve().parents[3]
D = ROOT / "docs/roof-model-loops/stepped-eaves"


def read(name):
    return json.loads((D / (name + ".json")).read_text())


def test_true_return_beats_new_neighbour():
    p = box(0, 0, 12, 10)
    annexe = box(5, 10, 12, 16)
    q = p.union(annexe)
    assert engine.permit(p, q, 0.1, [])
    assert not engine.permit(p, q, 0.1, None)
    for peer in (box(7, 15, 18, 19), box(5, 16, 14, 21), box(5, 17, 14, 21)):
        assert not engine.permit(p, q, 0.1, [peer])
    assert engine.permit(p, q, 0.1, [box(8, 19, 15, 22)])
    assert not engine.permit(p, annexe, 0.1, [])


def test_no_work_on_openings_missing_peers_unusable_photos_and_assemblies():
    rgb = np.zeros((250, 250, 3), np.uint8)
    p = box(80, 80, 175, 175)
    hollow = p.difference(box(90, 90, 120, 120))
    for q, photo, near, lock in [
        (p, rgb, [None], False),
        (p, None, [], False),
        (hollow, rgb, [], False),
        (p, rgb, None, False),
        (p, rgb, [], True),
        (p, rgb, [], False),
    ]:
        _, actions, options = engine.recover(q, photo, 0.12, near, [], None, lock)
        assert not actions and not options


def test_cover_is_not_a_continuing_plane():
    x = np.zeros((2, 30))
    x[:, [0, 1, 2, 3, 12]] = [0.98, 0.95, 0.71, 0.84, 4]
    x[1, [8, 15, 16, 19, 27]] = [1, 0.98, 1, 4, -0.06]
    choices, paths = engine.decide(x, np.array([0.9, 0.1]))
    assert paths == ["wing", "bay"] and "trial" not in choices
    x[1, 26] = 0.6  # gap at cover join
    assert engine.decide(x, np.array([0.9, 0.1]))[0]["trial"] == 0
    x[0, 17] = 0.15  # lawn
    assert "trial" not in engine.decide(x, np.array([0.9, 0.1]))[0]


def test_no_shared_survey_and_weight_integrity():
    groups = read("splits")
    groups["repeat"] = read("replication")["manifest"]
    for column in range(3):
        seen = set()
        for rows in groups.values():
            here = {a[column] for a in rows if a[column]}
            assert not here & seen
            seen.update(here)
    for k in ("inside", "stop", "selector"):
        item = read("selector") if k == "selector" else read("fit")["weights"][k]
        assert hashlib.sha256((D / (k + ".npz")).read_bytes()).hexdigest() == item["sha"]


def test_keep_comparison_failures_visible():
    audit = read("audit")
    assert audit["hold"]
    for key, sha in audit["inputs"].items():
        assert hashlib.sha256((D / key).read_bytes()).hexdigest() == sha
    s = audit["scores"]
    assert s["local_accepted"]["changes"] == []
    assert s["local_edited"]["scores"]["trial"]["misses"] == 52
    assert s["local_edited"]["scores"]["trial"]["falseAdd"] == 0
    assert s["replica_wing"]["issues"] == ["repeat-361-wing"]
    assert s["replay_wing"]["issues"] == ["confirmation-17-wing"]
    peer = read("other-buildings")["results"]
    assert not peer["repeat-1657-clean"]["allowed"]
    assert not peer["unseen-253-clean"]["allowed"]
    for group in ("replica_clean", "replay_clean", "replay_wing", "replica_wing"):
        for code in s[group]["changes"]:
            assert peer[code]["allowed"] and not peer[code]["conflicts"]


@pytest.mark.parametrize(
    "n, expected",
    [
        (308, "bay"),
        (232, "turn"),
        (176, "bay"),
        (207, "bay"),
        (227, "protected"),
        (238, "protected"),
    ],
)
def test_archived_inputs_and_blocked_alternative(n, expected):
    prior = D.parent / "eave-routing"
    key = next(
        a["code"]
        for a in json.loads((prior / "extent.json").read_text())["audit"]
        if a["number"] == n
    )
    source = next(
        a
        for a in json.loads((prior / "predictions.json").read_text())["local"]
        if a["code"] == key
    )
    frozen = next(a for a in read("predictions")["local"] if a["code"] == key)
    second = next(a for a in read("second") if a["code"] == key)
    assert frozen["reason"] == expected
    assert second["accepted"] == (n == 232)
    if n in (227, 238):
        assert frozen["actions"] == {}
        return
    folder = (
        ".run/roof-model-loop/eave-routing/extent/chips"
        if frozen["pad"]
        else ".run/roof-redraw/returns/support/levels/wings/footprints/chips"
    )
    f = ROOT / folder / (key + ".png")
    if not f.exists():
        pytest.skip("Requires local Vicmap originals")
    assert hashlib.sha256(f.read_bytes()).hexdigest() == frozen["image"]
    rgb = cv2.imread(str(f))[:, :, ::-1].copy()
    g = source["g"]
    p = Polygon(np.array(source["before"]) + frozen["pad"])
    heads = [dict(np.load(D / (h + ".npz"))) for h in ("inside", "stop")]
    rank = dict(np.load(D / "selector.npz"))
    reason, actions, _ = engine.recover(p, rgb, g, [], heads, rank)
    assert reason == expected
    proposal = actions["trial"]
    np.testing.assert_allclose(
        np.array(proposal["ring"].exterior.coords) - frozen["pad"],
        frozen["actions"]["trial"],
        atol=1e-5,
    )
    peer = Polygon(proposal["rect"]).buffer(-0.3 / g)
    result, remaining, _ = engine.recover(p, rgb, g, [peer], heads, rank)
    assert result == "neighbour" and "trial" not in remaining
