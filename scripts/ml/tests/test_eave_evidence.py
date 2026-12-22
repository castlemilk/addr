"""Replay both a useful shift and a false shadow extension on locked photo grids."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from scripts.ml import roof_eave_conflicts as conflicts
from scripts.ml import roof_eave_displacement as route
from scripts.ml import roof_eave_evidence as edges
from shapely import Polygon, box

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "docs/roof-model-loops/eave-evidence"
TEMP = ROOT / ".run/roof-model-loop/eave-evidence"


def read(name):
    return json.loads((DATA / f"{name}.json").read_text())


@pytest.fixture(scope="module")
def rows():
    path = DATA / "confirm/predictions.json"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == read("confirm/locked")["drawings"]
    return read("confirm/predictions")


def test_scope_requires_real_shared_edge_and_substantial_spill():
    p = box(0, 0, 120, 100)
    other = box(120, 0, 200, 100)
    whole = box(0, 0, 200, 100)
    assert route.scope(p, [other], 0.1, whole) == dict(adjoining=1, otherM2=80, scopeReview=True)
    assert not route.scope(p, [other], 0.1)["scopeReview"]
    assert not route.scope(p, [other], 0.1, box(0, 0, 121, 100))["scopeReview"]
    assert not route.scope(p, [box(123, 0, 200, 100)], 0.1, whole)["adjoining"]
    assert not route.scope(p, [box(120, 99, 200, 100)], 0.1, whole)["adjoining"]


def test_inherited_overlap_cannot_hide_an_equal_new_join():
    p = box(0, 0, 100, 100)
    before = box(-10, 0, 20, 100)
    other = box(100, 0, 140, 100)
    records = [before, before, other]
    a = conflicts.inspect(p, None, records, 0.1)
    assert a["status"] == "existing overlap" and a["before"] == 20 and a["added"] == 0
    b = conflicts.inspect(p, box(20, 0, 120, 100), records, 0.1)
    assert b["before"] == b["after"] == 20
    assert b["added"] == 20 and b["status"] == "new overlap"


def test_group_adjoining_units_without_counting_repeated_drawings():
    block = box(0, 0, 200, 100)
    a = ("A", box(0, 0, 100, 100), [("block", block)])
    b = ("B", box(100, 0, 200, 100), [("block", block)])
    c = ("C", box(200, 0, 300, 100), [("block", block)])
    assert not conflicts.related([a, a, c])
    assert conflicts.related([a, a, b, c]) == {"block": ["A", "B"]}


def test_shared_edge_only_and_missing_neighbours_are_distinct():
    p = box(0, 0, 100, 100)
    touch = box(100, 0, 130, 100)
    assert conflicts.inspect(p, None, None, 0.1)["status"] == "unknown"
    assert conflicts.inspect(p, None, [touch], 0.1)["before"] == 0
    with pytest.raises(ValueError):
        conflicts.inspect(p, None, [], 0)


def test_rectangle_proposals_preserve_steps_and_opposite_edge():
    stepped = Polygon([(60, 60), (165, 60), (165, 90), (180, 90), (180, 180), (60, 180)])
    assert edges.frame(stepped, 0.1, (250, 250, 3)) is None
    p = box(60, 60, 180, 180)
    frame = edges.frame(p, 0.1, (250, 250, 3))
    for i in range(4):
        q = edges.slide(frame, 0.1, i, 1.0)
        assert q.covers(p)
        assert q.area - p.area == pytest.approx(1200)
        assert len(set(q.exterior.coords) & set(p.exterior.coords)) == 2


def test_missing_heights_use_identical_optical_fallback_and_protect_neighbour(rows):
    v = next(r for r in rows if r["group"] == "confirm" and r["code"] == "R19")
    p = Polygon(v["p"])
    rgb = cv2.imread(str(TEMP / "confirm/blind/R19.png"))[:, :, ::-1].copy()
    assert hashlib.sha256(rgb.tobytes()).hexdigest() == v["sha"]
    with np.load(DATA / "colour.npz", allow_pickle=False) as m:
        pack = {"colour": dict(m)}
    prior = edges.optical.assess(rgb, p, v["g"])

    def check(z=None, near=()):
        return edges.propose(
            p, rgb, v["g"], prior, pack, read("operating")["policy"], height=z, near=near
        )

    expected = v["actions"]["colour"]
    assert check() == expected == check(np.full(rgb.shape[:2], np.nan, np.float32))
    assert expected["status"] == "offset"
    neighbour = Polygon(expected["proposal"]).difference(p)
    assert check(near=[neighbour])["reason"] == "neighbour conflict"


def test_archived_shift_and_false_shadow(rows):
    dd = read("../photo-alignment/example")
    case = next(r for r in rows if r["uid"] == dd["uid"] and r.get("layer") == "main")
    assert case["sha"] == dd["sha"]
    prior = case["actions"]["parent"]["proposal"]
    assert prior == case["actions"]["review"]["proposal"]
    assert Polygon(prior).hausdorff_distance(Polygon(dd["trace"])) * case["g"] < 0.22
    case = next(r for r in rows if r["uid"][3:11] == "05F22041" and r.get("layer") == "drawing")
    assert case["actions"]["parent"]["proposal"]
    assert case["actions"]["review"]["proposal"] is None


def test_no_successful_whole_shift_lost_and_disputes_retained():
    report = read("confirm/report")
    for key in ["first_shift", "confirm_shift", "replay_shift"]:
        assert report["cases"][key]
        for r in report["cases"][key]:
            a = r["values"]
            assert a["parent"]["maxM"] > 0.35 or a["review"]["maxM"] <= 0.35
    disputes = {k for k, r in report["scopes"].items() if r["scopeReview"]}
    assert disputes == {"H08", "H14", "confirmR15"}
    assert len(report["cases"]["disputes_source"]) == 9
    assert len(report["cases"]["same_scope"]) == 7
