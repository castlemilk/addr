"""Reproduce guided review decisions on the 56 portable Vicmap photos."""

from copy import deepcopy

import numpy as np
import pytest
from PIL import Image
from scripts.ml import roof_eave_choice as selector
from scripts.ml import roof_return_corners as model
from scripts.ml.training import check_eave_returns as replay
from scripts.ml.training.train_eave_returns import bridge
from shapely.geometry import Polygon, box

ROWS = [c["input"] for c in replay.read(replay.prior.OUT / "portable.json") if c["set"] == "local"]
GUIDES = replay.read(replay.OUT / "guides.json")
EDIT = {z["id"]: z for z in replay.read(replay.prior.OUT / "local-labels.json")}
SWINBURNE = "r1012-7-corner-163-pa340da45"
RECOVERED = {
    "r1012-7-corner-142-p6bf876b3",
    SWINBURNE,
    "r1012-7-corner-170-pfa2fce47",
    "r1012-7-corner-232-p25740262",
    "r1012-7-corner-234-pf0184415",
}


def inputs(row):
    raw = GUIDES[row["id"]]
    im = replay.image(row)
    roof = replay.footprint(row["eave"])
    return im, roof, row["metresPerPixel"], replay.footprint(raw) if raw else None


def test_sources():
    replay.verify(replay.OUT / "guides.json", replay.GUIDES)
    assert len({r["id"] for r in ROWS}) == 56
    assert RECOVERED <= {r["id"] for r in ROWS}
    for row in ROWS:
        raw = GUIDES[row["id"]]
        if raw:
            assert raw["revision"] == 1 and raw["photo"] == row["image"]["sha256"]
            assert raw["frame"] == row["sourceFrame"]
            assert raw["source"].startswith("sam")


@pytest.mark.parametrize("row", ROWS, ids=lambda r: r["id"])
def test_portable_review(row):
    uid = row["id"]
    im, roof, g, guide = inputs(row)
    b = {"source": "aerial", "roofForm": {"family": "mixed"}, "lines": []}
    original = deepcopy(b)
    assert selector.review(b, im, roof, g) is None
    p = selector.review(b, im, roof, g, detector_outline=guide)
    assert b == original
    if uid not in RECOVERED:
        assert p is None
        return
    assert p and p["reviewOnly"]
    before = dict(reason="none", proposal=None, candidates=0)
    after = dict(reason="corner", proposal=p, candidates=1)
    # Also checks conservation of area, disjointness and preservation of marked roof.
    scored = replay.comparison(row, EDIT[uid], before, after, True)
    assert scored["after"]["outcome"] == "improved"
    old, new = scored["corners"]
    assert new["hits"] == old["hits"] + 1 and new["extras"] == old["extras"]
    assert new["iou"] > old["iou"]
    if uid == SWINBURNE:
        assert new["iou"] == pytest.approx(0.821633, abs=1e-6)
        assert np.linalg.norm(np.asarray(p["turn"]) - [66.10337, 130.8241]) * g < 0.60


@pytest.mark.parametrize(
    "guard",
    [
        dict(checked=True),
        dict(geometry_reviewed=True),
        dict(humanEdited=True),
        dict(locked=True),
        dict(roofForm=dict(family="low-slope")),
        dict(lines=[{"source": "aerial"}]),
        dict(roofFaces=[{}]),
    ],
)
def test_no_rewrite(guard):
    im, roof, g, guide = inputs(next(r for r in ROWS if r["id"] == SWINBURNE))
    graph = {"source": "aerial", "roofForm": {"family": "mixed"}, **guard}
    assert model.review(graph, im, roof, g, guide) is None


def test_no_proposal_on_missing_or_different_roof():
    im, roof, g, _ = inputs(next(r for r in ROWS if r["id"] == SWINBURNE))
    graph = {"source": "aerial", "roofForm": {"family": "mixed"}}
    for guide in (None, roof, box(0, 0, 40, 40), Polygon()):
        assert model.review(graph, im, roof, g, guide) is None
    assert model.options(Image.new("RGB", im.size, "grey"), roof, g) is None


def test_fill_only_one_step_for_training():
    stepped = Polygon([(0, 0), (80, 0), (80, 70), (60, 70), (60, 100), (0, 100)])
    assert bridge(stepped, 0.1).equals(box(0, 0, 80, 100))
    assert bridge(box(0, 0, 80, 100), 0.1) is None
    assert stepped.area == 7400


def test_snapshot_refuses_changed_vertices_and_automatic_use():
    replay.verify(replay.OUT / "lock.json", replay.LOCK)
    lock = replay.read(replay.OUT / "lock.json")
    result = deepcopy(lock)
    replay.verify_replay(result, lock)
    with pytest.raises(SystemExit, match="Review required"):
        replay.verify_replay(result, lock, require_clean=True)
    result["decisions"]["local"][SWINBURNE] = "changed"
    with pytest.raises(ValueError, match="Changed decision"):
        replay.verify_replay(result, lock)


def test_residual_is_not_cleared_by_one_gain():
    row = next(r for r in ROWS if r["id"] == SWINBURNE)
    im, roof, g, guide = inputs(row)
    p = model.inspect(im, roof, g, guide)
    old = dict(reason="skip", proposal=None, candidates=0)
    result = replay.comparison(row, EDIT[SWINBURNE], old, p, True)
    assert result["after"]["outcome"] == "improved"
    assert result["residual"] == [True, True]


def test_prior_correction_takes_precedence(monkeypatch):
    im, roof, g, guide = inputs(next(r for r in ROWS if r["id"] == SWINBURNE))
    monkeypatch.setattr(model, "detect", lambda *args: dict(ring=[]))
    graph = {"source": "aerial", "roofForm": {"family": "mixed"}}
    assert selector.review(graph, im, roof, g, detector_outline=guide) is None
