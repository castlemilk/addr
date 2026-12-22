"""Regression checks for extensions adjoining a pitched roof."""

import gzip
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from scripts.ml import roof_side_pitches as model
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

OUT = Path("docs/mooroolbark-residential/side-pitches")
SQUARE = box(0, 0, 120, 120)
CENTRE = np.array([6.0, 6.0])
RAYS = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]])


@pytest.mark.parametrize(
    "flag",
    [
        "canopyEave",
        "shadowPlanes",
        "terraceSteps",
        "heightSource",
        "roof_line_edits",
        "geometry_reviewed",
        "roofAttachments",
        "sidePitches",
    ],
)
def test_guard_immutable(flag):
    g = dict(roofForm={"family": "pitched"}, lines=[], source="aerial")
    g[flag] = True
    assert model.revise(g, None, SQUARE, 0.1) is g


def test_flat_and_human_faces_untouched():
    g = dict(roofForm={"family": "low-slope"}, lines=[], source="aerial")
    for graph in (g, {**g, "roofForm": {"family": "mixed"}, "roofFaces": [{"humanEdited": True}]}):
        assert model.revise(graph, None, SQUARE, 0.1) is graph


def test_span_requires_opposing_visible_edges():
    ends = CENTRE + RAYS * 3
    fit = dict(centre=CENTRE, ends=ends, feet=ends + np.array([[0, 3], [0, 3], [0, -3], [0, -3]]))
    segs = np.stack([np.tile(CENTRE, (4, 1)), CENTRE + 3.35 * RAYS], 1)
    for mask in [[0], [0, 1]]:
        assert model.shared_span(SimpleNamespace(segments=segs[mask]), fit) is fit
    with patch.object(model.core.geom.image, "to_edge", return_value=np.full(4, 2.82)):
        out = model.shared_span(SimpleNamespace(segments=segs[[1, 3]]), fit)
    delta = model.norm(out["ends"] - ends, axis=1)
    assert np.allclose(delta, 0.25)
    assert np.allclose(out["feet"][:, 0], out["ends"][:, 0])
    assert fit["ends"] is ends


def test_independent_crease_and_missing_axis_are_protected():
    info = dict(step=True, independent=True, unequal=True, refitted=True)
    assert not model.admit(info, True)
    assert not model.admit(info, False)
    normal = dict(
        **{**info, "independent": False, "unequal": False},
        inner=[0.8, 0.9, 0.1, 0.05],
        wings=[0.8] * 4,
        quality=1.3,
        p=[0.9] * 4,
        confidence=0.9,
    )
    assert not model.admit(normal, False)
    assert model.admit({**normal, "inner": [0.8] * 4}, False)


def test_weak_demotion_untyped_only():
    line = dict(id="a", kind="valley", points=[[1, 1], [9, 9]])
    b = dict(lines=[line], roofFaces=[{"id": "1"}])
    with (
        patch.object(model, "meeting", return_value=None),
        patch.object(model, "candidates", return_value=([(line, 0.04, 0.01)], [])),
    ):
        h = model.apply(b, b, None, None, None, None, {"refer": 0.08})
    assert h["roofFaces"] == b["roofFaces"]
    assert not h["lines"] and b["lines"] == [line]
    assert h["visibleSeams"][0]["kind"] == "unclassified"
    assert h["visibleSeams"][0]["reviewOnly"]
    assert h["faceAudit"]["status"] == "needs review"


def test_unequal_wing_partition():
    tips = np.array(
        [[12, 6], [12, 12], [6, 12], [0, 12], [0, 6], [0, 0], [6, 0], [12, 0]], dtype=float
    )
    ends = CENTRE + RAYS * 3
    ends[0] = [12, 12]
    feet = ends + [[0, 0], [0, 3], [0, -3], [0, -3]]
    ctx = SimpleNamespace(ring=tips[1::2])
    b = dict(lines=[], roofFaces=[], visibleSeams=[])
    fit = dict(centre=CENTRE, tips=tips, ends=ends, feet=feet, confidence=0.9, direct=0)
    h = model.mixed_faces(b, ctx, SQUARE, 0.1, fit)
    cells = [Polygon(f["ring"], f["holes"]) for f in h["roofFaces"]]
    assert len(cells) == 8
    assert len(h["pitchReturns"]) == 3
    assert all(v["reviewOnly"] and len(v["faces"]) == 2 for v in h["pitchReturns"])
    assert all(len(v["faces"]) == 2 for v in h["lines"])
    assert sum(x.area for x in cells) == pytest.approx(SQUARE.area)
    assert unary_union(cells).symmetric_difference(SQUARE).area < 1e-6


def test_sealed_batches():
    card, _ = model.weights()
    old, new = [
        json.loads((OUT / name).read_bytes()) for name in ("replay-seal.json", "fresh-seal.json")
    ]
    assert old["version"] == new["version"]
    assert new["version"]["engine"] == card
    assert card["thresholds"] == model.digest(OUT / "calibration.json")
    assert set(old["files"]).isdisjoint(new["files"])
    assert len(new["files"]) == 836
    inputs = json.loads((OUT / "sample.json").read_bytes())["inputs"]
    withheld = {v["tile"] for v in inputs}
    assert len({v["sha"] for v in inputs}) == 836
    train = set(card["train"]["tiles"])
    dev = set(card["calibration"]["tiles"])
    assert train.isdisjoint(dev) and (train | dev).isdisjoint(withheld)
    assert {v["id"] for v in inputs} == set(new["files"])


def test_regressions():
    summary = json.loads((OUT / "comparison.json").read_bytes())
    assert summary["casesSha256"] == model.digest(OUT / "cases.jsonl.gz")
    groups = summary["groups"]
    assert groups["four_rejected"]["after"]["matches"] == 16
    assert groups["four_rejected"]["after"]["false"] == 0
    assert groups["controls"]["changed"] == groups["registered"]["changed"] == 0
    assert groups["extension"]["after"]["false"] < groups["extension"]["before"]["false"]
    with gzip.open(OUT / "cases.jsonl.gz") as rows:
        keep = {
            c["id"].split("-")[0]: c
            for c in map(json.loads, rows)
            if c["id"].startswith(
                ("ID_C25F6CC1-", "ID_935228C1-", "ID_ADB2ACE6-", "4fa078ff5ac6a8d4")
            )
        }
    s = keep["ID_C25F6CC1"]
    assert s["before"]["score"]["false"] == 2
    assert s["after"]["score"]["false"] == s["after"]["score"]["misses"] == 0
    for uid in ("ID_ADB2ACE6", "4fa078ff5ac6a8d4", "ID_935228C1"):
        assert not keep[uid]["changes"]
        assert keep[uid]["after"]["lines"] == keep[uid]["before"]["lines"]
