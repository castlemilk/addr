"""One-sided gables, independent evidence layers and conservative routing."""

import gzip
import json
from types import SimpleNamespace

import numpy as np
import pytest
from scripts.ml import roof_layered_pitches as model
from scripts.ml.training.layered_pitch_sources import OUT, digest
from shapely.geometry import Polygon, box
from shapely.ops import unary_union


def tee():
    r = np.asarray([[4, 0], [10, 0], [10, 3], [14, 3], [14, 11], [0, 11], [0, 3], [4, 3]], float)
    ctx = SimpleNamespace(ring=r, sides=np.roll(r, -1, axis=0) - r, shape=Polygon(r))
    wing = next(v for v in model.core.wings(ctx) if v.edge == 0)
    graph = dict(
        lines=[dict(id="main", kind="ridge", points=[[0, 70], [140, 70]])],
        roofFaces=[],
        apexes=[],
        visibleSeams=[],
    )
    return graph, ctx, Polygon(r * 10), wing


def test_tees_share_crest_and_keep_plane_areas():
    graph, ctx, shape, wing = tee()
    option = np.array([[7, 7.1], [4, 3], [10, 3]])
    h = model.build(graph, ctx, shape, 0.1, wing, option, 0.82)
    assert h["layeredPitches"]["sharedPoint"] == [70, 70]
    cells = [Polygon(c["ring"], c["holes"]) for c in h["roofFaces"]]
    assert len(cells) == 5 and unary_union(cells).equals(shape)
    assert sum(c.area for c in cells) == pytest.approx(shape.area)
    assert len(h["lines"]) == 5
    assert all(len(v["faces"]) == 2 and [70, 70] in v["points"] for v in h["lines"])
    assert len(graph["lines"]) == 1


def test_never_overwrite_an_independent_crossing():
    graph, ctx, shape, wing = tee()
    graph["lines"].append(dict(id="other", kind="hip", points=[[40, 0], [80, 54]]))
    assert (
        model.build(graph, ctx, shape, 0.1, wing, np.array([[7, 7], [4, 3], [10, 3]]), 0.82) is None
    )


def test_review_seams_do_not_become_accepted_lines():
    graph, ctx, shape, wing = tee()
    graph["visibleSeams"] = [
        dict(id="orphan", reviewOnly=True, kind="unclassified", points=[[1, 32], [31, 35]])
    ]
    h = model.build(graph, ctx, shape, 0.1, wing, np.array([[7, 7], [4, 4], [10, 4]]), 0.82)
    assert h["visibleSeams"] == graph["visibleSeams"]
    assert len(h["pitchReturns"]) == 2 and all(q["reviewOnly"] for q in h["pitchReturns"])
    assert h["faceAudit"]["uncertainBoundaries"] == 3
    assert model.apply(h, None, shape, 0.1) is h


@pytest.mark.parametrize(
    "flag",
    [
        "roof_line_edits",
        "geometry_reviewed",
        "canopyEave",
        "shadowPlanes",
        "terraceSteps",
        "roofAttachments",
        "jointPitches",
        "pitchReturns",
        "sidePitches",
        "heightSource",
    ],
)
def test_immutable(flag):
    graph = dict(roofForm={"family": "pitched"}, lines=[], source="aerial")
    graph[flag] = True
    assert model.apply(graph, None, box(0, 0, 120, 120), 0.1) is graph


def test_flat_human_and_disagreeing_evidence():
    graph = dict(roofForm={"family": "low-slope"}, lines=[], source="aerial")
    for b in [
        graph,
        {**graph, "roofForm": {"family": "pitched"}, "roofFaces": [dict(humanEdited=True)]},
    ]:
        assert model.apply(b, None, box(0, 0, 120, 120), 0.1) is b
    policy = dict(direct=0.04, normal=0.2, optical=0.04)
    graph["lines"] = [dict(id="crease", kind="valley", points=[[1, 1], [2, 2]])]
    qc = dict(id="crease", support=0, normal=0.02, stroke=0.01)
    for field in ["support", "normal", "stroke"]:
        assert model.refer(graph, [{**qc, field: 0.6}], policy, "detail") is graph
    assert model.refer(graph, [qc], policy, "native") is graph
    h = model.refer(graph, [qc], policy, "detail")
    assert h["lines"] == [] and h["visibleSeams"][0]["reviewOnly"]
    assert h["visibleSeams"][0]["possibleKind"] == "valley" and len(graph["lines"]) == 1


def test_contrast_respects_constant_and_dark_surfaces():
    gray = np.full((50, 50, 1), 40, np.float32)
    ctx = SimpleNamespace(detail=gray, g=0.1)
    assert np.abs(model.core.layers(ctx)[:, :, :2]).max() < 1e-4
    gray[:, 25] = 80
    ink = model.core.layers(ctx)
    assert np.all(np.isfinite(ink))
    assert (ink[:, 25, 0] > 1).all()
    assert np.array_equal(gray[:, :, 0], ink[:, :, 2])


def test_model_and_evaluation_partitions():
    card, _ = model.weights()
    assert card["thresholds"] == digest(OUT / "calibration.json")
    tiles = [set(card[k]["tiles"]) for k in ("train", "calibration")]
    assert not tiles[0] & tiles[1]
    sample = json.loads((OUT / "sample.json").read_text())["inputs"]
    assert len({v["sha"] for v in sample}) == len({v["id"] for v in sample}) == 733
    assert not {v["tile"] for v in sample}.intersection(set.union(*tiles))


def test_continuation_must_be_connected_at_a_crest():
    v = dict(id="v", kind="valley", points=[[0, 0], [30, 30]])
    hip = dict(id="h", kind="hip", points=[[32, 30], [62, 60]])
    ridge = dict(id="r", kind="ridge", points=[[32, 30], [65, 12]])
    link = dict(id="k", kind="hip", points=[[30, 30], [32, 30]])
    assert not model.through_junction(v, [v, hip, ridge], 0.1)
    assert model.through_junction(v, [v, hip, ridge, link], 0.1)
    assert not model.through_junction(v, [v, hip, link], 0.1)
    assert not model.through_junction(
        v, [v, {**hip, "points": [[32, 30], [32, 60]]}, ridge, link], 0.1
    )


def test_regression_photos_and_independent_scores():
    report = json.loads((OUT / "comparison.json").read_text())
    assert digest(OUT / "cases.jsonl.gz") == report["casesSha256"]
    with gzip.open(OUT / "cases.jsonl.gz") as cases:
        rows = {c["id"]: c for c in map(json.loads, cases)}
    assert len(rows) == 3236
    for key in ["ID_E2ACC819-", "ID_863FAE22-"]:
        c = next(r for uid, r in rows.items() if uid.startswith(key))
        assert c["after"]["score"]["matches"] == 2 and not c["after"]["score"]["false"]
        assert c["layer"]["sharedPoint"]
    for key in ["4fa078ff5ac6a8d4", "ID_ADB2ACE6-"]:
        c = next(r for uid, r in rows.items() if uid.startswith(key))
        assert c["before"]["lines"] == c["after"]["lines"]
    for c in rows.values():
        assert not c["lost"]
        assert c["beforeRing"] == c["fittedRing"]
    for batch in ["reserved", "unseen"]:
        q = report["groups"][batch]
        assert q["after"]["false"] < q["before"]["false"]
        assert q["after"]["coveredM"] >= q["before"]["coveredM"]
