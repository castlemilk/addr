"""Joint pitch fits, holes, labels and independent before/after guard rails."""

import gzip
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from scripts.ml import roof_gable_returns as returns
from scripts.ml import roof_joint_pitches as model
from scripts.ml.training.extra_joint_pitches import SkeletonTimeout, expired
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

OUT = Path("docs/mooroolbark-residential/joint-pitches")
G = 0.1
RING = np.array([[0.0, 0.0], [12.0, 0.0], [12.0, 12.0], [0.0, 12.0]])
CENTRE = np.array([6.0, 6.0])
TIPS = np.array(
    [
        [12.0, 6.0],
        [12.0, 12.0],
        [6.0, 12.0],
        [0.0, 12.0],
        [0.0, 6.0],
        [0.0, 0.0],
        [6.0, 0.0],
        [12.0, 0.0],
    ]
)
CTX = SimpleNamespace(ring=RING)
OUTLINE = box(0, 0, 120, 120)


def check_layout(h, n):
    assert h["faceAudit"]["openFolds"] == 0
    assert len(h["roofFaces"]) == len(h["lines"]) == n
    assert len(h["apexes"]) == 1
    assert all(
        len(line["faces"]) == 2 and np.allclose(line["points"][0], CENTRE / G)
        for line in h["lines"]
    )
    faces = [Polygon(f["ring"], f["holes"]) for f in h["roofFaces"]]
    assert sum(z.area for z in faces) == pytest.approx(OUTLINE.area)
    assert unary_union(faces).symmetric_difference(OUTLINE).area < 1e-6


@pytest.mark.parametrize("order", [list(range(8)), list(range(5)), [6, 7, 0, 1, 2]])
def test_closed_incident_faces(order):
    # Slopes run to real points on the eave, clear of the corners.
    tips = TIPS.copy()
    tips[1::2, 0] = [10, 2, 2, 10]
    b = dict(lines=[], roofFaces=[], visibleSeams=[])
    h = model.construct(b, OUTLINE, G, CTX, CENTRE, tips, order, 0.9, 1.2)
    check_layout(h, len(order))
    assert sum(v["kind"] == "valley" for v in h["lines"]) == len(order) // 2
    assert not b["lines"]
    assert model.revise(h, None, OUTLINE, G) is h
    assert returns.revise(h, None, OUTLINE, G) is h


def test_no_disconnected_branch_lost():
    b = dict(lines=[dict(kind="valley", points=[[0, 100], [24, 100]], id="independent")])
    assert model.construct(b, OUTLINE, G, CTX, CENTRE, TIPS, list(range(8)), 0.8, 1.18) is None
    assert model.partition(RING, CENTRE, TIPS[[0, 3, 1, 4]]) is None


def test_return_steps_do_not_inflate_valley_scores():
    ends = (TIPS[1::2] + CENTRE) / 2
    feet = TIPS[1::2].copy()
    feet[:, 0] = ends[:, 0]
    fit = dict(centre=CENTRE, tips=TIPS, ends=ends, feet=feet, confidence=0.8, quality=1.75)
    b = dict(lines=[], roofFaces=[], visibleSeams=[])
    tiny = Polygon(OUTLINE.exterior, [box(55, 45, 55.3, 45.4).exterior])
    h = returns.build(b, tiny, G, CTX, fit)
    check_layout(h, 8)
    assert sum(v["kind"] == "valley" for v in h["lines"]) == 4
    assert len(h["pitchReturns"]) == 4
    assert all(v["reviewOnly"] and len(v["faces"]) == 2 for v in h["pitchReturns"])
    assert len(tiny.interiors) == 1
    assert h["jointPitches"]["subpixelGapsM2"] == pytest.approx(0.0012)
    courtyard = Polygon(OUTLINE.exterior, [box(25, 25, 35, 35).exterior])
    assert not returns.build(b, courtyard, G, CTX, fit)


@pytest.mark.parametrize(
    "flag",
    [
        "shadowPlanes",
        "canopyEave",
        "heightSource",
        "roof_line_edits",
        "geometry_reviewed",
        "terraceSteps",
        "roofAttachments",
    ],
)
def test_immutable_sources(flag):
    graph = dict(roofForm={"family": "pitched"}, lines=[], source="aerial")
    graph[flag] = True
    assert model.revise(graph, None, OUTLINE, G) is graph
    assert returns.revise(graph, None, OUTLINE, G) is graph


def test_no_replacement_on_flat_or_human_surfaces():
    graph = dict(roofForm={"family": "low-slope"}, lines=[], source="aerial")
    for b in [
        graph,
        {**graph, "roofForm": {"family": "pitched"}, "roofFaces": [{"humanEdited": True}]},
    ]:
        assert model.revise(b, None, OUTLINE, G) is b
        assert returns.revise(b, None, OUTLINE, G) is b


def test_unchanged_other_engines_and_locked_outline():
    b = dict(lines=[])
    with patch.object(model.parent, "for_scene", return_value=b) as run:
        for k in ("branch-planes", "shadow-planes", False):
            assert returns.for_scene(None, None, None, OUTLINE, G, {}, include_wing_spans=k) is b
            assert run.call_args.kwargs["include_wing_spans"] == k
        assert (
            returns.for_scene(
                None, None, None, OUTLINE, G, {}, include_wing_spans="joint-pitches", lock_eave=True
            )
            is b
        )
        assert run.call_args.kwargs["include_wing_spans"] == "branch-planes"


def test_timeout_only_counts_skeleton_failures():
    with pytest.raises(SkeletonTimeout):
        expired(0, SimpleNamespace(f_globals={"__name__": "py_straight_skeleton.algorithm"}))
    with pytest.raises(TimeoutError, match="Unexpected"):
        expired(0, None)


def test_model_lineage_and_distinct_buildings():
    card, _ = model.weights()
    assert returns.threshold() > 0
    tiles = set(card["train"]["tiles"])
    assert not tiles.intersection(card["calibration"]["tiles"])
    study = json.loads((OUT / "sample.json").read_text())
    assert len(study["inputs"]) == len({r["sha"] for r in study["inputs"]}) == 400
    assert not (tiles | set(card["calibration"]["tiles"])).intersection(
        r["tile"] for r in study["inputs"]
    )


def test_sarnen_and_protected_roofs():
    file = OUT / "review-data/cases.jsonl.gz"
    assert model.digest(file) == json.loads((OUT / "checked.json").read_text())["casesSha256"]
    rows = {
        c["id"][:11]: c
        for c in map(json.loads, gzip.open(file))
        if c["examples"] or c.get("sarnen")
    }
    for key, marks, covered in [
        ("ID_6039DD23", 6, 30.0),
        ("ID_0FFB8CC2", 4, 31.0),
        ("ID_F6D94896", 4, 20.0),
    ]:
        case = rows[key]
        s = case["after"]["score"]
        assert (s["marks"], s["matches"], s["false"]) == (marks, 4, 0)
        assert s["coveredM"] > covered
        assert case["after"]["faces"] == 8
        assert case["after"]["apexes"] == 1
    pair = json.loads((OUT / "original-pair.json").read_text())["metres"]
    assert pair["after"] > pair["previous"] > pair["before"]
    for key in ["ID_ADB2ACE6", "4fa078ff5ac", "edit-4fa078"]:
        c = rows[key]
        assert c["before"]["lines"] == c["after"]["lines"]
        assert c["before"]["structureHash"] == c["after"]["structureHash"]
        assert c["before"]["score"] == c["after"]["score"]
        assert c["beforeRing"] == c["fittedRing"]


def test_rejected_fits_are_review_only():
    """The gallery can attach a proposal, but must serve the frozen drawing and scores."""
    original = {}
    for part, metrics in [
        ("review-data", "checked.json"),
        ("crossings", "crossings/result.json"),
    ]:
        file = OUT / part / "cases.jsonl.gz"
        assert model.digest(file) == json.loads((OUT / metrics).read_text())["casesSha256"]
        for c in map(json.loads, gzip.open(file)):
            assert c["id"] not in original
            original[c["id"]] = c
    previews = []
    for c in map(json.loads, gzip.open(OUT / "review/cases.jsonl.gz")):
        preview = c.pop("rejectedFit", None)
        assert c == original.pop(c["id"])
        if preview:
            assert not c["changes"]
            assert c["group"] == "survey"
            previews.append(preview["score"]["matches"])
    assert not original
    assert 0 in previews and 4 in previews
