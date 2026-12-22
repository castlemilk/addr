"""Physical, registration and release checks for the intersecting-plane trial."""

import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from scripts.ml import roof_plane_intersections as m
from scripts.ml import roof_plane_roles as roles
from shapely.geometry import LineString, Polygon, box

G = 0.125
ROOF = box(0, 0, 80, 80)


def graph(**kw):
    return {
        **dict(
            lines=[], visibleSeams=[], roofFaces=[], source="aerial", roofForm={"family": "pitched"}
        ),
        **kw,
    }


def edge(uid, kind, a, b, **extra):
    return dict(id=uid, kind=kind, points=[a, b], **extra)


@pytest.mark.parametrize(
    "protect",
    [
        dict(geometry_reviewed=True),
        dict(roof_line_edits=True),
        dict(canopyEave={"inferredSpans": [1]}),
        dict(roofForm={"family": "low-slope"}),
        dict(roofAttachments=[{}]),
        dict(terraceSteps=[{}]),
        dict(lines=[dict(source="human")]),
        dict(visibleSeams=[dict(source="reviewer")]),
        dict(lines=[dict(inferredUnderCanopy=True)]),
        dict(pitchReturns=[{}]),
        dict(heightSource="lidar"),
    ],
)
def test_leave_protected_roofs_intact(protect):
    h = graph(**protect)
    assert m.revise(h, None, ROOF, G) is h
    assert roles.revise(h, None, ROOF, G) is h


def test_registration_requires_several_independent_edges():
    p = np.zeros((140, 140, 3), dtype=np.uint8) + 25
    p[20:100, 38:118] = 190
    shape = box(30, 30, 110, 110)
    fit = m.registration.locate(Image.fromarray(p), shape, G)
    assert fit["edges"] == 4
    np.testing.assert_allclose(fit["offset"], [7.5, -10.5], atol=1.0)
    assert fit["after"] > fit["before"]
    p[:] = 30
    p[20:] = 190
    assert m.registration.locate(Image.fromarray(p), shape, G) is None


def test_no_false_shift_of_already_aligned_roof():
    p = np.zeros((155, 155, 3), dtype=np.uint8) + 35
    p[30:110, 30:110] = 174
    assert m.registration.locate(Image.fromarray(p), box(29.5, 29.5, 109.5, 109.5), G) is None


def test_weak_seams_do_not_override_crest():
    h = graph(lines=[edge("crest", "ridge", [60, 0], [60, 80])])
    proposal = np.array([[5, 5], [2, 2], [8, 2]])
    assert not m.paired(h, ROOF, G, proposal, 0.98, dict(both=0.9))
    assert len(h["lines"]) == 1


def test_commit_both_arms_together():
    h = graph()
    p = np.array([[5, 5], [2, 2], [8, 2]])
    out = m.paired(h, ROOF, G, p, 0.98, dict(both=0.9))
    assert len(out["lines"]) == 2
    assert out["lines"][0]["points"][0] == out["lines"][1]["points"][0]
    assert h == graph()
    assert m.paired(h, ROOF, G, p, 0.5, dict(both=0.9)) is None


def test_join_reaches_first_crest_and_stops():
    h = graph(lines=[edge("hip", "hip", [44, 0], [44, 80])])
    c = dict(
        start=np.array([0, 5]), axis=np.array([1, 0]), tip=np.array([5.7, 5]), value=0.9, second=0.6
    )
    out = m.eave_intersection(h, ROOF, G, c, dict(stop=0.7))
    p = out["lines"][-1]["points"]
    np.testing.assert_allclose(p[1], [44, 40], atol=1e-6)
    assert not LineString(p).crosses(LineString(h["lines"][0]["points"]))
    h["lines"].append(edge("near", "ridge", [22, 0], [22, 80]))
    assert m.eave_intersection(h, ROOF, G, c, dict(stop=0.7)) is None


def test_repartition_only_connected_untyped_cells():
    a, b = box(0, 0, 40, 80), box(40, 0, 80, 80)
    cells = [
        dict(id=k, ring=list(cell.exterior.coords[:-1]))
        for k, cell in zip("ab", [a, b], strict=True)
    ]
    line = edge("link", "unclassified", [40, 0], [40, 80], faces=["a", "b"])
    h = graph(roofFaces=cells, visibleSeams=[line])
    path = np.array([[2.0, 2.0], [7.0, 7.0]])
    out = m.add_arm(h, ROOF, G, path, 0.91)
    assert len(out["roofFaces"]) == 1 and out["roofFaces"][0]["subdivisionPending"]
    assert Polygon(out["roofFaces"][0]["ring"]).equals(ROOF)
    assert out["lines"][-1]["openInFace"] == out["roofFaces"][0]["id"]
    line["kind"] = "possible step"
    assert m.add_arm(h, ROOF, G, path, 0.91) is None


def test_meeting_moves_incident_lines_and_faces_together():
    center = [40, 40]
    rim = [[0, 0], [80, 0], [80, 80], [0, 80]]
    folds = [edge(str(k), "valley", corner, center) for k, corner in enumerate(rim)]
    cells = [
        dict(id=str(k), ring=[corner, rim[(k + 1) % 4], center]) for k, corner in enumerate(rim)
    ]
    h = graph(lines=folds, roofFaces=cells, apexes=[dict(point=center)])
    saved = deepcopy(h)
    result = m.move_meeting(h, ROOF, G, np.array([5.0, 5.0]), np.array([5.5, 5.25]))
    assert h == saved
    assert all(v["points"][1] == [44.0, 42.0] for v in result["lines"])
    assert all(f["ring"][-1] == [44.0, 42.0] for f in result["roofFaces"])
    assert sum(f["areaM2"] for f in result["roofFaces"]) == pytest.approx(100.0)
    assert result["apexes"][0]["point"] == [44.0, 42.0]
    assert m.move_meeting(h, ROOF, G, np.array([5.0, 5.0]), np.array([2.0, 5.0])) is None


def test_only_two_low_scores_can_defer_a_line_and_keep_its_geometry():
    q = edge("a", "valley", [0, 10], [30, 40], faces=["a", "b"])
    h = graph(lines=[q])
    scores = np.zeros((1, 6))
    card = dict(keep=dict(cut=0.05, portion=0.2))
    assert roles.apply(h, [q], scores, card, [0.4], [0.02]) is h
    assert roles.apply(h, [q], scores, card, [0.02], [0.4]) is h
    out = roles.apply(h, [q], scores, card, [0.01], [0.02])
    assert not out["lines"] and h["lines"] == [q]
    seam = out["visibleSeams"][0]
    assert seam["reviewOnly"] and seam["points"] == q["points"] and seam["faces"] == q["faces"]


def test_model_split_contract():
    card, _ = m.weights()
    head, _ = roles.weights()
    assert head["parent"] == card["sha256"]
    assert set(card["train"]["tiles"]).isdisjoint(card["calibration"]["tiles"])
    assert set(head["tiles"]).issubset(card["calibration"]["tiles"])
    ids = set()
    hashes = set()
    for sample in ("sample", "confirmation"):
        path = Path("docs/mooroolbark-residential/plane-intersections") / (sample + ".json")
        rows = json.loads(path.read_bytes())["inputs"]
        assert len(rows) == 400
        for r in rows:
            assert r["id"] not in ids and r["sha"] not in hashes
            assert r["tile"] not in card["train"]["tiles"] + card["calibration"]["tiles"]
            ids.add(r["id"])
            hashes.add(r["sha"])
