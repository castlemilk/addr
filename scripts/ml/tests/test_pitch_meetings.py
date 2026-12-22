"""Guard image fitting, pitch intersections, review boundaries and held-out weights."""

from copy import deepcopy

import numpy as np
import pytest
from PIL import Image
from scripts.ml import roof_pitch_meetings as m
from shapely.geometry import LineString, box

G = 0.125
S = box(0, 0, 80, 80)
POLICY = dict(layout=0.15, placement=0.0, add=0.45)


def drawing():
    return dict(
        source="aerial",
        roofForm=dict(family="pitched"),
        lines=[],
        roofFaces=[dict(id="a", ring=list(S.exterior.coords))],
        visibleSeams=[],
    )


@pytest.mark.parametrize(
    "flags",
    [
        dict(canopyEave={"cornerFit": {"extendedM": 1.6}}),
        dict(roofForm={"family": "low-slope"}),
        dict(roofForm={"family": "mixed"}),
        dict(geometry_reviewed=True),
        dict(lines=[dict(source="human")]),
        dict(lines=[dict(source="reviewer")]),
        dict(lines=[dict(heightSource="survey")]),
        dict(pitchMeetings={"version": "prior"}),
        dict(terraceSteps=True),
    ],
)
def test_leave_protected_roofs_and_canopy_unchanged(flags):
    b = {**drawing(), **flags}
    assert m.revise(b, None, S, G) is b


def test_checkpoint_verified_separate_spatial_groups():
    card, w = m.weights()
    assert len(w) > 0
    assert not set(card["train"]["tiles"]) & set(card["calibration"]["tiles"])
    assert card["train"]["columns"] == 135
    assert card["calibration"]["roles"]["placement"]["matched"] < 20
    assert card["policy"]["placement"] == 0


def test_bright_flashing_tracks_centre_not_either_flank():
    rgb = np.full((80, 80, 3), 60, dtype=np.uint8)
    rgb[:, 39] = 240
    line = [[40, 8], [40, 72]]
    measured = m.scan(rgb, G, line)
    np.testing.assert_allclose(measured["points"], [[39, 8], [39, 72]], atol=0.22)
    assert measured["cap"] and measured["gain"] > 0


def test_no_contrast_no_shift():
    rgb = np.zeros((80, 80, 3), dtype=np.uint8)
    np.testing.assert_array_equal(m.scan(rgb, G, [[7, 40], [71, 40]])["offset"], [0, 0])


def test_joint_solve_shares_one_point_on_the_face(monkeypatch):
    b = drawing()
    b["lines"] = [
        dict(id="1", kind="valley", points=[[12, 10], [12.3, 40]], openInFace="a"),
        dict(id="2", kind="valley", points=[[13, 41], [66, 43]], openInFace="a"),
    ]
    original = deepcopy(b)

    def fit(rgb, g, line, radius):
        return dict(
            points=np.array([[12.0, 10], [12, 41]] if line[0, 1] == 10 else [[13.0, 40], [66, 40]]),
            gain=6.0,
            after=50.0,
        )

    monkeypatch.setattr(m, "scan", fit)
    other = m.seam(b, Image.new("RGB", (80, 80)), G, S)
    assert other["lines"][0]["points"][1] == other["lines"][1]["points"][0] == [12.0, 40.0]
    assert b == original


def test_no_crossings_or_duplicate_lines():
    a = dict(id=1, points=[[10, 10], [60, 60]])
    for illegal in ([[10, 55], [55, 10]], [[15, 15], [40, 40]], [[10, 10], [95, 65]]):
        assert not m.legal([a, dict(id=2, points=illegal)], {2}, S, G)
    assert m.legal([a, dict(id=2, points=[[10, 10], [10, 60]])], {2}, S, G)


def test_template_only_proof_cannot_add_a_parallel_line():
    old = [dict(id=i, score=0.8, other=0.8, source=m.TEMPLATES[0]) for i in range(2)]
    assert m.choose([{}], old, POLICY) == ({}, None)


def test_weak_inferred_role_keeps_the_face_and_can_be_reviewed():
    b = drawing()
    old = dict(
        id="valley",
        points=[[5, 5], [60, 60]],
        kind="valley",
        faces=["f1", "f2"],
        source=m.TEMPLATES[0],
    )
    b["lines"].append(old)
    t = m.apply(b, S, G, [], [], [{**old, "score": 0.08, "other": 0.11}], POLICY)
    assert t["lines"] == [] and old["kind"] == "valley"
    assert t["visibleSeams"][0]["points"] == old["points"]
    assert t["visibleSeams"][0]["faces"] == old["faces"]
    assert t["visibleSeams"][0]["reviewOnly"]


def test_slanted_returns_retain_reflex_corner_and_terminate_inside():
    from shapely.geometry import Polygon

    shape = Polygon([(0, 0), (80, 0), (80, 42), (48, 42), (48, 80), (0, 80)])
    p = m.generate(m.geometry(Image.new("RGB", (81, 81)), shape, G))
    assert len(p) and np.min(np.linalg.norm(p - [48 * G, 42 * G], axis=2)) < 0.001
    assert all(shape.buffer(0.002 / G).covers(LineString(v / G)) for v in p)


def test_four_way_uses_the_common_crest_and_two_measured_arms():
    b = drawing()
    b["roofFaces"] = [
        dict(id=i, ring=list(square.exterior.coords))
        for i, square in enumerate(
            (box(0, 0, 40, 40), box(40, 0, 80, 40), box(40, 40, 80, 80), box(0, 40, 40, 80)), 1
        )
    ]
    for k, tip in enumerate([[40, 0], [80, 40], [40, 80], [0, 40]]):
        b["lines"].append(dict(id=f"r{k}", kind="ridge", points=[[40.0, 40.0], tip]))
    evidence = []
    for face, tip in [(1, [21, 21]), (3, [59, 59])]:
        coords = [[40.0, 40.0], tip]
        b["lines"].append(dict(id=f"v{face}", kind="valley", points=coords, openInFace=face))
        evidence.append(dict(score=0.9, support=0.8, fixed=False, line=np.multiply(coords, G)))
    detected = dict(k=0, line=[[5, 5], [7.4, 2.6]], score=0.8, confidence=0.72, support=0.83)
    assert m.crossed_returns(b, S, G, evidence, [], POLICY) is None
    spans, guide = m.crossed_returns(b, S, G, evidence, [detected], POLICY)
    fitted = m.add_cross(b, S, G, spans, guide)
    valleys = m.base.previous(fitted)
    assert len(valleys) == 4 and len(m.base.previous(b)) == 2
    assert len({q["openInFace"] for q in valleys}) == 4
    for q in valleys:
        assert [40.0, 40.0] in q["points"]
    b["lines"][0]["points"][0] = [39.0, 39.0]
    assert m.crossed_returns(b, S, G, evidence, [detected], POLICY) is None


def test_shared_elbow_requires_both_spans_and_single_face():
    q = dict(
        line=[[4.0, 4.0], [6.0, 6.0]],
        k=1,
        score=0.83,
        other=0.71,
        support=0.8,
        confidence=0.9,
        diag=0.98,
    )
    side = {**q, "k": 2, "line": [[4.0, 4.1], [1.8, 6.3]]}
    assert m.paired_arm(drawing(), S, G, q, [q], POLICY) is None
    t = m.paired_arm(drawing(), S, G, q, [q, side], POLICY)
    a, b = t["lines"]
    assert a["openInFace"] == b["openInFace"]
    assert a["points"][0] == b["points"][0]
