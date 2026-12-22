"""Interior branch generation, geometry safeguards and separation of survey labels."""

import gzip
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from scripts.ml import roof_branch_planes as m
from shapely.geometry import LineString, Polygon, box

OUT = Path("docs/mooroolbark-residential/branch-planes")
P = box(0, 0, 100, 100)
G = 0.1


@pytest.mark.parametrize(
    "extra",
    [
        dict(roofForm={"family": "low-slope"}),
        dict(roofForm={"family": "unresolved"}),
        dict(geometry_reviewed=True),
        dict(roof_line_edits=True),
        dict(lines=[dict(source="human")]),
        dict(visibleSeams=[dict(checked=True)]),
        dict(roofFaces=[dict(humanEdited=True)]),
        dict(apexes=[dict(source="manual")]),
        dict(canopyEave={"inferredSpans": [1]}),
        dict(shadowPlanes={"mode": "joint"}),
        dict(pitchReturns=[1]),
        dict(heightSource="lidar"),
        dict(branchPlanes={"version": "trial"}),
    ],
)
def test_never_touch_existing_corrections_or_reviews(extra):
    b = dict(
        lines=[], visibleSeams=[], roofFaces=[], source="aerial", roofForm=dict(family="pitched")
    )
    b.update(extra)
    assert m.revise(b, None, P, G) is b


def test_uniform_photo_does_not_invent_a_branch():
    assert m.core.context(Image.new("RGB", (100, 100), "grey"), P, G, np.zeros(2), True) is None


def test_short_overrun_stops_on_hip_and_crossing_rejected():
    b = dict(lines=[dict(kind="hip", points=[[0, 50], [100, 50]])])
    for path in (np.array([[3.0, 1.0], [7.3, 5.3]]), np.array([[7.3, 5.3], [3.0, 1.0]])):
        trimmed = m.dock(b, P, G, path)
        assert LineString(trimmed).distance(LineString([[0, 5], [10, 5]])) < 0.0002
        assert not LineString(trimmed).crosses(LineString([[0, 5], [10, 5]]))
        assert max(abs(trimmed[:, 1] - trimmed[:, 0] + 2)) < 1.0e-6
    assert m.dock(b, P, G, np.array([[3.0, 1.0], [7.0, 9.0]])) is None


def test_shared_point_changes_both_lines_together_and_preserves_outlets():
    b = dict(
        lines=[
            dict(id="a", kind="valley", points=[[0.0, 20.0], [34.0, 50.0]]),
            dict(id="b", kind="valley", points=[[34.0, 50.0], [0.0, 80.0]]),
        ]
    )
    q = dict(p=[[0.67, [[3.0, 5.0], [0.0, 2.0], [0.0, 8.0]]]])
    h, _, gain = m.shift_tip(b, P, G, q)
    assert gain > 0 and b["lines"][0]["points"][1][0] == 34.0
    assert h["lines"][0]["points"] == [[0.0, 20.0], [30.0, 50.0]]
    assert h["lines"][1]["points"] == [[30.0, 50.0], [0.0, 80.0]]
    b["lines"].append(dict(id="c", kind="ridge", points=[[34.0, 50.0], [75.0, 50.0]]))
    assert m.shift_tip(b, P, G, q) is None


def test_two_arms_sharing_an_apex_do_not_displace_a_typed_crossing():
    b = dict(lines=[dict(kind="ridge", points=[[50, 0], [50, 100]])])
    with pytest.raises(ValueError):
        # Invalid column counts are never treated as a valid two-arm proposal.
        m.planes.paired(b, P, G, np.array([[4.0, 5.0], [7.0, 3.0]]), 0.9, dict(both=0))
    assert not m.planes.paired(
        b, P, G, np.array([[4.0, 5.0], [7.0, 3.0], [7.0, 7.0]]), 0.9, dict(both=0)
    )


def test_straight_new_crest_and_shared_pair_preserve_footprint():
    b = dict(
        lines=[dict(id="r", kind="ridge", points=[[49.0, 0.0], [49.0, 100.0]], faces=["a", "b"])],
        apexes=[dict(point=[49.0, 0.0])],
        roofFaces=[
            dict(id=key, ring=list(shape.exterior.coords)[:-1])
            for key, shape in (("a", box(0, 0, 49, 100)), ("b", box(49, 0, 100, 100)))
        ],
    )
    h = m.refit_crest(
        b, P, G, np.array([[5.0, 5.0], [8.0, 2.0], [8.0, 8.0]]), 0.65, np.array([0.0, 1.0])
    )
    assert h and h["lines"][0]["points"] == [[50.0, 0.0], [50.0, 100.0]]
    assert h["apexes"][0]["point"] == [50.0, 0.0]
    assert h["lines"][1]["points"][0] == h["lines"][2]["points"][0]
    assert sum(Polygon(f["ring"]).area for f in h["roofFaces"]) == P.area
    assert len(m.planes.base.previous(h)) == 2
    assert not m.refit_crest(
        b, P, G, np.array([[7.0, 5.0], [9.0, 3.0], [9.0, 7.0]]), 0.65, np.array([0.0, 1.0])
    )


def test_frozen_evaluation_never_enters_training_or_calibration():
    card, w = m.weights()
    assert set(w) == {"p", "s"} and set(m.decision_weights()) == {"keep", "match"}
    assert not set(card["train"]["tiles"]) & set(card["calibration"]["tiles"])
    blocked = set(card["train"]["tiles"] + card["calibration"]["tiles"])
    ids = set()
    photos = set()
    for file in (
        OUT.parent / "shadow-planes/confirmation/sample.json",
        OUT / "sample.json",
        OUT / "replication/sample.json",
    ):
        r = json.loads(file.read_bytes())["inputs"]
        assert len(r) == 400
        for v in r:
            assert v["tile"] not in blocked and v["id"] not in ids and v["sha"] not in photos
            ids.add(v["id"])
            photos.add(v["sha"])


def test_protected_roofs_are_identical_and_shared_arms_are_scored_one_to_one():
    with gzip.open(OUT / "cases.jsonl.gz") as f:
        rows = {r["id"]: r for r in map(json.loads, f)}
    for uid in (
        "4fa078ff5ac6a8d4",
        "edit-4fa078ff5ac6a8d4",
        "ID_ADB2ACE6-87A6-4153-BDDB-96CE39963E23",
    ):
        case = rows[uid]
        assert (
            case["before"]["lines"] == case["after"]["lines"]
            and case["beforeRing"] == case["fittedRing"]
        )
    assert rows["4fa078ff5ac6a8d4"]["aligned"]["after"]["score"]["matches"] == 4
    for uid in (
        "ID_D8658248-4B99-49E9-ADC6-119CFE5FEAB8",
        "ID_AD7E2AD5-6B9C-4E1E-87DD-15DCA63013D9",
    ):
        assert len(rows[uid]["recovered"]) == 2 and not rows[uid]["lost"]


def test_weak_support_restores_original_graph_and_all_cells(monkeypatch):
    from scripts.ml import roof_checked_branches as checked

    b = {"lines": [], "roofFaces": [{"id": "left"}, {"id": "right"}]}
    h = {
        "branchPlanes": {"mode": "dock", "support": 0.4},
        "lines": [{"id": "a"}],
        "roofFaces": [{"id": "merged"}],
    }
    monkeypatch.setattr(m, "revise", lambda *_: h)
    assert checked.revise(b, None, P, G) is b
    assert not checked.accept({"mode": "dock"})
    h["branchPlanes"]["support"] = 0.82
    assert checked.revise(b, None, P, G) is h
    assert checked.accept({"mode": "tip"})


def test_release_graph_preserves_clipped_evidence_and_calibration_groups():
    from scripts.ml import roof_checked_branches as checked

    card = json.loads((OUT / "guard.json").read_bytes())
    assert card["minimumSupport"] == checked.MINIMUM_SUPPORT
    with gzip.open(OUT / "cases.jsonl.gz") as f:
        rows = {s["id"]: s for s in map(json.loads, f)}
    assert checked.accept(rows["ID_3A01B7A1-73C1-4B60-AA10-5C16DAD11F2D"]["info"]["branch"])
    assert not checked.accept(rows["edit-267b0570989eeeb5"]["info"]["branch"])
