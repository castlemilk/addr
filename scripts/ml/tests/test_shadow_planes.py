"""Decisions on native evidence, eave returns and connected planes."""

import numpy as np
import pytest
from PIL import Image
from scripts.ml import roof_shadow_evidence as core
from scripts.ml import roof_shadow_planes as m
from scripts.ml import roof_shadow_wings as wings
from shapely.geometry import Polygon, box

G = 0.125
POLY = Polygon([(20, 70), (30, 70), (30, 90), (70, 90), (70, 83), (120, 83), (120, 20), (20, 20)])


def patch(mode="rail"):
    raw = np.full((128, 145, 3), 25, dtype=np.uint8)
    raw[:70] = [184, 145, 117]
    raw[70:83, 60:] = [153, 116, 91]
    if mode != "no-rim":
        raw[89:93] = 152
    if mode == "dark-roof":
        raw[:] = 36
    if mode == "canopy":
        raw[70:88, :60] = [19, 46, 21]
    if mode == "unbroken":
        raw[70:89] = [128, 105, 90]
    if mode == "wrong-colour":
        raw[70:83, 60:] = [75, 132, 175]
    if mode == "shadow-on-face":
        raw[83:89] = [184, 145, 117]
    return raw


@pytest.mark.parametrize("rotation", range(4))
@pytest.mark.parametrize("reverse", [True, False])
def test_shadow_return_anchored_to_two_eaves(rotation, reverse):
    ring = np.array(POLY.exterior.coords[:-1])
    expected = np.array([[59.5, 70], [59.5, 83]])
    raw = patch()
    for _ in range(rotation):
        for a in (ring, expected):
            a[:] = np.column_stack([a[:, 1], raw.shape[1] - 1 - a[:, 0]])
        raw = np.rot90(raw)
    if reverse:
        ring = ring[::-1]
    offset = np.array([1.0, -3.0])
    before = Polygon(ring - offset)
    shape, audit = core.shadow_return(Image.fromarray(raw), before, G, offset)
    assert shape.is_valid and len(shape.exterior.coords) == 7
    assert shape.exterior.is_ccw == before.exterior.is_ccw
    assert audit["consistentRows"] == 9
    np.testing.assert_allclose(audit["corners"] + offset, expected, atol=0.4)
    assert shape.difference(before).area < 1e-6
    assert audit["removedM2"] == pytest.approx((before.area - shape.area) * G * G, abs=0.001)


@pytest.mark.parametrize(
    "mode", ["canopy", "unbroken", "dark-roof", "no-rim", "wrong-colour", "shadow-on-face"]
)
def test_darkness_alone_is_insufficient(mode):
    assert core.shadow_return(Image.fromarray(patch(mode)), POLY, G, np.zeros(2)) is None


def test_straight_roof_and_courtyard_do_not_get_a_pitched_fill():
    assert core.solve(box(10, 10, 100, 100), G) is None
    court = Polygon(POLY.exterior, [box(60, 30, 72, 45).exterior])
    assert core.solve(court, G) is None
    assert core.shadow_return(Image.fromarray(patch()), court, G, np.zeros(2)) is None
    assert wings.bank(Image.fromarray(patch()), court, G, np.zeros(2)) is None


def test_joint_solution_has_two_face_owners_and_one_connected_outlet():
    shape = Polygon([(10, 10), (110, 10), (110, 62), (62, 62), (62, 110), (10, 110)])
    plan = core.solve(shape, G)
    cells = m.closed_cells(plan, G)
    assert cells
    faces, owners = cells
    assert len(faces) == 6 and all(len(set(a)) == 2 for a in owners)
    assert sum(c["areaM2"] for c in faces) == pytest.approx(shape.area * G**2, abs=0.001)
    slots = [k for k, (_, _, kind) in enumerate(plan.edges) if kind == "valley"]
    assert len(slots) == 1
    a, b, _ = plan.edges[slots[0]]
    np.testing.assert_allclose(plan.points[a] / G, [62, 62])
    assert len(plan.links[b]) >= 3
    plan.edges.append(plan.edges[0])
    assert m.closed_cells(plan, G) is None


def test_no_rebuild_across_an_independent_branch():
    paths = np.array([[[1.0, 2.0], [4.0, 5.0]], [[6.0, 6.0], [9.0, 3.0]]])
    assert m.accounted(paths, np.vstack([paths, paths[:1, ::-1] + 0.22]))
    assert not m.accounted(paths, np.vstack([paths, paths[:1] + 6]))


def test_preserve_paired_branches_despite_low_contrast():
    q = dict(
        consistent=True,
        keep=np.ones(2, bool),
        claimed=np.ones(2, bool),
        cells=True,
        correction=None,
        prob=np.array([0.01, 0.91]),
        plausibility=np.array([0.33, 0.91]),
        oldScores=[("v", 0.01)],
        indices=[1, 2],
    )
    assert m.choice(q, m.weights()[0]["policy"]) is None


def test_cannot_shrink_outline_if_replacement_valley_is_weak():
    q = dict(
        consistent=False,
        keep=np.array([True, False]),
        claimed=np.ones(1, bool),
        cells=True,
        correction={"found": True},
        prob=np.array([0.91, 0.55]),
        plausibility=np.array([0.91, 0.55]),
        paths=np.array([[[1.0, 2.0], [4.0, 5.0]], [[6.0, 6.0], [9.0, 3.0]]]),
        cornersM=np.array([[6.0, 6.0], [7.0, 7.0]]),
        indices=[1, 2],
    )
    assert m.choice(q, m.weights()[0]["policy"]) is None
    q["prob"][1] = 0.88
    assert m.choice(q, m.weights()[0]["policy"]) == ("joint", (1, 2))


@pytest.mark.parametrize(
    "extra",
    [
        dict(roofForm={"family": "low-slope"}),
        dict(geometry_reviewed=True),
        dict(roof_line_edits=True),
        dict(canopyEave={"inferredSpans": [1]}),
        dict(lines=[dict(source="human")]),
        dict(visibleSeams=[dict(checked=True)]),
        dict(roofFaces=[dict(humanEdited=True)]),
        dict(apexes=[dict(source="manual")]),
        dict(pitchReturns=[1]),
        dict(heightSource="lidar"),
        dict(shadowPlanes={"version": "trial"}),
    ],
)
def test_forbidden_inputs_never_open_pixels(extra):
    b = dict(
        lines=[], visibleSeams=[], roofFaces=[], source="aerial", roofForm=dict(family="pitched")
    )
    b.update(extra)
    assert m.revise(b, None, POLY, G) is b


def test_split_and_parent_signatures():
    card, _ = m.weights()
    assert card["train"]["source"] == card["wing"]["train"]["source"]
    assert not set(card["train"]["tiles"]) & set(card["calibration"]["tiles"])
    assert card["policy"] == card["calibration"]["options"][card["calibration"]["selected"]]
    assert len(m.wing_weights()) > 1


def test_revised_corner_contract_for_scene_canvas():
    roof, audit = core.shadow_return(Image.fromarray(patch()), POLY, G, np.zeros(2))
    plan = core.solve(roof, G)
    card = m.shadow_keypoints({}, plan, G, audit)
    moved = card["moved"][0]
    assert moved["support"] == 1
    i = moved["edge"]
    for q in (card["corners"][i], card["corners"][(i + 1) % plan.n]):
        assert q["status"] == "shadow-correction"
        assert len(q["original"]) == 2 and q["original"] != q["point"]


def test_confirmation_holds_back_images_and_locations():
    import json
    from pathlib import Path

    root = Path("docs/mooroolbark-residential/shadow-planes")
    card = m.weights()[0]
    blocked = set(card["train"]["tiles"] + card["calibration"]["tiles"])
    ids = set()
    photos = set()
    for path in [root / "sample.json", root / "confirmation/sample.json"]:
        rows = json.loads(path.read_bytes())["inputs"]
        assert len(rows) == 400
        for r in rows:
            assert r["id"] not in ids and r["sha"] not in photos
            assert r["tile"] not in blocked
            ids.add(r["id"])
            photos.add(r["sha"])
