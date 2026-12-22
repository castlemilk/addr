"""A real and a synthetic shadowed eave, plus protected and negative controls."""

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from scripts.ml import roof_shadow_eaves as model
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

OUT = Path("docs/mooroolbark-residential/shadow-eaves")
TARGET = "ID_4C3F7143-7C37-47EA-9259-4989F062F4B0"
G = 0.1


def synthetic(shaded=True, creases=True):
    # A 15 x 7.2 m hipped roof with a lower full-width band at one end.
    # Leading and trailing offsets differ from the reviewed case.
    ring = Polygon(
        [[60, 44], [60, 29], [15, 29], [15, 132], [60, 132], [60, 116], [210, 116], [210, 44]]
    )
    y, x = np.indices((160, 235))
    roof = (x >= 60) & (x <= 210) & (y >= 44) & (y <= 116)
    shadow = (x < 60) & (x >= 15) & (y >= 29) & (y <= 132)
    value = np.where(shadow, 47 if shaded else 146, 188)
    value[roof] = 107
    if creases:
        inside = np.minimum(y - 44, 116 - y)
        value[roof & (x - 60 <= inside)] = 79
        value[roof & (210 - x <= inside)] = 141
    return Image.fromarray(value.astype("uint8")).convert("RGB"), ring


def template():
    return dict(source="aerial", roofForm=dict(family="mixed"), lines=[])


def test_darkness_requires_both_hip_ends():
    for shaded, creases in [(False, True), (True, False)]:
        photo, shape = synthetic(shaded, creases)
        old = template()
        assert model.apply(old, photo, shape, G) is old
    photo, _ = synthetic()
    assert model.detect(photo, box(15, 29, 210, 132), G) is None


def test_observed_end_and_disconnected_map_anchor():
    img, shape = synthetic()
    h = model.apply(template(), img, shape, G)
    assert "shadowEave" in h
    poly = Polygon(h["eaveKeypoints"]["ring"])
    assert poly.hausdorff_distance(box(60, 44, 210, 116)) < 2
    assert not h.get("planeIntersections")
    assert len(h["lines"]) == 5 and all(len(v["faces"]) == 2 for v in h["lines"])
    assert (
        unary_union([Polygon(v["ring"]) for v in h["roofFaces"]]).symmetric_difference(poly).area
        < 1e-5
    )
    assert model.apply(h, img, shape, G) is h


@pytest.mark.parametrize(
    "flag",
    [
        "checked",
        "humanEdited",
        "geometry_reviewed",
        "roof_line_edits",
        "canopyEave",
        "heightSource",
        "shadowPlanes",
        "pitchReturns",
        "terraceSteps",
    ],
)
def test_no_reviewed_or_measured_changes(flag):
    img, shape = synthetic()
    b = {**template(), flag: True}
    assert model.apply(b, img, shape, G) is b


def test_human_face_flat_roof_and_courtyard():
    img, shape = synthetic()
    for b in [
        dict(**template(), roofFaces=[dict(humanEdited=True)]),
        {**template(), "roofForm": {"family": "low-slope"}},
        dict(**template(), eaveKeypoints={"applied": True}),
    ]:
        assert model.apply(b, img, shape, G) is b
    with_hole = shape.difference(box(90, 55, 99, 64))
    assert model.detect(img, with_hole, G) is None


def test_uniform_dark_and_stripe():
    photo, shape = synthetic()
    for q in [Image.new("RGB", photo.size, "#34343d"), Image.new("RGB", photo.size, "#86868e")]:
        q.paste((23, 23, 26), (75, 0, 107, 160))
        assert model.detect(q, shape, G) is None


def test_two_point_contacts_do_not_make_a_shared_edge():
    from scripts.ml.training.shadow_eave_reference import surface

    a, b, c, d = (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)
    # B and D belong to the lower square, but BD is not an edge of its mesh.
    mesh = [[b, d, (0.8, 0.6, 3)], [a, b, c], [c, d, a]]
    levels = surface(mesh, np.zeros(2), 1)
    assert [(high, low) for high, low, _ in levels] == [(3, 1), (1, 1)]
    assert levels[1][2].area == pytest.approx(1)


def test_frozen_drawing_and_registration():
    a = json.loads((OUT / "proposals" / (TARGET + ".json")).read_text())
    b = a["after"]
    assert b["shadowEave"]["reviewOnly"] and b["status"] == "partial_trace"
    assert len(b["roofFaces"]) == 4 and len(b["apexes"]) == 2
    assert {v["kind"] for v in b["lines"]} == {"hip", "ridge"}
    assert all(len(v["faces"]) == 2 for v in b["lines"])
    shift = b["planeIntersections"]["alignment"]
    assert np.allclose(np.array(shift["offset"]) * a["g"], shift["metres"])
    ref = json.loads((OUT / "comparison.json").read_text())["changed"][TARGET]
    assert ref["after"]["iou"] > ref["before"]["iou"]
    assert ref["after"]["ridge"]["matches"] == 1
    assert ref["after"]["hip"]["matches"] == 4
    assert ref["after"]["valley"]["false"] == 0


@pytest.mark.parametrize("turns", [0, 1, 2, 3])
def test_hip_end_rotation(turns):
    img, shape = synthetic()
    pixels = np.array(img)
    coords = np.array(shape.exterior.coords)
    for _ in range(turns):
        coords = np.column_stack([coords[:, 1], pixels.shape[1] - 1 - coords[:, 0]])
        pixels = np.rot90(pixels)
    h = model.apply(template(), Image.fromarray(pixels), Polygon(coords), G)
    assert len(h["lines"]) == 5 and h["shadowEave"]["darkSamples"] >= 33
