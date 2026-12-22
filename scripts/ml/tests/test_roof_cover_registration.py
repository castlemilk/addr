"""Aerial offsets can change the sample taken at an eave without moving the eave."""

import numpy as np
import pytest
from PIL import Image, ImageDraw
from scripts.ml import roof_cover_registration as model
from scripts.ml.connected_pitch_geometry import connected_layout, drawing
from scripts.ml.fieldwork_roof_outline import fits_eave
from shapely.geometry import LineString, Polygon

RIM = np.array(
    [(25, 80), (77, 80), (77, 43), (107, 43), (107, 80), (185, 80), (185, 166), (25, 166)]
)
ROOF = Polygon(RIM)
G = 0.12
CORNERS = next(model.previous.projections(ROOF, G))


def capture(exposure, shift=(0, 0), local=False, feature=None):
    points = RIM.copy()
    if local:
        points[1:5] += shift
    else:
        points += shift
    photo = Image.new("RGB", (222, 212), (50 + exposure, 78 + exposure, 45 + exposure))
    brush = ImageDraw.Draw(photo)
    brush.polygon(points.flatten().tolist(), fill=(128 + exposure, 135 + exposure, 138 + exposure))
    a, b, c, d = CORNERS + shift
    centre = (a + b + c + d) / 4
    if feature == "vent":
        brush.rectangle([tuple(centre - 3), tuple(centre + 3)], fill="#565c60")
    elif feature == "ridge":
        brush.line([tuple((b + c) / 2), tuple((a + d) / 2)], fill="#303030", width=2)
    elif feature == "hip":
        brush.line([tuple(b), tuple((a + d) / 2)], fill="#303030", width=2)
    return photo


@pytest.mark.parametrize("feature", [None, "vent"])
def test_shift_is_supported_by_other_eaves_and_only_changes_image_sampling(feature):
    images = [capture(0, feature=feature), capture(6, (5, 0), feature=feature)]
    assert model.previous.paired_observations(images, CORNERS, G) is None
    evidence = model.paired_measurement(images, CORNERS, RIM, G)
    assert [q["sampleShiftPx"] for q in evidence] == [[0, 0], [5, 0]]
    assert evidence[1]["widerEaveGain"] > 0
    options = dict(image=images[0], views=images[1:], origin=(0, 0), factor=1)
    graph = drawing(connected_layout(ROOF, G, 0.07), G, ROOF)
    result = model.resolve(images[0], ROOF, G, graph, optics=options)
    (mark,) = result["roofAttachments"]
    panel = Polygon(CORNERS)
    assert mark["version"] == model.VERSION and Polygon(mark["ring"]).equals(panel)
    assert fits_eave(result, ROOF, G)
    assert any(
        f["id"] == mark["id"] and Polygon(f["ring"]).equals(panel) for f in result["roofFaces"]
    )
    assert all(not LineString(q["points"]).intersects(panel.buffer(-0.01)) for q in result["lines"])
    assert model.resolve(images[0], ROOF, G, result, optics=options) == result


@pytest.mark.parametrize("feature", ["ridge", "hip"])
def test_genuine_crease_in_a_shifted_image_blocks_the_single_face(feature):
    images = [capture(0), capture(6, (5, 0), feature=feature)]
    assert model.paired_measurement(images, CORNERS, RIM, G) is None


def test_independent_captures_and_a_wider_alignment_are_required():
    first = capture(0)
    for images in (
        [first],
        [first, first.copy()],
        [capture(0, (5, 0)), capture(6, (5, 0))],
        [first, capture(6, (5, 0), local=True)],
    ):
        assert model.paired_measurement(images, CORNERS, RIM, G) is None
    measured = {"lines": [], "heightSource": {"source": "survey"}}
    assert (
        model.resolve(first, ROOF, G, measured, optics=lambda: pytest.fail("opened aerials"))
        is measured
    )
