import numpy as np
import pytest
from PIL import Image, ImageDraw
from scripts.ml.predict_canopy_ridge import update_ridges
from scripts.ml.training import canopy_wing_photos as photos
from scripts.ml.training import check_canopy_wing as check
from scripts.ml.vicmap_canopy_endpoint import Wing
from shapely.geometry import Polygon


def fixture():
    image = Image.new("RGB", (160, 160), (75, 87, 89))
    pen = ImageDraw.Draw(image)
    pen.rectangle((18, 13, 130, 132), fill=(129, 134, 137))
    pen.rectangle((18, 13, 65, 132), fill=(183, 188, 191))
    pen.ellipse((58, 100, 78, 140), fill=(31, 94, 40))
    roof = Polygon([(18, 13), (130, 13), (130, 132), (18, 132)])
    line = dict(kind="ridge", points=[[65, 28], [65, 105]])
    return image, roof, line


def test_steps_over_a_crown_to_the_first_physical_eave():
    image, roof, line = fixture()
    f = Wing(image, roof, 0.10)
    ops = f.interior([line], 0, 1)
    assert len(ops) == 1
    assert ops[0]["mode"] == "rim"
    assert np.allclose(ops[0]["tip"], [65, 132])
    hole = Polygon(roof.exterior.coords, [[(60, 112), (70, 112), (70, 118), (60, 118)]])
    assert Wing(image, hole, 0.10).interior([line], 0, 1) == []
    cross = dict(kind="valley", points=[[42, 114], [89, 114]])
    assert f.interior([line, cross], 0, 1) == []
    parallel = dict(kind="ridge", points=[[65.5, 119], [65.5, 131]])
    assert f.interior([line, parallel], 0, 1) == []


def test_wide_photograph_contains_the_other_end_of_the_ridge():
    image, roof, line = fixture()
    other = image.copy()
    ImageDraw.Draw(other).rectangle((20, 18, 117, 44), fill=(220, 194, 117))
    a, b = [
        photos.view(Wing(im, roof, 0.10), np.array(line["points"]), 1, 2.7) for im in (image, other)
    ]
    assert a.shape == (7, 56, 48)
    assert np.abs(a[:3, :17].astype(float) - b[:3, :17]).sum() > 800
    np.testing.assert_array_equal(a[:3, 35:], b[:3, 35:])


def test_independent_photo_can_stop_or_rescue_the_same_geometry():
    op = dict(mode="mapped", wing=np.zeros(120), tip=[7, 8])
    rule = dict(ridge=0.6, vision=0.8, floor=0.05, accept=0.82, veto=0.10)
    a, b = np.array([0.91]), np.array([0.90])
    assert check.decide([op], a, b, -1, 0, [[0.02, 0.99]], rule) == -1
    assert check.decide([op], a, b, -1, -1, [[0.98, 0.99]], rule) == 0
    assert check.decide([op], a, b, -1, -1, [[0.98, 0.05]], rule) == -1


def test_normal_entry_leaves_other_fold_types_and_source_drawing_intact():
    im, roof, _ = fixture()
    lines = [
        dict(kind="valley", points=[[21, 29], [50, 60]]),
        dict(kind="hip", points=[[22, 31], [53, 61]]),
    ]
    updated, edits = update_ridges(im, roof, 0.1, lines)
    assert updated == lines and edits == []
    with pytest.raises(ValueError, match="metresPerPixel"):
        update_ridges(im, roof, 0, lines)
