from copy import deepcopy

import numpy as np
import pytest
from PIL import Image
from scripts.ml import roof_valley_outlets as outlets
from scripts.ml import roof_valley_placement as model
from shapely.geometry import Polygon


def drawing(lines=()):
    layer = dict(
        lines=list(lines), apexes=[], parallelChecks=[], disputedPairs=[], gableAbutments=[]
    )
    return {
        **deepcopy(layer),
        "reviewCrests": deepcopy(layer),
        "version": model.parent.VERSION,
        "checkpointSha256": model.digest(model.parent.REGISTRATION),
    }


def fixture(kind="valley"):
    g = 0.125
    yy, xx = np.indices((148, 148)) * g
    roof = Polygon(np.array([[2, 2], [16, 2], [16, 16], [2, 16]]) / g)
    inside = (xx >= 2) & (xx <= 16) & (yy >= 2) & (yy <= 16)
    u = np.array([0.8, 0.6])
    n = model.normal(u)
    xy = np.stack([xx - 9, yy - 9], axis=-1)
    along = xy @ u
    across = xy @ n
    z = (
        10
        + 0.19 * along
        + {
            "valley": 0.44 * abs(across),
            "hip": -0.44 * abs(across),
            "flat": 0.2 * across,
            "step": 0.24 * across + 1.2 * (across > 0),
        }[kind]
    )
    xyz = np.c_[xx[inside], yy[inside], z[inside]]
    photo = Image.fromarray(np.uint8(np.where(inside, np.where(across > 0, 146, 80), 33))).convert(
        "RGB"
    )
    return photo, roof, g, xyz, u


def test_oblique_sloping_trough_from_empty_graph():
    im, roof, g, cloud, u = fixture()
    graph = drawing()
    out = model.apply(im, roof, g, graph, cloud, im)
    assert graph == drawing()
    assert out["reviewCrests"]["lines"] == out["lines"]
    rows = [r for r in out["lines"] if r["kind"] == "valley"]
    assert len(rows) == 1
    p = np.asarray(rows[0]["points"]) * g
    v, length = model.unit(p)
    assert abs(u @ v) > 0.997
    assert max(abs((p - 9) @ model.normal(u))) < 0.2
    assert length > 13.0


@pytest.mark.parametrize("kind", ["hip", "flat", "step"])
def test_visible_stroke_without_two_continuous_inward_faces(kind):
    im, roof, g, cloud, u = fixture(kind)
    graph = drawing()
    assert model.apply(im, roof, g, graph, cloud, im)["lines"] == []


def test_position_repair_keeps_label_identity_and_checked_line():
    im, roof, g, xyz, u = fixture()
    n = model.normal(u)
    p = np.array([9 - 4 * u, 9 + 4 * u]) + 0.34 * n
    existing = dict(id="valley", kind="valley", source="directValleyNet", points=(p / g).tolist())
    manual = dict(
        id="manual", kind="hip", source="human", points=[[19, 95], [23, 102]], checked=True
    )
    baseline = drawing([existing, manual])
    result = model.apply(im, roof, g, baseline, xyz, im)
    assert baseline == drawing([existing, manual])
    assert manual in result["lines"]
    valleys = [r for r in result["lines"] if r["kind"] == "valley"]
    assert len(valleys) == 1 and valleys[0]["id"] == "valley"
    q = np.asarray(valleys[0]["points"]) * g
    assert max(abs((q - 9) @ n)) < 0.18
    checked = drawing([{**existing, "humanEdited": True}])
    assert model.apply(im, roof, g, checked, xyz, im)["lines"] == checked["lines"]


def test_three_transverse_offsets_and_anchor_protection_before_withdrawal():
    im, roof, g, xyz, u = fixture("flat")
    r = dict(
        id="old",
        kind="valley",
        source="directValleyNet",
        points=(np.array([9 - 4 * u, 9 + 4 * u]) / g).tolist(),
    )
    base = drawing([r])
    assert model.apply(im, roof, g, base, xyz, im)["lines"] == []
    joint = r["points"][0]
    other = dict(id="hip", kind="hip", source="human", points=[joint, [40, 60]])
    assert model.apply(im, roof, g, drawing([r, other]), xyz, im)["lines"] == [r, other]
    with pytest.raises(ValueError, match="v27.1"):
        model.apply(im, roof, g, {**base, "checkpointSha256": "older"}, xyz, im)


def test_keep_the_photographed_crease_when_the_laser_line_lands_beside_it():
    im, roof, g, xyz, u = fixture()
    frame = model.evidence.Frame(im, roof, g, xyz, im)
    original = np.array([9 - 3 * u, 9 + 3 * u])
    frame.photo_lines = np.array([original])
    proposed = original + 0.62 * model.normal(u)
    adjusted, reason = outlets.supported_ends(frame, original, proposed, ["measured", "joined"])
    assert reason == "stronger_original_seam"
    np.testing.assert_equal(adjusted, original)


def test_extended_tip_follows_the_photograph_only_as_far_as_the_seam_continues():
    im, roof, g, xyz, u = fixture()
    original = np.array([9 - 3 * u, 9 + 3 * u])
    longer = original.copy()
    longer[1] += 0.9 * u
    for photographed in (original, longer):
        frame = model.evidence.Frame(im, roof, g, xyz, im)
        frame.photo_lines = np.array([photographed])
        actual, _ = outlets.supported_ends(frame, original, longer, ["measured", "measured"])
        np.testing.assert_allclose(actual, photographed)
