from copy import deepcopy

import numpy as np
import pytest
from PIL import Image
from scripts.ml import roof_unseeded_ridges as model
from scripts.ml.tests.test_offset_gable_steps import offset_wings
from shapely.geometry import Polygon


def parent(lines=()):
    layer = dict(lines=list(lines), gableAbutments=[], apexes=[])
    return {
        **deepcopy(layer),
        "reviewCrests": deepcopy(layer),
        "version": model.parent.VERSION,
        "checkpointSha256": model.base.parent.weighted.file_hash(model.parent.REGISTRATION),
    }


def roof_fixture(kind):
    g = 0.125
    y, x = np.indices((208, 128)) * g
    roof = Polygon(np.array([(2, 2), (13, 2), (13, 24), (2, 24)]) / g)
    inside = (x >= 2) & (x <= 13) & (y >= 2) & (y <= 24)
    across = 0.42 * np.minimum(x - 2, 13 - x)
    relief = {
        "hip": np.minimum(across, 0.4 * np.minimum(y - 2, 24 - y)),
        "gable": across,
        "valley": -across,
        "shed": 0.28 * (x - 2),
        "flat": 0 * x,
    }[kind]
    height = np.where(inside, 5 + relief, 0.0)
    shade = np.where(
        inside, 140 + 100 * np.gradient(relief, g, axis=1) - 30 * np.gradient(relief, g, axis=0), 34
    )
    if kind in ("shed", "flat"):
        shade += np.where(inside & (x > 7.5), 35, 0)
    photo = Image.fromarray(shade.astype(np.uint8)).convert("RGB")
    return photo, roof, g, np.c_[x.ravel(), y.ravel(), height.ravel()]


@pytest.mark.parametrize(
    ("kind", "tips", "ys"), [("hip", "hip", [7.775, 18.225]), ("gable", "eave", [2, 24])]
)
def test_standalone_crest_finds_the_physical_ends(kind, tips, ys):
    photo, roof, g, xyz = roof_fixture(kind)
    graph = parent()
    out = model.apply(photo, roof, g, graph, xyz, photo)
    assert graph == parent()
    for layer in (out, out["reviewCrests"]):
        (ridge,) = layer["lines"]
        assert ridge["endTypes"] == [tips, tips]
        points = np.asarray(ridge["points"]) * g
        np.testing.assert_allclose(points[:, 0], 7.5, atol=0.06)
        np.testing.assert_allclose(sorted(points[:, 1]), ys, atol=0.35)
        assert layer["surfaceCrestEdits"][0]["kind"] == "single_crest"


@pytest.mark.parametrize("kind", ["flat", "shed", "valley"])
def test_a_photo_seam_needs_two_upward_faces(kind):
    photo, roof, g, xyz = roof_fixture(kind)
    out = model.apply(photo, roof, g, parent(), xyz, photo)
    assert out["lines"] == out["reviewCrests"]["lines"] == []


def test_unseeded_gables_meet_the_step_and_preserve_human_geometry():
    photo, roof, g, _, xyz = offset_wings()
    protected = dict(
        id="fieldwork", kind="hip", source="human", humanEdited=True, points=[[18, 22], [28, 32]]
    )
    original = parent([protected])
    out = model.apply(photo, roof, g, original, xyz, photo)
    for layer in (out, out["reviewCrests"]):
        assert layer["lines"][0] == protected
        by_id = {r["id"]: r for r in layer["lines"]}
        (step,) = layer["gableAbutments"]
        for rid, pt in zip(step["ridges"], step["visibleJoinPoints"], strict=True):
            assert pt in by_id[rid]["points"]
            assert pt[1] * g == pytest.approx(18, abs=0.30)
        assert len(by_id) == 3
    # With a pre-existing crossing human valley, reject the entire conflicting pair.
    barrier = dict(
        id="human-valley",
        kind="valley",
        source="directValleyNet",
        checked=True,
        points=(np.array([[5.2, 4.0], [5.8, 13.0]]) / g).tolist(),
    )
    kept = model.apply(photo, roof, g, parent([barrier]), xyz, photo)
    assert kept["lines"][0] == barrier
    assert kept["gableAbutments"] == []


def test_never_double_a_present_crest_and_need_original_evidence():
    photo, roof, g, xyz = roof_fixture("gable")
    existing = dict(
        id="prior", kind="ridge", source="directRoofCrests", points=[[60, 24], [60, 185]]
    )
    graph = parent([existing])
    result = model.apply(photo, roof, g, graph, xyz, photo)
    assert result["lines"] == [existing]
    for cloud, image in [(xyz, None), (None, photo), (xyz[:12], photo)]:
        out = model.apply(photo, roof, g, graph, cloud, image)
        assert out["lines"] == [existing]
        assert out["surfaceCrestEdits"] == []
    with pytest.raises(ValueError, match="v26.2"):
        model.apply(photo, roof, g, {**graph, "checkpointSha256": "old"}, xyz, photo)


@pytest.mark.parametrize(
    ("shape", "expected"), [("level", None), ("hip", "sloping_crest"), ("face", "single_plane")]
)
def test_finished_section_checks_distinguish_level_crest_hip_and_face(shape, expected):
    from scripts.ml import roof_crest_sections as sections

    y, x = np.indices((120, 65)) * 0.1
    length = 8.0
    p = np.array([[3.0, 2.0], [3.0, 2.0 + length]])
    heights = {
        "level": 8.0 - 0.4 * abs(x - 3),
        "hip": 8.0 - 0.4 * abs(x - 3) + 0.24 * y,
        "face": 8.0 + 0.3 * x,
    }
    xyz = np.c_[x.ravel(), y.ravel(), heights[shape].ravel()]
    reason = sections.check(xyz, p)["reason"]
    assert reason == expected
    r = dict(id="candidate", kind="ridge", source="measuredSurfaceCrest", points=(p / 0.1).tolist())
    layer = dict(lines=[r], surfaceCrestEdits=[dict(kind="single_crest", lines=[r["id"]])])
    if expected:
        out = sections.layer(layer, xyz, 0.1, {})
        assert out["lines"] == out["surfaceCrestEdits"] == []
        assert out["withheldSurfaceCrests"][0]["line"] == r
        for protected in ({"checked": True}, {"humanEdited": True}):
            clone = {**layer, "lines": [{**r, **protected}]}
            assert sections.layer(clone, xyz, 0.1, {})["lines"] == clone["lines"]
    else:
        assert sections.layer(layer, xyz, 0.1, {})["lines"] == [r]


def test_section_check_leaves_two_step_ridges_attached():
    from scripts.ml import roof_crest_sections as sections

    im, roof, g, _, xyz = offset_wings()
    first = model.apply(im, roof, g, parent(), xyz, im)
    final = sections.apply(first, xyz, g)
    assert final["lines"] == first["lines"]
    assert final["gableAbutments"] == first["gableAbutments"]
    assert final["withheldSurfaceCrests"] == []


@pytest.mark.parametrize("separate_crests", [False, True])
def test_review_nearby_parallel_ridge_preserves_topology(separate_crests):
    from scripts.ml import roof_surface_parallel_review as review

    y, x = np.indices((150, 108)) * 0.1
    g = 0.1
    # Both physical crests can be close on two distinct gables.
    shape = -0.4 * abs(x - 4)
    if separate_crests:
        shape = np.maximum(shape, -0.4 * abs(x - 5.8))
    xyz = np.c_[x.ravel(), y.ravel(), (8 + shape).ravel()]
    earlier = dict(id="old", kind="ridge", source="directRoofCrests", points=[[58, 20], [58, 120]])
    fresh = dict(
        id="new", kind="ridge", source="measuredSurfaceCrest", points=[[40, 20], [40, 120]]
    )
    hip = dict(id="attached", kind="hip", source="human", points=[[58, 20], [74, 10]])
    layer = dict(lines=[earlier, fresh, hip], parallelChecks=[])
    graph = {**layer, "reviewCrests": deepcopy(layer)}
    out = review.apply(graph, xyz, g)
    assert out["lines"] == graph["lines"]
    if separate_crests:
        assert out["parallelChecks"] == []
    else:
        (flag,) = out["parallelChecks"]
        assert flag["lines"] == ["old", "new"]
        assert flag["attachedLines"] == ["attached"]
        assert flag["gapM"] == pytest.approx(1.8)
        assert review.apply(out, xyz, g)["parallelChecks"] == [flag]
