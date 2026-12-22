"""Paired, independently visible sheets can supersede a speculative hip construction."""

import numpy as np
import pytest
from PIL import Image, ImageDraw
from scripts.ml import roof_end_surfaces as model
from scripts.ml.connected_pitch_geometry import connected_layout, drawing
from scripts.ml.fieldwork_roof_outline import fits_eave
from shapely.affinity import rotate
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import split


def fixture(angle=0):
    g = 0.12
    points = np.array(
        [(0, 0), (3.4, 0), (3.4, -3.5), (5, -3.5), (5, 0), (12, 0), (12, 8), (0, 8)]
    ) / g + [60, 60]
    roof = rotate(Polygon(points), angle, origin=(85, 70))
    (corners,) = model.projections(roof, g)
    photos = []
    for i in range(2):
        im = Image.new("RGB", (220, 220), (43 + i, 70, 40))
        ImageDraw.Draw(im).polygon(list(roof.exterior.coords), fill=(128 + i * 4, 133 + i, 138 + i))
        photos.append(im)
    optics = dict(image=photos[0], views=photos[1:], factor=1, origin=(0, 0))
    graph = drawing(connected_layout(roof, g, 0.07), g, roof)
    return roof, g, corners, optics, graph


@pytest.mark.parametrize("angle", [0, 43, -107])
def test_flat_sheet_has_one_face_and_no_fold_or_apex(angle):
    roof, g, corners, optics, before = fixture(angle)
    result = model.resolve(optics["image"], roof, g, before, optics=optics)
    (mark,) = result["roofAttachments"]
    panel = Polygon(corners)
    faces = [f for f in result["roofFaces"] if f["id"] == mark["id"]]
    assert len(faces) == 1 and Polygon(faces[0]["ring"]).equals(panel)
    assert "slopeDeg" not in faces[0] and fits_eave(result, roof, g)
    assert not any(LineString(q["points"]).intersects(panel.buffer(-0.01)) for q in result["lines"])
    assert not any(panel.contains(Point(q["point"])) for q in result["apexes"])
    assert model.resolve(optics["image"], roof, g, result, optics=optics) == result


def test_pitched_or_unobservable_capture_vetoes_flat():
    roof, g, corners, opt, graph = fixture()
    a, b, c, d = corners
    for start, stop in [((b + c) / 2, (a + d) / 2), (b, (a + d) / 2)]:
        real = opt["views"][0].copy()
        ImageDraw.Draw(real).line([tuple(start), tuple(stop)], fill="#404040", width=2)
        assert not list(model.supported_covers(roof, g, lambda peer=real: {**opt, "views": [peer]}))
    for pair in ([], [opt["image"].copy()], [Image.new("RGB", opt["image"].size, "#253522")]):
        result = model.resolve(opt["image"], roof, g, graph, optics={**opt, "views": pair})
        assert "roofAttachments" not in result
    measured = {**graph, "heightSource": {"source": "survey"}}
    assert model.resolve(opt["image"], roof, g, measured, optics=opt) is measured


def test_sparse_cover_keeps_main_crease_and_removes_conflicting_triangle():
    roof, g, corners, opt, _ = fixture()
    a, b, c, d = corners
    junction = ((a + d) / 2 + (a - b) * 0.17).tolist()
    main = dict(id="body", kind="ridge", points=[junction, (np.array(junction) + [18, 2]).tolist()])
    second = dict(
        id="attached", kind="hip", points=[b.tolist(), junction], inferredUnderCanopy=True
    )
    previous = dict(
        lines=[main, second],
        apexes=[],
        roofFaces=[],
        added=1,
        canopyCompletion=dict(ends=[dict(hips=["attached"], eaveCorners=[b.tolist(), c.tolist()])]),
    )
    new = model.resolve(opt["image"], roof, g, previous, optics=opt, sparse=True)
    assert new["lines"] == [main] and new["added"] == 0
    assert "canopyCompletion" not in new and len(new["roofAttachments"]) == 1
    assert model.resolve(opt["image"], roof, g, new, optics=opt, sparse=True) == new


def paint_band(image, corners, near, far, fill):
    a, b, c, d = corners
    shape = [b + near * (a - b), c + near * (d - c), c + far * (d - c), b + far * (a - b)]
    changed = image.copy()
    ImageDraw.Draw(changed).polygon([tuple(p) for p in shape], fill=fill)
    return changed


def test_edge_shadow_needs_an_independently_clear_sheet_and_a_free_edge():
    roof, g, corners, opt, before = fixture()
    clear = opt["views"][0]
    shaded = paint_band(opt["image"], corners, 0, 0.31, "#333640")
    assert model.paired_observations([shaded, clear], corners, g, strict_only=True) is None
    result = model.resolve(shaded, roof, g, before, optics={**opt, "image": shaded})
    assert fits_eave(result, roof, g)
    (mark,) = result["roofAttachments"]
    assert mark["observations"][0]["shadeEdge"] == "end"
    assert model.paired_observations([clear, shaded], corners, g)[1]["shadeEdge"] == "end"
    for peer in (shaded.copy(), paint_band(clear, corners, 0, 0.31, "#343741")):
        assert model.paired_observations([shaded, peer], corners, g) is None
    for low, high in [(0.41, 0.58), (0.69, 1)]:
        band = paint_band(opt["image"], corners, low, high, "#333640")
        assert model.paired_observations([band, clear], corners, g) is None
    a, b, c, d = corners
    ImageDraw.Draw(shaded).line([tuple((b + c) / 2), tuple((a + d) / 2)], fill="#282828", width=2)
    assert model.paired_observations([shaded, clear], corners, g) is None


def test_missing_flank_requires_visible_end_in_both_images():
    _, g, corners, opt, _ = fixture()
    a, b, c, d = corners
    photos = []
    for im in (opt["image"], *opt["views"]):
        adjacent = im.copy()
        color = im.getpixel(tuple(corners.mean(axis=0).astype(int)))
        cross = (b - c) * 0.45
        ImageDraw.Draw(adjacent).polygon(
            [tuple(p) for p in (a, b, b + cross, a + cross)], fill=color
        )
        photos.append(adjacent)
    assert model.paired_observations(photos, corners, g, strict_only=True) is None
    assert model.paired_observations(photos, corners, g)
    past_end = (b - a) * 0.25
    ImageDraw.Draw(photos[1]).polygon(
        [tuple(p) for p in (b, c, c + past_end, b + past_end)], fill=color
    )
    assert model.paired_observations(photos, corners, g) is None


def test_rounded_face_edge_can_leave_a_submillimetre_sliver():
    roof, g, corners, opt, _ = fixture()
    ((panel, mark),) = model.supported_covers(roof, g, lambda: opt)
    a, b, c, _ = corners
    for distance_m, expected in [(0.0002, True), (0.02, False)]:
        outline = np.array(roof.exterior.coords[:-1])
        for tip in [b, c]:
            i = np.argmin(np.linalg.norm(outline - tip, axis=1))
            outline[i] += (b - a) / np.linalg.norm(b - a) * distance_m / g
        face = {"id": "body", "ring": outline.tolist(), "holes": []}
        graph = {"roofFaces": [face], "lines": [], "apexes": []}
        revised = model.partition(graph, panel, mark, roof, g)
        assert bool(revised) == expected
        if expected:
            assert len(revised["roofFaces"]) == 2 and fits_eave(revised, roof, g)


def test_crease_is_trimmed_at_the_join_with_its_main_roof_faces_intact():
    roof, g, corners, opt, _ = fixture()
    ((panel, mark),) = model.supported_covers(roof, g, lambda: opt)
    a, b, c, d = corners
    end, join = (b + c) / 2, (a + d) / 2
    axis = LineString([end - (join - end), join + 8 * (join - end)])
    crest = roof.intersection(axis)
    faces = [model.face_data(face, i, g) for i, face in enumerate(split(roof, axis).geoms)]
    line = dict(id="ridge", kind="ridge", points=list(crest.coords), faces=[f["id"] for f in faces])
    graph = dict(roofFaces=faces, lines=[line], apexes=[])
    revised = model.partition(graph, panel, mark, roof, g)
    assert fits_eave(revised, roof, g)
    (outside,) = revised["lines"]
    assert outside["id"] == line["id"] and outside["faces"] == line["faces"]
    assert LineString(outside["points"]).equals(crest.difference(panel))
