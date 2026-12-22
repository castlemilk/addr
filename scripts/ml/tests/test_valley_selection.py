import numpy as np
from PIL import Image, ImageDraw
from scripts.ml import canopy_eave_continuation as canopy
from scripts.ml import roof_valley_selection as selection
from shapely.geometry import Polygon


def test_shadow_polarity_repeats_only_between_opposite_crests_on_the_same_two_eaves():
    offsets = np.arange(0, 24, 3.0)
    paths = np.array([[[0, y], [18, y]] for y in offsets])
    f = np.zeros((len(paths), 72))
    f[:, 2:4] = [0, 1]
    f[:, 9] = 4
    f[:, 10] = np.where(np.arange(len(f)) % 2, -4, 4)
    native = paths.copy()
    seed = paths[1]
    repeated, _ = selection.bay_options(seed, paths, f, native)
    assert {int(q[0, 1]) for q in repeated} == {9, 15}
    paths[3, 1, 0] += 2
    other, _ = selection.bay_options(seed, paths, f, paths)
    assert {int(q[0, 1]) for q in other} == {15}


def test_roof_colour_must_continue_across_the_disputed_cut():
    im = np.full((100, 100, 3), 100, dtype=np.uint8)
    segment = np.array([[20.0, 40.0], [80.0, 40.0]])
    assert canopy.crossed_material(segment, im, 0.12, True)[0] == 1
    im[:40] = [30, 95, 33]
    assert canopy.crossed_material(segment, im, 0.12, True)[0] == 0


def test_clear_setback_survives_and_a_simple_square_is_preserved():
    im = Image.new("RGB", (150, 150), (40, 44, 64))
    ring = [(15, 15), (115, 15), (115, 61), (92, 61), (92, 124), (15, 124)]
    ImageDraw.Draw(im).polygon(ring, fill=(142, 136, 128))
    assert canopy.propose(im, Polygon(ring), 0.11) is None
    assert canopy.propose(im, Polygon([(15, 15), (100, 15), (100, 100), (15, 100)]), 0.11) is None


def test_a_clipped_rectangle_under_foliage_is_distinguished_from_a_photographed_chamfer():
    clipped = [(18, 18), (128, 18), (128, 128), (53, 128), (18, 93)]
    full = [(18, 18), (128, 18), (128, 128), (18, 128)]
    # The outline and foliage are identical. Only the photographed roof material differs.
    for footprint, continues in [(full, True), (clipped, False)]:
        photo = Image.new("RGB", (148, 148), (60, 49, 47))
        ink = ImageDraw.Draw(photo)
        ink.polygon(footprint, fill=(146, 145, 144))
        ink.ellipse((2, 112, 34, 144), fill=(39, 91, 49))
        points = np.array(clipped)
        corner = np.array([18, 128])
        cut = selection.registered()[0]["canopy"]["minimumCrossedMaterial"]
        for _ in range(4):
            proposal = canopy.propose(photo, Polygon(points), 0.1)
            accepted = proposal is not None and proposal["crossedMaterialShare"] >= cut
            assert accepted == continues
            if continues:
                assert np.linalg.norm(proposal["apex"] - corner) < 1.5
                assert len(proposal["ring"]) == 4 and len(proposal["inferredSpans"]) == 2
            photo = photo.transpose(Image.Transpose.ROTATE_90)
            points = np.column_stack((points[:, 1], 147 - points[:, 0]))
            corner = np.array([corner[1], 147 - corner[0]])


def test_empty_and_protected_drawings_do_not_gain_lines():
    blank = {
        "lines": [],
        "firstValleyJunction": {"added": [], "review": []},
        "geometry_reviewed": True,
    }
    roi = Polygon([(0, 0), (80, 0), (80, 60), (0, 60)])
    assert selection.select(blank, roi, 0.12, {}) is blank
    assert selection.bay_options(np.zeros((2, 2)), selection.EMPTY, [], selection.EMPTY)[
        0
    ].shape == (0, 2, 2)
