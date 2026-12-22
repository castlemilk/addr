import numpy as np
from PIL import Image, ImageDraw
from scripts.ml import vicmap_ridge_continuation as ridge
from scripts.ml import vicmap_visible_ridge_end as visible
from shapely.affinity import scale
from shapely.geometry import Polygon


def roof_frame(tree=True, hole=False):
    g = 0.10
    shell = [(20, 20), (117, 20), (117, 165), (73, 165), (51, 137), (20, 122)]
    holes = [[(62, 144), (65, 144), (65, 149), (62, 149)]] if hole else []
    poly = Polygon(shell, holes)
    im = Image.new("RGB", (145, 200), (143, 146, 147))
    ink = ImageDraw.Draw(im)
    ink.rectangle((0, 0, 62, 198), fill=(96, 99, 101))
    if tree:
        ink.ellipse((53, 145, 64, 160), fill=(50, 110, 47))
    return ridge.Frame(im, poly, g)


def fold(k, p, q):
    return dict(kind=k, points=[p, q])


def test_a_clipped_roof_end_extends_to_the_neighbouring_eave_and_marks_the_inference():
    f = roof_frame()
    source = [fold("ridge", [63, 41], [63, 150])]
    out, moves = ridge.draw(f, source, lambda x: np.ones(len(x)), 0.5)
    assert len(moves) == 1 and len(out) == 1
    assert np.allclose(out[0]["points"], [[63, 41], [63, 165]])
    assert out[0]["inferredEnds"][0]["end"] == 1
    assert source[0]["points"][1] == [63, 150]
    assert moves[0]["beyondOutlineM"] > 1.0


def test_junctions_and_duplicate_axial_support_override_foliage():
    f = roof_frame()
    main = fold("ridge", [63, 41], [63, 150])
    cross = fold("ridge", [46, 150], [84, 150])
    fan = [fold("hip", [46, 135], [63, 150]), fold("hip", [84, 135], [63, 150])]
    continuation = fold("ridge", [63, 150], [63, 169])
    for peers in ([cross], fan, [continuation]):
        assert not f.proposals([main, *peers], 0, 1)
    assert not f.proposals([fold("valley", [63, 41], [63, 150])], 0, 1)


def test_no_extension_without_foliage_or_across_an_opening():
    base = [fold("ridge", [63, 41], [63, 150])]
    assert not roof_frame(False).proposals(base, 0, 1)
    f = roof_frame()
    # An interior hole in the reconstructed corridor cannot be hidden by the exterior-edge hypothesis.
    opening = Polygon([(61, 154), (65, 154), (65, 157), (61, 157)])
    f.roof = Polygon(
        f.roof.exterior.coords,
        [scale(opening, xfact=0.1, yfact=0.1, origin=(0, 0)).exterior.coords],
    )
    assert not f.proposals(base, 0, 1)


def test_weak_candidate_is_deferred_and_ray_reversal_is_equivalent():
    f = roof_frame()
    base = [fold("ridge", [63, 150], [63, 41])]
    ans, ed = ridge.draw(f, base, lambda x: np.full(len(x), 0.1), 0.8)
    assert ans == base and ed == []
    ans, ed = ridge.draw(f, base, lambda x: np.ones(len(x)), 0.5)
    assert ed[0]["end"] == 0 and ans[0]["points"][0] == [63.0, 165.0]


def test_exposed_tip_uses_the_photographic_edge_inside_a_misplaced_outline(monkeypatch):
    g = 0.1
    roof = Polygon([(10, 12), (114, 12), (114, 108), (10, 108)])
    im = Image.new("RGB", (125, 125), (55, 57, 55))
    ImageDraw.Draw(im).rectangle((0, 17, 124, 124), fill=(173, 174, 177))
    ridge_line = fold("ridge", [60, 24], [60, 87])
    scores = np.clip(visible.stops.STATIONS, 0.0, 1.0)[None]
    monkeypatch.setattr(visible.stops, "scan", lambda *args: (scores, None))
    frame = ridge.Frame(im, roof, g)
    tip = visible.scan(frame, None, None, [ridge_line], 0, 0)
    assert 16 <= tip["tip"][1] <= 18
    assert tip["outlineGapM"] - tip["distanceM"] > 0.3
    flat = ridge.Frame(Image.new("RGB", im.size, (130, 132, 131)), roof, g)
    assert visible.scan(flat, None, None, [ridge_line], 0, 0) is None
    stop = fold("hip", [56, 23], [73, 23])
    assert visible.scan(frame, None, None, [ridge_line, stop], 0, 0) is None
