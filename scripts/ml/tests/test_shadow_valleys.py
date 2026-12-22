import cv2
import numpy as np
from PIL import Image
from scripts.ml import evaluate_valleys as evaluation
from scripts.ml import query_small_eaves as live
from scripts.ml import shadow_valleys as model
from scripts.ml.training.shadow_registration_diagnostic import register
from scripts.ml.valley_capture_choice import prefer_other
from shapely.geometry import box


def photographs():
    clear = np.full((100, 110, 3), (135, 112, 99), np.uint8)
    clear[20:82, 75:80] = (78, 69, 62)
    dark = clear.copy()
    dark[:, :47] = np.uint8(dark[:, :47] * 0.32)
    return Image.fromarray(dark), Image.fromarray(clear), box(10, 10, 100, 90)


def test_choose_only_a_comparable_capture_with_a_partial_lighting_gain():
    dark, clear, roof = photographs()
    swap, stats = model.alternate_light(dark, [clear], roof, 0.125)
    assert swap and stats["primaryShade"] > 0.32 and stats["comparable"] > 0.4
    assert not model.alternate_light(clear, [dark], roof, 0.125)[0]
    assert not model.alternate_light(dark, [dark.copy()], roof, 0.125)[0]
    # A global exposure shift or an image on a different grid is insufficient.
    brighter = Image.fromarray(np.uint8(np.asarray(dark) * 1.21))
    assert not model.alternate_light(dark, [brighter], roof, 0.125)[0]
    assert not model.alternate_light(dark, [clear.resize((60, 50))], roof, 0.125)[1]["paired"]
    assert not model.alternate_light(dark, [], roof, 0.125)[1]["paired"]


def test_darkness_alone_preserves_the_original_line_and_score():
    paths = np.array([[[0, 0], [3, 3]], [[0, 0], [6, 6]]])
    parent = np.array([0, 0])
    base = np.array([0.8])
    policy = dict(minDark=0.3, minimum=0.8, gain=0.2, veto=0)
    low_light = np.array([[1, 0], [1, 0]])
    weak = np.array([[0.4, 0.6], [0.8, 0.5]])
    strong = np.array([[0.4, 0.6], [0.96, 0.96]])
    idx, scores = model.select(paths, parent, low_light, weak, base, policy)
    np.testing.assert_array_equal(idx, [0])
    np.testing.assert_array_equal(scores, base)
    assert model.select(paths, parent, low_light, strong, base, policy)[0].tolist() == [1]
    assert model.select(paths, parent, np.zeros((2, 2)), strong, base, policy)[0].tolist() == [0]


def test_a_brighter_roof_cannot_displace_a_stronger_or_more_reliable_path():
    assert not prefer_other(0.9, 0.89, 0.86)
    assert not prefer_other(0.89, 0.89, 0.86)
    assert not prefer_other(0.2, 0.85, 0.86)
    assert not prefer_other(0.9, None, 0.86)
    assert prefer_other(0.87, 0.9, 0.86) and prefer_other(None, 0.86, 0.86)
    assert not live.fill_empty_review(0.87, 0.95, 0.86)
    assert live.fill_empty_review(0.75, 0.90, 0.86)


def test_partial_human_review_keeps_only_changed_geometry_or_changed_roles():
    pts = [[0, 0], [1, 1], [2, 1], [3, 1], [4, 4]]
    edges = [dict(kind=k, a=i, b=i + 1) for i, k in enumerate(["valley", "valley", "hip", "hip"])]
    old = dict(vertices=pts, edges=edges)
    new = [dict(edges[0], a=1, b=0), edges[1], dict(edges[2], kind="valley"), edges[3]]
    edited = dict(vertices=[*pts[:-1], [6.0, 3.2]], edges=new, baseline=old)
    assert evaluation.reviewed_segments(edited) == [
        ("valley", [pts[2], pts[3]]),
        ("hip", [pts[3], [6.0, 3.2]]),
    ]
    assert len(evaluation.reviewed_segments({**edited, "checked": True})) == 4
    assert evaluation.reviewed_segments({**edited, "baseline": None}) == []


def test_switches_proposal_source_and_preserves_scene_coordinates(monkeypatch):
    dark, clear, _ = photographs()
    scene_roof = box(105, 205, 150, 245)
    segment = [[105, 220], [122, 223]]
    graph = {"lines": [dict(kind="valley", points=[[106, 212], [117, 219]])]}

    def rank(pic, roof, g, network, other, factor, origin, *, ranked):
        assert pic is clear and other[0] is dark and ranked
        assert roof.equals(scene_roof) and origin == (100, 200)
        return [dict(points=segment, anchor=0)], np.array([0.99]), np.array([0.55]), {}

    def observe(pic, roof, g, p, *, views, existing):
        assert pic is clear and views[0] is dark and g == 0.125
        np.testing.assert_array_equal(roof.bounds, [10, 10, 100, 90])
        np.testing.assert_array_equal(p, [[[10, 40], [44, 46]]])
        np.testing.assert_array_equal(existing, [[[12, 24], [34, 38]]])
        return (
            np.array([p[0], [p[0, 0], [55, 48]]]),
            np.array([0, 0]),
            np.zeros((2, 2)),
            np.ones((2, 2)),
        )

    monkeypatch.setattr(live, "rank_path_options", rank)
    monkeypatch.setattr(model, "observation", observe)
    monkeypatch.setattr(model, "evidence", lambda x, h: np.array([[0.2, 0.2], [1.0, 1.0]]))
    result = live.missing_paths(
        dark, scene_roof, 0.25, graph, [clear], 2, (100, 200), shadow=True, include_pool=True
    )
    assert result["lightingReview"]["usedAlternate"]
    assert result["missingPathModel"] == model.VERSION
    points = [[105, 220], [127.5, 224]]
    assert (
        result["missingValleyPaths"][0]["points"]
        == points
        == result["missingPathPool"][0]["points"]
    )
    assert "kind" not in result["missingValleyPaths"][0]


def test_cross_date_diagnostic_uses_held_out_spread_and_rejects_wrong_roof():
    rng = np.random.default_rng(302)
    texture = rng.integers(25, 230, (116, 124, 3), np.uint8)
    photo = Image.fromarray(texture)
    roof = box(20, 24, 98, 91)
    offset = np.array([8, -6])
    moved = cv2.warpAffine(texture, np.float32([[1, 0, 8], [0, 1, -6]]), photo.size)
    moved[22:49, 25:71] = np.uint8(moved[22:49, 25:71] * 0.36)
    aligned, log = register(photo, Image.fromarray(moved), roof, 0.15)
    assert aligned is not None and log["checked"] >= 4 and log["coverage"] > 0.095
    np.testing.assert_array_equal(log["shiftPixels"], offset)
    np.testing.assert_array_equal(np.asarray(aligned)[60:80, 40:70], texture[60:80, 40:70])
    assert not register(photo, photo.copy(), roof, 0.15)[1]["accepted"]
    unrelated = Image.fromarray(rng.integers(25, 230, texture.shape, np.uint8))
    assert not register(photo, unrelated, roof, 0.15)[1]["accepted"]
