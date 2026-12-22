import numpy as np
import pytest
from PIL import Image
from scripts.ml import batch_missing_valleys as batch
from scripts.ml import eave_valley_paths as prior
from scripts.ml import query_small_eaves as live
from scripts.ml import valley_path_ranking as model
from shapely.affinity import translate
from shapely.geometry import box


def test_rectangular_fixture_requires_endcaps_on_the_same_side():
    center = np.array([[0.0, 0.0], [5.0, 0.0]])
    edge = center + [0, 1]
    left = [center[0], edge[0]]
    right = [center[1], edge[1]]
    assert model.rectangular_support(center, np.array([center]))[2] == 0
    assert model.rectangular_support(center, np.array([center, edge, left]))[2] == 0
    assert model.rectangular_support(center, np.array([center, edge, left, right]))[2] == 1
    other_right = [center[1], center[1] - [0, 1]]
    assert model.rectangular_support(center, np.array([center, edge, left, other_right]))[2] == 0


def test_same_physical_path_in_a_cropped_photo_has_the_same_evidence():
    rng = np.random.default_rng(244)
    img = Image.fromarray(rng.integers(0, 256, (150, 190, 3), dtype=np.uint8))
    roof = box(64, 44, 124, 100)
    line = np.array([[[65, 45], [113, 83]]])
    a = model.context(img, roof, 0.25, line)
    origin = [26, 14]
    b = model.context(img.crop((*origin, 164, 140)), translate(roof, -26, -14), 0.25, line - origin)
    np.testing.assert_allclose(a, b)
    c = model.context(img, roof, 0.25, line, views=[img])
    np.testing.assert_allclose(a[:, :-1], c[:, :-1])
    assert a[0, -1] == 0 and c[0, -1] == 1


def test_score_combination_and_a_roof_with_no_competitor():
    parts = np.array([[0.2, 0.3, 0.5, 0.5], [0.8, 0.9, 0.5, 0.5]])
    np.testing.assert_allclose(model.combine(parts, [1, 0, 0, 0]), parts[:, 0])
    assert not len(model.pair_wins(np.empty((0, 10)), np.empty(0), {}))
    assert model.pair_wins(np.ones((1, 10)), np.ones(1), {}).tolist() == [0.5]


def test_review_scores_use_native_pixels_and_return_original_scene_points(monkeypatch):
    photo = Image.new("RGB", (80, 80))
    roof = box(100, 200, 120, 219)
    line = [[101, 202], [115, 212]]
    monkeypatch.setattr(
        prior, "propose", lambda *args, **kw: ([dict(anchor=0, points=line)], np.zeros((1, 7)))
    )
    monkeypatch.setattr(prior, "rank", lambda *args: np.array([0.82]))
    monkeypatch.setattr(
        model,
        "registered",
        lambda: ({}, dict(version=model.VERSION, reviewThreshold=0.88, blend=[0, 1, 0, 0])),
    )

    def check_context(im, native, g, paths, *, views):
        assert im is photo and views == [photo] and g == 0.125
        np.testing.assert_allclose(native.bounds, [0, 0, 80, 76])
        np.testing.assert_allclose(paths, [[[4, 8], [60, 48]]])
        return np.ones((1, 4))

    monkeypatch.setattr(model, "context", check_context)
    monkeypatch.setattr(model, "components", lambda *args: np.array([[0.82, 0.95, 0.5, 0.5]]))
    graph = {"lines": [], "roofFaces": []}
    opts = live.missing_paths(photo, roof, 0.5, graph, [photo], 4, (100, 200), ranked=True)
    assert opts["missingPathModel"] == model.VERSION
    assert opts["missingValleyPaths"][0]["points"] == line
    assert "kind" not in opts["missingValleyPaths"][0]
    assert graph == {"lines": [], "roofFaces": []}


def test_batch_counts_one_roof_once_and_keeps_full_precision_around_ties():
    def roof(uid, scores):
        return dict(
            scene="example",
            object=uid,
            signature="v",
            source="photo",
            paths=[dict(score=s, points=[[0, 0], [i, 3]]) for i, s in enumerate(scores)],
        )

    roofs = [
        roof("A", [0.900015, 0.956]),
        roof("B", [0.900021]),
        roof("C", []),
        roof("D", [0.900029]),
    ]
    result = batch.shortlist(roofs, 2)
    assert [(r["object"], r["score"]) for r in result] == [("A", 0.956), ("D", 0.900029)]
    assert result[0]["points"] == [[0, 0], [1, 3]]
    assert batch.shortlist(roofs, 0) == []
    with pytest.raises(ValueError):
        batch.shortlist(roofs, -1)
