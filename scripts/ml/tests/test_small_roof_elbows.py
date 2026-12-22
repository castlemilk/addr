import numpy as np
from PIL import Image, ImageDraw
from scripts.ml import small_roof_elbows as model
from shapely.geometry import Point, Polygon


def photo(outline):
    image = Image.new("RGB", (160, 160), (48, 94, 36))
    ImageDraw.Draw(image).polygon(list(outline.exterior.coords), fill=(157, 150, 149))
    return image


def test_a_chamfer_and_a_real_diagonal_give_different_photographic_evidence():
    true_roof = Polygon([(28, 32), (120, 32), (120, 68), (85, 68), (85, 114), (28, 114)])
    seed = Polygon([(28, 32), (120, 32), (120, 68), (93, 68), (85, 76), (85, 114), (28, 114)])
    repaired, _ = model.refine(photo(true_roof), seed, 0.15)
    assert repaired.boundary.distance(Point(85, 68)) < 1
    assert repaired.symmetric_difference(true_roof).area < seed.symmetric_difference(true_roof).area
    diagonal, _ = model.refine(photo(seed), seed, 0.15)
    assert diagonal.equals_exact(seed, 0.01)


def test_bent_face_pair_is_reviewable_and_the_graph_retains_both_original_paths():
    a = dict(id="left", kind="valley", points=[[2, 2], [5, 5]], faces=["a", "b"])
    b = dict(id="right", kind="valley", points=[[5, 5], [8, 2]], faces=["b", "a"])
    graph = dict(lines=[a, b], roofFaces=[{"id": "a"}, {"id": "b"}])
    result = model.review_bent_valleys(graph, 1.0)
    assert result["lines"] == [] and graph["lines"] == [a, b]
    assert [q["points"] for q in result["visibleSeams"]] == [a["points"], b["points"]]
    assert all(q["possibleKind"] == "valley" for q in result["visibleSeams"])
    assert result["faceAudit"]["uncertainBoundaries"] == 2
    for right in ({**b, "points": [[5, 5], [8, 8]]}, {**b, "faces": ["b", "c"]}):
        gr = {**graph, "lines": [a, right]}
        assert model.review_bent_valleys(gr, 1) is gr
    third = dict(id="ridge", kind="ridge", points=[[5, 5], [5, 8]], faces=["a", "c"])
    junction = {**graph, "lines": [a, b, third]}
    assert model.review_bent_valleys(junction, 1) is junction


def test_registered_head_returns_finite_probabilities_for_a_source_band():
    square = Polygon([(30, 30), (120, 30), (120, 120), (30, 120)])
    obs = model.frame(photo(square), square, 0.15)
    mask, features = model.features(obs)
    p = model.probabilities(features, model.forest())
    assert len(p) == mask.sum() and np.isfinite(p).all() and np.all((p >= 0) & (p <= 1))
