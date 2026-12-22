import numpy as np
from PIL import Image
from scripts.ml import stepped_roof, stepped_valley_check
from shapely.geometry import Polygon


def test_two_arms_can_receive_different_roles_without_moving_the_shared_endpoint():
    left = dict(id="left", kind="valley", points=[[1, 1], [4, 4]], faces=["a", "b"])
    right = dict(id="right", kind="valley", points=[[4, 4], [7, 1]], faces=["b", "a"])
    graph = dict(lines=[left, right], visibleSeams=[], roofFaces=[{"id": "a"}, {"id": "b"}])
    reviewed = stepped_roof.inspect_seams(graph, 1.0, [[0.95, 0.01], [0.03, 0.98]])
    assert reviewed["lines"] == [right]
    assert reviewed["visibleSeams"][0]["points"] == left["points"]
    assert reviewed["visibleSeams"][0]["stepAssessment"] == "likely height step"
    assert reviewed["roofFaces"] is graph["roofFaces"]
    assert graph["lines"] == [left, right]
    assert reviewed["stepReview"]["retainedBentArms"] == ["right"]


def test_refitting_an_eave_does_not_make_an_unrelated_weak_valley_automatic():
    a = dict(id="old", kind="valley", points=[[0, 0], [6, 0]])
    extended = dict(id="long", kind="valley", points=[[0, 0], [7, 0]])
    new = dict(id="new", kind="valley", points=[[1, 2], [5, 6]])
    revised = dict(lines=[extended, new], roofFaces=[])
    result = stepped_valley_check.apply({"lines": [a]}, revised, [[0.2, 0.2], [0.3, 0.25]], 1.0)
    assert result["lines"] == [extended]
    assert result["visibleSeams"][0]["points"] == new["points"]
    assert revised["lines"] == [extended, new]
    assert (
        stepped_valley_check.apply({"lines": [a]}, revised, [[0.2, 0.2], [0.2, 0.85]], 1.0)
        is revised
    )


def test_optical_scores_do_not_depend_on_path_direction_or_a_crop_translation():
    rgb = np.random.default_rng(314).integers(20, 225, size=(100, 120, 3), dtype=np.uint8)
    roof = Polygon([(20, 20), (96, 20), (96, 76), (20, 76)])
    image = Image.fromarray(rgb)
    points = np.array([[[34.0, 34.0], [74.0, 63.0]]])
    scores = stepped_roof.seam_scores(image, roof, 0.16, points)
    np.testing.assert_allclose(
        scores, stepped_roof.seam_scores(image, roof, 0.16, points[:, ::-1]), atol=1e-7
    )
    from shapely.affinity import translate

    cropped = image.crop((8, 9, 108, 95))
    np.testing.assert_allclose(
        scores,
        stepped_roof.seam_scores(cropped, translate(roof, -8, -9), 0.16, points - [8, 9]),
        atol=1e-7,
    )
