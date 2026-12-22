"""Keep a roof step, a recessed courtyard and the chimney case distinct."""

import json

import numpy as np
from PIL import Image
from scripts.ml import boundary_ridges as model
from scripts.ml.training import learn_boundary_ridges as training
from shapely.geometry import LineString, Polygon


def test_dark_step_is_not_a_continuous_crest():
    case = json.loads((model.OUT / "height-step-input.json").read_bytes())
    shell = model.previous.footprint(case["eave"])
    scale = case["metresPerPixel"]
    original = case["independentSourceRidges"]
    neighbours = case["adjoiningRoofs"]
    with Image.open(model.OUT / "height-step-original.png") as image:
        assert len(model.previous.find(image, shell, scale, original, neighbours)) == 1
        source, links = model.find(image, shell, scale, original, neighbours)
    assert links == []
    assert source == original


def test_courtyard_stops_a_boundary_candidate_before_the_far_wall():
    shape = Polygon(
        [(10, 10), (95, 10), (95, 90), (10, 90)], holes=[[(40, 27), (60, 27), (60, 73), (40, 73)]]
    )
    frame = model.base.core.parent.Frame(Image.new("RGB", (120, 100)), shape, 0.1)
    result = model.side_span(frame, np.array([1.0, 5.0]), np.array([1.0, 0.0]))
    assert np.allclose(result, [[1.0, 5.0], [4.0, 5.0]])
    assert frame.roof.covers(LineString(result))


def test_neighbour_must_share_a_physical_edge():
    img = Image.new("RGB", (200, 160))
    source = Polygon([(0, 0), (80, 0), (80, 90), (0, 90)])
    line = dict(kind="ridge", points=[[10, 45], [80, 45]])
    for rim in (
        [(88, 0), (150, 0), (150, 90), (88, 90)],
        [(80, 90), (140, 90), (140, 140), (80, 140)],
    ):
        item = dict(id="peer", eave=dict(ring=rim), independentRidges=[line])
        assert model.find(img, source, 0.1, [line], [item]) == ([line], [])


def test_chimney_continuation_remains_connected_at_both_ends():
    folder = model.base.OUT
    case = json.loads((folder / "chimney-blind-input.json").read_bytes())
    target = np.asarray(
        json.loads((folder / "chimney-check.json").read_bytes())["farSide"][0]["mark"]
    )
    assert "confirmedObstructions" not in case
    with Image.open(folder / "chimney-native.png") as image:
        roof = model.previous.footprint(case["eave"])
        g = case["metresPerPixel"]
        strokes, _, _ = model.base.trace(image, roof, g, case["lines"])
        actual, links = model.find(image, roof, g, strokes, case["adjoiningRoofs"])
    assert len(links) == 1
    link = links[0]
    near_end = actual[link["incomingSlot"]]["points"][link["incomingEnd"]]
    far = np.asarray(link["points"])
    assert np.linalg.norm(near_end - far[0]) * g < 0.25
    assert np.max(np.linalg.norm(far - target, axis=1)) * g < 0.5


def test_fitting_labels_match_the_finite_line_benchmark():
    target = np.array([[0.0, 0.0], [8.0, 0.0]])
    for guess in (
        [[0.0, 0.0], [8.0, 0.0]],
        [[0.0, 0.0], [5.0, 0.0]],
        [[0.0, 0.0], [3.0, 0.0]],
        [[0.0, 0.55], [8.0, 0.55]],
        [[0.0, 0.27], [8.0, 0.27]],
        [[0.0, 0.0], [13.0, 0.0]],
        [[0.0, 0.0], [8.0, 0.65]],
        [[0.0, 0.0], [7.6, 0.23]],
    ):
        actual = training.cases.measure([target.tolist()], [guess])
        assert training.distance(np.asarray(guess), target) == (
            bool(actual["matches"]),
            bool(actual["whole"]),
        )


def test_surface_evidence_is_invariant_to_drawing_direction():
    rng = np.random.default_rng(29)
    image = Image.fromarray(rng.integers(10, 200, (140, 160, 3), dtype=np.uint8))
    frame = model.base.core.parent.Frame(
        image, Polygon([(0, 0), (160, 0), (160, 140), (0, 140)]), 0.1
    )
    axes = np.array([[[3.0, 5.0], [9.0, 6.0]], [[5.0, 6.0], [5.0, 12.0]]])
    assert np.allclose(
        model.relief.describe(frame, axes), model.relief.describe(frame, axes[:, ::-1])
    )
