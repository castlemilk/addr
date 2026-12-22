from copy import deepcopy

import numpy as np
from PIL import Image
from scripts.ml import colour_edge_competitors as rivals
from scripts.ml import colour_edge_junctions as model
from scripts.ml import colour_edge_refit as refit
from scripts.ml.roof_segment_model import face_data
from scripts.ml.roof_shape_model import valid_layout
from scripts.ml.roof_terrace_evidence import RoofImage
from shapely.geometry import Polygon, box


def test_outlet_and_head_keep_their_features_after_reversing_the_trace():
    roof = Polygon([(0, 0), (75, 0), (75, 35), (40, 35), (40, 75), (0, 75)])
    image = Image.fromarray(np.random.default_rng(27).integers(0, 256, (80, 80, 3), dtype="u1"))
    view = RoofImage(image, roof, 0.1)
    ctx = model.Evidence(roof, 0.1, [view])
    q = np.array([[[4.0, 3.5], [1.2, 1.2]]])
    p = model.Evidence(Polygon(roof.exterior.coords[::-1]), 0.1, [view])
    np.testing.assert_allclose(ctx.describe(q), p.describe(q[:, ::-1]), atol=2e-5)
    np.testing.assert_allclose(ctx.orient(q)[0][:, 0], [[4.0, 3.5]])


def test_two_end_gate_uses_the_weaker_end_when_a_new_crease_is_proposed():
    good = dict(confidence=0.78, role=0.9, stops=[0.7, 0.65], opposes=0.1)
    weak = {**good, "stops": [0.99, 0.03]}
    step = {**good, "opposes": 0.8}
    conflict = {
        "raised": dict(contradiction=0.7, supported=0.16, notchDistance=1.7, step=True, low=0.55),
        "visible": dict(contradiction=0.7, supported=0.82, notchDistance=1.7, step=True, low=0.55),
    }
    plan = dict(offers=[dict(fits=[weak, step, good])], conflict=conflict)
    policy = dict(
        opposes=0.5, support=0.35, topology="raised", admit=0.55, refit=0.75, end=0.2, ceiling=0.45
    )
    assert rivals.choose(plan, policy) == (("raised",), [[good]])


def test_editing_a_valley_junction_moves_the_two_faces_together_and_preserves_the_eave():
    roof = box(0, 0, 100, 80)
    g = 0.1
    west = Polygon([(0, 0), (50, 0), (50, 80), (0, 80)])
    east = Polygon([(50, 0), (100, 0), (100, 80), (50, 80)])
    graph = dict(
        lines=[
            dict(
                id="seam",
                kind="valley",
                points=[[50.0, 0.0], [50.0, 80.0]],
                faces=["face-1", "face-2"],
            )
        ],
        roofFaces=[face_data(west, 0, g), face_data(east, 1, g)],
        faceAudit={"status": "segmented"},
    )
    before = deepcopy(graph)
    corrected = model.refit_existing(graph, roof, g, "seam", np.array([[4.5, 0.015], [5.3, 7.99]]))
    assert graph == before
    assert corrected["lines"][0]["points"] == [[45.0, 0.0], [53.0, 80.0]]
    assert valid_layout(corrected, roof, g)
    graph["lines"][0]["source"] = "human"
    assert model.refit_existing(graph, roof, g, "seam", np.array([[4.5, 0.0], [5.3, 8.0]])) is None


def test_an_internal_colour_edge_cannot_cross_a_crease_a_hole_or_a_protected_handle():
    hull = box(0, 0, 100, 100)
    roof = Polygon(hull.exterior.coords, [box(52, 54, 66, 70).exterior.coords])
    g = 0.1
    graph = dict(lines=[], roofFaces=[face_data(roof, 0, g)], faceAudit={"status": "segmented"})
    offer = dict(points=[[12, 18], [40, 45]], score=0.9)
    result = model.open_internal(graph, roof, g, offer)
    assert result["roofFaces"][0]["subdivisionPending"]
    assert len(result["lines"][0]["points"]) == 2
    assert (
        model.open_internal(graph, roof, g, dict(points=[[15, 20], [81, 86]], score=0.94)) is None
    )
    graph["lines"] = [
        dict(id="held", kind="valley", inferredFromJunctions=True, points=[[10, 42], [44, 21]])
    ]
    assert model.open_internal(graph, roof, g, offer) is None


def test_shared_hip_tip_stays_fixed_when_colour_moves_the_free_end():
    roof = box(0, 0, 100, 80)
    graph = dict(
        lines=[
            dict(id="crease", kind="valley", points=[[50.0, 40.0], [50.0, 80.0]]),
            dict(id="hip", kind="hip", points=[[10.0, 0.0], [50.0, 40.0]]),
        ],
        roofFaces=[],
        faceAudit={"status": "needs review"},
    )
    # Even a subpixel move at the shared vertex would rotate the attached hip.
    after = model.refit_existing(graph, roof, 0.1, "crease", np.array([[5.07, 4.04], [5.3, 8.0]]))
    assert after["lines"][0]["points"] == [[50.0, 40.0], [53.0, 80.0]]
    assert after["lines"][1] == graph["lines"][1]
    assert (
        model.refit_existing(graph, roof, 0.1, "crease", np.array([[5.6, 4.0], [5.3, 8.0]])) is None
    )


def test_colour_stops_can_be_picked_independently_on_one_straight_bearing():
    prior = np.array([[0.0, 0.0], [3.0, 4.0]])
    colour = np.array([[-0.2, -0.7], [3.5, 4.1]])
    paths, features = refit.junction_pairs(prior, colour, np.zeros(3), 0.0)
    assert len(paths) == len(features) == 6
    np.testing.assert_allclose(paths[2, 1], prior[1])
    np.testing.assert_allclose(paths[3, 0], prior[0])
    np.testing.assert_allclose(paths[1], [paths[2, 0], paths[3, 1]])
    perpendicular = np.array([-4.0, 3.0])
    np.testing.assert_allclose((paths[1:4] - prior) @ perpendicular, 0.0, atol=1e-12)
    scores = np.array([1.0, 0.2, 0.7, 0.6, 0.8, 0.9])
    assert refit.best_pair(scores, "along") == 2
    assert refit.best_pair(scores, "free") == 0
