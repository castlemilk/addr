import copy

import numpy as np
import pytest
from PIL import Image
from scripts.ml import roof_valley_forks as model
from shapely.geometry import Polygon, box


def partial():
    return dict(
        source="aerial",
        roofForm=dict(family="pitched"),
        lines=[],
        roofFaces=[],
        visibleSeams=[],
        faceAudit=dict(status="needs review"),
    )


def test_two_inside_corners_give_a_common_head_but_a_plain_rectangle_does_not():
    photo = Image.new("RGB", (200, 200), "grey")
    roof = Polygon(
        [(10, 10), (170, 10), (170, 100), (120, 100), (120, 160), (60, 160), (60, 100), (10, 100)]
    )
    pairs, x = model.returns(photo, roof, 0.1)
    assert len(pairs) == 1
    np.testing.assert_allclose(pairs[0, 0], [9, 7])
    np.testing.assert_allclose(np.sort(pairs[0, 1:], axis=0), [[6, 10], [12, 10]])
    assert np.isfinite(x).all()
    assert not len(model.returns(photo, box(20, 20, 150, 170), 0.1)[0])
    assert not len(model.observe(photo, box(20, 20, 150, 170), 0.1)[0])


def test_opposite_hips_must_share_a_junction_and_open_in_the_same_direction():
    fork = np.array([[3, 4], [6, 1], [6, 7]], float)
    a = np.array([[9, 4], [12, 1]], float)
    b = np.array([[12, 7], [9, 4]], float)
    assert model.opposing_hips(fork, [a, b])
    assert not model.opposing_hips(fork, [a, b + 1])
    assert not model.opposing_hips(fork, [a - [10, 0], b - [10, 0]])
    assert not model.opposing_hips(fork, [a, np.array([[6, 7], [9, 4]])])


def test_limbs_are_atomic_and_conflicts_leave_prior_trace_intact():
    roof = box(0, 0, 100, 100)
    graph = partial()
    graph["lines"] = [dict(id="seed", kind="valley", points=[[45, 45], [80, 15]])]
    initial = copy.deepcopy(graph)
    fork = np.array([[4, 4], [7, 1], [7, 7]], float)
    result = model.add_pair(graph, fork, roof, 0.1, 0.9, ["seed"])
    assert len(result["lines"]) == 2
    assert result["lines"][0]["points"][0] == result["lines"][1]["points"][0]
    assert graph == initial
    fork[2] = [12, 12]
    assert model.add_pair(graph, fork, roof, 0.1, 0.9, ["seed"]) is None
    assert graph == initial


def test_only_an_obsolete_review_hint_can_be_dropped_on_reconstructed_eave():
    roof = box(0, 0, 100, 100)
    graph = partial()
    graph.update(
        canopyEave={"applied": True},
        visibleSeams=[dict(reviewOnly=True, points=[[20, -3], [22, 6]])],
    )
    fork = np.array([[4, 4], [7, 1], [7, 7]], float)
    result = model.add_pair(graph, fork, roof, 0.1, 0.9, [])
    assert not result["visibleSeams"] and graph["visibleSeams"]
    graph["visibleSeams"][0]["source"] = "human"
    assert model.add_pair(graph, fork, roof, 0.1, 0.9, []) is None
    graph["visibleSeams"][0].update(source="aerial", reviewOnly=False)
    assert model.add_pair(graph, fork, roof, 0.1, 0.9, []) is None


def test_fragments_follow_an_aligned_crease_but_skip_a_parallel_offset():
    h = np.array([[2.0, 3.0]])
    u = np.array([[[1.0, 0.0], [0.0, 1.0]]])
    span = np.array([[2.0, 2.0]])
    measured = span.copy()
    edges = np.array([[[4.6, 3.0], [6.0, 3.0]], [[2.5, 5.2], [2.5, 7.0]]])
    model.follow_fragments(h, u, span, measured, edges)
    np.testing.assert_allclose(span, [[4, 2]])
    np.testing.assert_allclose(measured, [[3.4, 2]])


def test_visible_fascia_stops_a_ray_at_the_nearer_lip_in_metres():
    ring = np.array([[0.0, 0.0], [15.0, 0.0], [15.0, 15.0], [0.0, 15.0]])
    rim = np.stack((ring, np.roll(ring, -1, axis=0)), axis=1)
    frames = np.array([[[6.0, 4.0], [6.0, 8.0]], [[5.5, 5.15], [5.5, 8.5]]])
    tips = model.extend_rays(
        np.array([[2.0, 5.0]]),
        np.array([[[1.0, 0.0], [0.0, 1.0]]]),
        np.array([[3.0, 3.0]]),
        rim,
        np.empty((0, 2)),
        frames,
        np.empty((0, 2)),
    )
    np.testing.assert_allclose(tips[0, 0], [5.5, 5.15])


@pytest.mark.parametrize(
    "guard",
    [
        {"roofForm": {"family": "low-slope"}},
        {"geometry_reviewed": True},
        {"roof_line_edits": [{}]},
        {"heightSource": "survey"},
        {"roofAttachments": [{}]},
        {"lines": [{"source": "human"}]},
        {"valleyForks": {"version": "prior"}},
    ],
)
def test_guarded_roofs_are_never_read_or_modified(guard):
    graph = {**partial(), **guard}
    assert model.drawing(graph, None, box(0, 0, 120, 120), 0.1) is graph


def test_registered_model_uses_separate_heads_and_can_predict():
    policy, heads = model.registered()
    assert set(heads) == {"appearance", "shape", "returns"}
    assert 0 < policy["anchored"] < policy["independent"]
    assert model.estimates(np.zeros((1, len(model.SHAPE))), heads["shape"]).shape == (1, 3)


def test_short_extension_to_eave_is_only_a_review_offer_and_cannot_cross_a_fold():
    q = dict(id="arm", points=[[20, 50], [91, 50]])
    graph = partial()
    graph["lines"] = [q]
    proposal = model.outlet_review([q], graph, box(0, 0, 100, 100), 0.1)
    assert proposal == [dict(id="arm", points=[[91, 50], [100, 50]], extraM=0.9)]
    assert graph["lines"][0]["points"][-1] == [91, 50]
    graph["lines"].append(dict(id="step", points=[[96, 30], [96, 70]]))
    assert model.outlet_review([q], graph, box(0, 0, 100, 100), 0.1) == []
