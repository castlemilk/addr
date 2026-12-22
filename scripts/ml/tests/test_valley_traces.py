"""Cover joined and trimmed traces, the two review slots, and eave or step landings."""

from types import SimpleNamespace

import numpy as np
from scripts.ml import valley_branches
from scripts.ml import valley_traces as model
from shapely.geometry import box


def test_traces_join_aligned_fragments_and_trim_at_a_measured_junction():
    raw = np.array([[[0.0, 2.0], [3.0, 2.0]], [[4.0, 2.0], [7.0, 2.0]], [[4.0, 4.0], [7.0, 4.0]]])
    joined, trimmed = model.fragments(raw, np.array([[1.6, 2.05]]), 1)
    np.testing.assert_allclose(joined, [[[0, 2], [7, 2]]])
    np.testing.assert_allclose(trimmed, [[[0, 2], [1.6, 2]], [[1.6, 2], [3, 2]]])


def test_one_swap_preserves_the_other_slot_and_can_abstain():
    pairs = [(0, 2), (1, 3)]
    values = np.array([[0.1, 0.8], [0.1, 0.8], [0.8, 0.85], [0.9, 0.2]])
    policy = (1.0, 0.2, 0.75, 0.2, -1.0, 1.0)
    assert model.select(pairs, np.array([[0.9, 0.2], [0.99, 0.01]]), values, 2, policy) == [2, 1]
    assert model.select(pairs, np.array([[0.5, 0.6], [0.99, 0.01]]), values, 2, policy) == [0, 1]
    assert model.select([], None, values, 0, policy) == []


def test_joint_tree_traversal_matches_released_tree_scores():
    params, _ = valley_branches.checkpoint()
    x = np.random.default_rng(12).uniform(size=(13, int(params["feature"].max()) + 1))
    np.testing.assert_allclose(
        model.probability(x, params), valley_branches.probabilities(x, params), atol=1e-12
    )


def test_connected_and_already_fitted_tips_stay_on_their_receiver(monkeypatch):
    row = dict(
        id="arm",
        points=[[4.0, 5.0], [10.0, 5.0]],
        endpointFit={"ends": [{"end": 1, "receivingLine": "face edge"}]},
    )
    other = dict(id="ridge", points=[[4, 1], [4, 10]], kind="ridge")

    def wrong_call(*args):
        raise AssertionError("Both tips already have a receiving line")

    monkeypatch.setattr(model, "alternatives", wrong_call)
    assert model.land([row], SimpleNamespace(gsd=1), box(0, 0, 20, 20), [other], 1, {}, 0.7) == [
        row
    ]
