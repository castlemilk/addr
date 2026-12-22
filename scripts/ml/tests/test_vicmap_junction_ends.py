import numpy as np
import pytest
from PIL import Image
from scripts.ml import vicmap_junction_ends as model
from scripts.ml.training import check_vicmap_junction_edits as gate
from scripts.ml.training import draw_vicmap_junction_ends as trial
from scripts.ml.training import fit_vicmap_junction_ends as fit
from shapely.geometry import box


def crossing():
    p = np.array([[[2, 6], [12, 6]], [[7, 2], [7, 10]]], float)
    a = dict(kind="ridge", points=p[0].tolist(), level="strict", score=0.83)
    b = dict(kind="hip", points=p[1].tolist())
    pairs = model.hypotheses([a], [b], 1)
    assert len(pairs) == 1
    return b, pairs


@pytest.mark.parametrize(
    "probs,mask",
    [
        ([0.9, 0.9, 0.87, 0.04], [True, True, True, False]),
        ([0.05, 0.89, 0.88, 0.91], [False, True, True, True]),
        ([0.96, 0.96, 0.04, 0.02], [True, True, False, False]),
    ],
)
def test_learned_arm_ends_at_the_exact_intersection(probs, mask):
    base, pairs = crossing()
    untouched = dict(kind="ridge", points=[[13, 1], [13, 10]])
    before = [base, untouched]
    new, edits = model.apply(
        before, pairs, np.asarray([probs]), 1, trial.policy(0, join=True, resolve=True)
    )
    assert len(edits) == 1 and edits[0]["arms"] == mask and untouched in new
    assert len(before) == 2 and before[0] == base
    node = np.array([7.0, 6.0])
    for ls, ends in zip(
        edits[0]["drawn"], [m for m in np.array(mask).reshape(2, 2) if m.any()], strict=True
    ):
        if sum(ends) == 1:
            assert np.min(np.linalg.norm(np.array(ls["points"]) - node, axis=1)) == 0
    if len(edits[0]["drawn"]) == 2:
        p, q = [np.array(line["points"]) for line in edits[0]["drawn"]]
        assert model.crossing(p, q, 1) is None


def test_existing_t_and_parallel_lines_are_not_interior_crossings():
    a = np.array([[2.0, 1.0], [10.0, 1.0]])
    assert model.crossing(a, np.array([[5.0, 1.0], [5.0, 6.0]]), 1.0) is None
    assert model.crossing(a, a + [0.0, 0.25], 1.0) is None
    b, pairs = crossing()
    assert model.apply([b], pairs, np.asarray([[0.95] * 4]), 1, trial.policy(1, resolve=True)) == (
        [b],
        [],
    )


def test_a_surveyed_through_line_can_span_two_segments_and_partial_silence_is_unknown():
    paths = np.array(
        [[[-5.0, 0.0], [0.0, 0.0]], [[0.0, 0.0], [6.0, 0.0]], [[0.0, -4.0], [0.0, 0.0]]]
    )
    kinds = np.array([0, 0, 1])

    def vote(xy, k, complete):
        return fit.support(paths, kinds, np.array([[0.0, 0.0], xy]), k, 1, complete)

    assert vote([-4.0, 0.0], 0, True) == vote([4.0, 0.0], 0, True) == 1
    assert vote([0.0, -3.0], 1, True) == 1 and vote([0.0, 3.0], 1, True) == 0
    assert vote([0.0, 3.0], 1, False) == -1
    assert fit.natural_axes(paths, kinds, 1)


def test_photo_features_do_not_depend_on_line_or_end_order():
    rng = np.random.default_rng(19)
    im = Image.fromarray(rng.integers(0, 255, (64, 72, 3), dtype="uint8"))
    frame = model.Photo(im, box(2, 2, 70, 62), 0.15)
    p = np.array([[[[9.0, 32.0], [51.0, 32.0]], [[29.0, 12.0], [29.0, 57.0]]]])
    z = [[29.0, 32.0]]
    x = frame.describe(p, z, [[0, 1]])
    np.testing.assert_allclose(
        frame.describe(p[:, :, ::-1], z, [[0, 1]]), x[:, [1, 0, 3, 2]], rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        frame.describe(p[:, ::-1], z, [[1, 0]]), x[:, [2, 3, 0, 1]], rtol=1e-5, atol=1e-5
    )


def test_gate_preserves_a_second_independently_seen_crest_and_rejects_bare_bends():
    b, pairs = crossing()
    _, edits = model.apply(
        [b], pairs, np.asarray([[0.9, 0.9, 0.05, 0.03]]), 1, trial.policy(0.5, resolve=True)
    )
    extra = dict(b, level="strict", score=0.75)
    evidence = gate.assess_edits([b], [extra], edits, 1)
    assert gate.draw([b], evidence, 1, dict(action="exchange", margin=0)) == ([b], [])
    bad = dict(
        evidence[0],
        arms=[True, False, True, False],
        drawn=[{}, {}],
        independentOldLine=False,
        additionalJoint=False,
    )
    assert not gate.accepted(bad, dict(action="supported-join", margin=0))
