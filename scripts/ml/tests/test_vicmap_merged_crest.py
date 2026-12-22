from copy import deepcopy

import numpy as np
import pytest
from PIL import Image
from scripts.ml import crest_fragment_merge as fragments
from scripts.ml import merged_crest as model
from shapely.geometry import Polygon


def line(a, b, kind="ridge", **evidence):
    return dict(kind=kind, points=[a, b], **evidence)


def test_member_provenance_and_reversed_diagonal_union():
    a = line([2, 10], [6.02, 6])
    b = line([9, 2.95], [5.03, 7])
    c = line([9, 7], [2, 6], "valley")
    saved = deepcopy([a, b, c])
    members = model.original_members([a, b, c], {0: 1, 1: 1, 2: 0}, 0.1)
    assert list(members) == [1] and len(members[1]) == 2
    p = fragments.union(members[1])
    q = fragments.union([v[::-1] for v in members[1][::-1]])
    assert {tuple(v) for v in p} == {tuple(v) for v in q}
    np.testing.assert_allclose(sorted(p.tolist()), [[0.2, 1], [0.9, 0.295]])
    assert saved == [a, b, c]


def test_a_crossing_shadow_without_independent_support_is_not_a_stop():
    f = np.zeros((3, 180))
    f[:, 8] = 2
    f[:, 22:26] = [0.24, 0.20, 0.99, 1.0]
    f[:, 29] = 0.05
    z = model.Ends(
        np.array([[0.0, 0.0], [0.0, 2.0], [0.1, 2.1]]),
        np.array([0, 2, 2]),
        f,
        np.array([0.0, -2.0, -1.9]),
    )
    assert not np.any(model.transverse_stop(z))
    z.kinds[2] = 4
    assert model.transverse_stop(z)[1] > 0.8
    z.features[1, 25] = 0.0
    assert model.transverse_stop(z)[1] == 0


def test_joint_selection_can_trim_an_inherited_stop_and_keep_the_opposite_end():
    a = model.Ends(
        np.array([[0.0, 0.0], [2.0, 0.0]]),
        np.array([0, 2]),
        np.zeros((2, 180)),
        np.array([0.0, -2.0]),
    )
    b = model.Ends(
        np.array([[10.0, 0.0], [12.0, 0.0]]),
        np.array([0, 1]),
        np.zeros((2, 180)),
        np.array([0.0, 2.0]),
    )
    seed = np.array([a.points[0], b.points[0]])
    ia, ib = np.indices((2, 2)).reshape(2, -1)
    pred = (
        ia,
        ib,
        b.points[ib, 0] - a.points[ia, 0],
        np.array([0.1, 0.96]),
        np.array([0.7, 0.99]),
        np.array([0.4, 0.6, 0.9, 1.0]),
    )
    rule = dict(merged=0.5, other=0.5, relative=0.05, gain=0.01)
    assert model.selection(a, b, seed, pred, rule, True, [False, True]) == (1, 0)
    assert model.selection(a, b, seed, pred, rule, False, [False, True]) == (0, 0)


def test_distinct_parallel_paths_and_a_real_internal_stop_cannot_be_joined():
    f = model.Frame(
        Image.new("RGB", (200, 100), "gray"), Polygon([(0, 0), (199, 0), (199, 99), (0, 99)]), 0.1
    )
    a, b = line([20, 45], [115, 45]), line([80, 45], [180, 45])
    lines = [a, b]
    scored = [(0.98, 0, 1)]
    rule = dict(confidence=0.90, width=0.4)
    assert fragments.grouped(f, lines, scored, rule, {}) == [[0, 1]]
    protected = fragments.constraints(
        lines, [dict(action="keep-junction", inputSlot=0, tip=[115, 45])], {0: 0, 1: 1}, 0.1
    )
    assert not fragments.grouped(f, lines, scored, rule, protected)
    assert (
        fragments.observations(
            f, np.array(a["points"]) * 0.1, np.array(b["points"]) * 0.1 + [0, 1.2]
        )
        is None
    )


def test_saved_survey_correction_is_independent_of_automatic_drawing():
    from scripts.ml.training import evaluate_merged_crest as evaluate

    packet = evaluate.old.read(fragments.OUT / "true-stop.json")
    assert packet["before"]["signedBeyondM"][1] == pytest.approx(2.52, abs=0.005)
    assert packet["automatic"]["errorM"][1] < 0.5
    assert packet["surveyCorrected"]["errorM"][1] == 0
    assert (
        packet["surveyCorrected"]["pointsNorthSouth"][0] == packet["before"]["pointsNorthSouth"][0]
    )
    assert packet["reviewedDrawing"][packet["afterSlot"]] == packet["surveyCorrectedLine"]
    assert packet["automaticLine"] != packet["surveyCorrectedLine"]


def test_unmeasurable_join_keeps_its_geometry_and_records_both_unresolved_stops():
    image = Image.new("RGB", (80, 80), "gray")
    roof = Polygon([(2, 2), (75, 2), (75, 75), (2, 75)])
    lines = [line([20, 40], [25, 40]), line([23, 40], [27, 40])]
    originals = deepcopy(lines)
    drawn, events, _ = model.refine(image, roof, 0.1, lines, ([lines[0]], [], {0: 0, 1: 0}), {})
    assert drawn[0]["points"] == originals[0]["points"] and lines == originals
    assert events[0]["status"] == "needs-review"
    assert [r["candidates"] for r in events[0]["ends"]] == [0, 0]
