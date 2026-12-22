"""Regression cases for paired roof returns, protected geometry and the registered weights."""

import json

import numpy as np
import pytest
from scripts.ml import roof_aerial_valleys as model

POLICY = {"corner": 1.01, "opposite": 1.01, "withdraw": 0, "replaceMargin": 0.05, "limit": 4}


def test_coupled_seams_share_one_head_and_roll_back_together():
    ps = [
        model.ev.Hypothesis(np.array([outfall, [7, 6]], float), "inward_corner", f"corner-{i}", ())
        for i, outfall in enumerate(([2, 6], [7, 1]))
    ]
    x = np.zeros((2, len(model.ev.NAMES)))
    for name, values in {
        "valley_junction": [1, 1],
        "other_arm": [8.5, 9],
        "native_coverage": [0.9, 0.2],
        "line_support": [0.78, 0.34],
    }.items():
        x[:, model.FEATURE[name]] = values
    probs = np.array([0.82, 0.7])
    chosen = model.choose({"lines": []}, ps, x, probs, 1, POLICY)
    assert [line["points"][1] for line in chosen["lines"]] == [[7, 6], [7, 6]]
    assert [e["guide"] for e in chosen["aerialValleyEdits"]] == ["shared_junction"] * 2
    protected = dict(
        id="signed", kind="ridge", source="human", checked=True, points=[[5, 3], [9, 3]]
    )
    original = {"lines": [protected]}
    rejected = model.choose(original, ps, x, probs, 1, POLICY)
    assert rejected["lines"] == [protected] and rejected["aerialValleyEdits"] == []
    assert original == {"lines": [protected]}


def test_one_crease_with_multiple_extents_does_not_establish_repeated_valleys():
    p = np.array([[1, 2], [6, 2]], float)
    ps = [model.ev.Hypothesis(p, "recurring_arm", "same-arm", ()) for _ in range(3)]
    x = np.ones((3, len(model.ev.NAMES)))
    x[:, model.FEATURE["consistent_step"]] = 5
    assert model.score_options(ps, x, np.ones(3), POLICY) == []


def test_model_verifies_weights_and_parent_before_scoring():
    card = model.REGISTRATION.read_bytes()
    weights = model.WEIGHTS.read_bytes()
    codes = (
        model.digest(model.__file__),
        model.digest(model.parent.REGISTRATION),
        model.digest(model.ev.__file__),
    )
    registered, trees, forest = model.release(card, weights, *codes)
    assert json.loads(card)["version"] == registered["version"] == model.VERSION
    probs = model.predict_scores(np.zeros((2, len(model.ev.NAMES))), trees, forest)
    assert probs.shape == (2,) and np.all((probs > 0) & (probs < 1))
    with pytest.raises(ValueError, match="registration"):
        model.release(card, weights + b" ", *codes)


def test_keep_full_single_crease_and_preserve_connected_drawing_in_review():
    from scripts.ml import roof_aerial_junctions as joined

    original = dict(id="seam", kind="valley", source="directValleyNet", points=[[2, 3], [8, 3]])
    trimmed = {**original, "points": [[3.2, 3], [8, 3]]}
    edit = dict(id="seam", guide="opposite_arm", method="place", before=original)
    layer = dict(lines=[trimmed], aerialValleyEdits=[edit])
    assert joined.full_span(layer, 1)["lines"] == [original]
    assert layer["lines"] == [trimmed]

    a = dict(id="a", kind="valley", source="aerialValleyReturn", points=[[2, 7], [7, 7]])
    b = dict(id="b", kind="valley", source="aerialValleyReturn", points=[[7, 2], [7, 7]])
    auto = dict(
        lines=[a, b], aerialValleyEdits=[dict(id=x["id"], guide="shared_junction") for x in (a, b)]
    )
    optional = dict(
        id="possible-hip", kind="hip", source="editedRoofCrestWeights", points=[[7, 3], [7, 6.5]]
    )
    rev = dict(lines=[optional])
    updated = joined.review_junctions(auto, rev, 1)
    assert updated["lines"] == [a, b]
    assert updated["aerialAlternatives"] == [optional]
    assert rev["lines"] == [optional]
    protected = {**optional, "checked": True}
    assert joined.review_junctions(auto, dict(lines=[protected]), 1)["lines"] == [protected]
