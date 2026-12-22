"""A photographed valley can replace a weak placement without moving a checked junction."""

import json

import numpy as np
import pytest
from PIL import Image
from scripts.ml import roof_seam_valleys as model
from shapely.geometry import box

POLICY = {"add": 0.9, "move": 0.5, "margin": 0.075, "veto": 0.07, "limit": 4}


def rank(points, kinds, groups, scores):
    p = np.array(points, float)
    x = np.zeros((len(p), len(model.evidence.NAMES)), np.float32)
    x[:, model.INDEX["length"]] = np.linalg.norm(p[:, 0] - p[:, 1], axis=1)
    x[:, model.INDEX["native_coverage"]] = 1
    bundle = model.evidence.Set(p, kinds, groups, x)
    return model.Ranked(bundle, np.array(scores), 1)


def test_replace_one_weak_valley_and_keep_exact_junction():
    line = dict(id="previous", kind="valley", source="directValleyNet", points=[[2, 2], [7, 2]])
    ridge = dict(id="crest", kind="ridge", source="directRoofCrests", points=[[7, 2], [10, 4]])
    layer = dict(lines=[line, ridge], apexes=[])
    scorer = rank(
        [line["points"], [[0.5, 2], [7.1, 2]]],
        ["existing", "native"],
        ["previous", "photograph"],
        [0.16, 0.97],
    )
    revised = scorer.choose(layer, POLICY)
    assert [v["id"] for v in revised["lines"]] == ["previous", "crest"]
    assert revised["lines"][0]["points"] == [[0.5, 2], [7, 2]]
    assert revised["lines"][1] == ridge and layer["lines"][0] == line
    assert [e["method"] for e in revised["seamValleyEdits"]] == ["replace"]


def test_crossing_checked_ridge_rejected_and_mirrored_duplicates_not_drawn_twice():
    ridge = dict(id="ridge", kind="ridge", checked=True, points=[[4, 0], [4, 7]])
    points = [[[1, 3], [7, 3]], [[1, 8], [7, 8]], [[7, 8.1], [1, 8.1]]]
    scorer = rank(
        points,
        ["native", "native", "mirrored_return"],
        ["cross", "edge", "alternate"],
        [0.98, 0.97, 0.965],
    )
    result = scorer.choose({"lines": [ridge]}, POLICY)
    assert result["lines"][0] == ridge and len(result["lines"]) == 2
    assert result["lines"][1]["points"] == points[1]


@pytest.mark.parametrize(
    "guard", [{"checked": True}, {"humanEdited": True}, {"positionSource": "aerialValleyReturn"}]
)
def test_human_and_registered_valley_survive_alternate_and_low_score(guard):
    original = dict(
        id="valley", kind="valley", source="directValleyNet", points=[[2, 4], [9, 4]], **guard
    )
    scorer = rank(
        [original["points"], [[2.2, 4.3], [9.2, 4.3]]],
        ["existing", "native"],
        ["valley", "alternate"],
        [0.005, 0.99],
    )
    assert scorer.choose({"lines": [original]}, POLICY)["lines"] == [original]


def test_registered_features_and_tamper_detection():
    card = model.REGISTRATION.read_bytes()
    weights = model.WEIGHTS.read_bytes()
    inputs = (
        model.digest(model.__file__),
        model.digest(model.evidence.__file__),
        model.digest(model.parent.REGISTRATION),
        model.PAIR_WEIGHTS.read_bytes(),
        model.digest(model.pairs.__file__),
    )
    rules, forest, _ = model.loaded(card, weights, *inputs)
    assert rules == json.loads(card)["policy"]
    bundle = model.evidence.Set(
        np.zeros((1, 2, 2)),
        ["native"],
        ["seam"],
        np.zeros((1, len(model.evidence.NAMES)), np.float32),
    )
    assert 0 < model.score_bundle(bundle, forest)[0] < 1
    with pytest.raises(ValueError, match="registration"):
        model.loaded(card, weights + b"x", *inputs)
    photo = Image.new("RGB", (30, 30))
    assert len(model.evidence.pool(photo, box(5, 5, 7, 7), 0.2, {}).points) == 0


def test_pair_model_can_prefer_a_better_extent_below_the_original_crease_score():
    original = dict(id="original", kind="valley", source="directValleyNet", points=[[2, 2], [8, 2]])
    candidate = [[1, 2], [8, 2]]
    scorer = rank(
        [original["points"], candidate], ["existing", "native"], ["original", "photo"], [0.93, 0.90]
    )
    policy = {**POLICY, "pair": 0.92}
    scorer.better[0, 1] = 0.15
    assert scorer.choose({"lines": [original]}, policy)["lines"] == [original]
    scorer.better[0, 1] = 0.97
    after = scorer.choose({"lines": [original]}, policy)
    assert len(after["lines"]) == 1 and after["lines"][0]["points"] == candidate


def test_optional_new_arm_must_meet_an_observed_junction():
    ridge = dict(id="ridge", kind="ridge", source="directRoofCrests", points=[[4, 4], [8, 4]])
    scorer = rank(
        [[[4.13, 4.1], [2, 7]], [[11, 9], [14, 9]]],
        ["native", "native"],
        ["arm", "unattached"],
        [0.98, 0.99],
    )
    chosen = scorer.choose({"lines": [ridge]}, {**POLICY, "joined": True})
    assert len(chosen["lines"]) == 2
    assert chosen["lines"][1]["points"] == [[4, 4], [2, 7]]


def test_final_drawing_rejects_short_duplicate_in_either_line_order():
    from scripts.ml import roof_seam_guard as guard

    # The early duplicate test projected only onto the newly added segment. The
    # longer support and shorter, slightly angled trace must agree in both directions.
    g = 0.20833333333333334
    crest = dict(id="saved", kind="valley", checked=True, points=[[0, 0], [38.5206, 2.5325]])
    short = dict(id="extra", kind="valley", points=[[28.6355, 2.4653], [17.8052, 4.6961]])
    assert not model.geometry.seams.conflict(
        np.array(short["points"]), [np.array(crest["points"])], g
    )
    assert guard.collides(crest, short, g) and guard.collides(short, crest, g)
    for order in ([crest, short], [short, crest]):
        drawing = dict(lines=order, seamValleyEdits=[dict(id="extra", method="add", before=None)])
        revised = guard.checked(drawing, g)
        assert revised["lines"] == [crest] and revised["seamValleyEdits"] == []
        assert revised["seamConflictChecks"][0]["id"] == "extra"
        assert drawing["lines"] == order


def test_final_guard_keeps_existing_geometry_and_verifies_parent_identity():
    from scripts.ml import roof_seam_guard as guard

    graph = dict(
        lines=[],
        reviewCrests=dict(lines=[]),
        version=model.VERSION,
        checkpointSha256=model.digest(model.REGISTRATION),
    )
    assert guard.apply(graph, 1)["version"] == guard.VERSION
    with pytest.raises(ValueError, match="registered"):
        guard.apply({**graph, "checkpointSha256": "old"}, 1)
