import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from scripts.ml import roof_valley_recovery as model
from scripts.ml import valley_recovery_evidence as evidence
from scripts.ml.query_scene_folds import parallel_valley_checks
from shapely.geometry import Polygon, box


def row(kind, ident, points, source="directValleyNet"):
    return dict(kind=kind, id=ident, points=points, source=source, score=0.9)


def test_withdrawals_only_touch_machine_valleys_with_measured_evidence():
    wrong = row("valley", "v", [[0, 0], [10, 10]])
    checked = row("valley", "human", [[0, 2], [3, 5]], "human")
    aligned = row("valley", "paired", [[4, 4], [7, 9]], "opticalValleyAlignment")
    ridge = row("ridge", "ridge", [[6, 6], [10, 2]])
    missing = row("valley", "unobserved", [[1, 3], [2, 5]])
    data = [wrong, checked, aligned, ridge, missing]
    scores = {evidence.axis_key(r): 0.005 for r in data[:-1]}
    assert model.retained(data, scores, 0.1) == ([checked, aligned, ridge, missing], ["v"])
    assert data[0] is wrong


def test_both_review_and_automatic_check_crossings_and_keep_existing_crests():
    ridge = row("ridge", "ridge", [[5, 5], [35, 5]])
    bad = row("valley", "cross", [[10, -8], [10, 19]], "roofValleyRecovery")
    new = row("valley", "join", [[10, 5], [12, 25]], "roofValleyRecovery")
    dup = row("valley", "repeat", list(reversed(new["points"])), "roofValleyRecovery")
    old = {"lines": [ridge], "apexes": [{"id": "apex", "point": [5, 5]}]}
    settings = {"retain": 0.1, "add": 0.8, "limit": 3}
    current = model.layer(old, {}, [bad, new, dup], 0.2, settings)
    assert current["lines"] == [ridge, new] and current["apexes"] == old["apexes"]
    assert old["lines"] == [ridge]


def test_source_pixels_and_complete_outlines_are_required_to_recheck_a_valley():
    image = Image.new("RGB", (180, 180), "#708070")
    blank = {"lines": [], "reviewCrests": {"lines": []}}
    assert evidence.measure(image, box(10, 10, 120, 120), 0.1, blank) is None
    assert evidence.measure(image, box(0, 5, 130, 120), 0.1, blank) is None
    assert evidence.measure(image, Polygon(), 0.1, blank) is None


def test_close_pair_is_flagged_only_on_the_drawing_that_contains_both_axes():
    a = row("valley", "a", [[15, 20], [45, 20]])
    b = row("valley", "b", [[15, 22], [45, 22]])
    image = Image.new("RGB", (65, 70), "#686868")
    trace = {"lines": [a], "reviewCrests": {"lines": [a, b]}}
    flags = parallel_valley_checks(image, box(5, 5, 60, 60), 0.1, trace)
    assert flags == {
        "automatic": [],
        "review": [{"lines": ["a", "b"], "point": [30, 21], "gapM": 0.2}],
    }


def test_aligned_valley_reserves_its_discarded_axis_for_other_candidates():
    direct = row("valley", "same", [[0, 5], [42, 5]])
    aligned = row("valley", "same", [[0, 10], [42, 15]], "opticalValleyAlignment")
    rejected = row("valley", "short", [[5, 5], [20, 5]], "roofValleyRecovery")
    keep = {"lines": [aligned], "apexes": []}
    axes = model.alternate_axes(keep, {"lines": [direct]})
    assert len(axes) == 1
    assert model.additions([], [rejected], 0.2, 0.8, 1, axes) == []
    assert model.additions([], [rejected], 0.2, 0.8, 1) == [rejected]


def test_paired_returns_require_their_own_cutoff_and_skip_an_existing_branch():
    seed = row("valley", "existing", [[0, 0], [10, 10]])
    new = row("valley", "other", [[0, 0], [-10, 10]], "pairedRidgeReturns")
    new["score"] = 0.25
    roof = {"lines": [seed], "apexes": []}
    base = {"retain": 0.1, "add": 0.9, "limit": 2}
    assert model.layer(roof, {}, [], 0.2, {**base, "paired": 1.01}, pairs=[seed, new])["lines"] == [
        seed
    ]
    assert model.layer(roof, {}, [], 0.2, {**base, "paired": 0.2}, pairs=[seed, new])["lines"] == [
        seed,
        new,
    ]


def test_numerical_model_and_model_selection_are_bound_to_the_release():
    raw = model.REGISTRATION.read_bytes()
    prior = model.prior.REGISTRATION.read_bytes()
    card, w = model.registered(raw, prior)
    assert np.isfinite(w["value"]).all()
    assert card["evidence"] == hashlib.sha256(Path(evidence.__file__).read_bytes()).hexdigest()
    with pytest.raises(ValueError):
        model.registered(json.dumps({**card, "weights": "0" * 64}).encode(), prior)
    with pytest.raises(ValueError):
        model.registered(raw, b"different parent")


def test_eave_coordinate_roundoff_clips_a_tip_and_rejects_a_real_excursion_or_hole():
    roof = Polygon([(0, 0), (20, 0), (20, 20), (0, 20)], holes=[[(1, 1), (3, 1), (3, 4), (1, 4)]])
    tip = row("valley", "roundoff", [[5, 7], [20.00004, 7]])
    outside = row("valley", "outside", [[5, 7], [20.001, 7]])
    hole = row("valley", "hole", [[0, 2], [10, 2]])
    assert model.inside_outline([tip, outside, hole], roof) == [
        {**tip, "points": [[5, 7], [20, 7]]}
    ]
