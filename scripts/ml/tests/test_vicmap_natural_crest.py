from copy import deepcopy

import numpy as np
import pytest
from PIL import Image, ImageDraw
from scripts.ml import natural_crest as geometry
from scripts.ml import natural_crest_model as model
from shapely.geometry import Polygon


def test_only_foliage_connected_over_eave_counts_as_an_obstruction():
    image = Image.new("RGB", (120, 120), "gray")
    paint = ImageDraw.Draw(image)
    paint.rectangle((1, 40, 34, 55), fill=(26, 117, 31))
    paint.rectangle((70, 65, 85, 81), fill=(26, 117, 31))
    poly = Polygon([(20, 20), (100, 20), (100, 100), (20, 100)])
    frame = geometry.Frame(image, poly, 0.1)
    assert frame.crown[47, 29] == 1
    assert frame.crown[75, 75] == 0


def test_straight_crest_can_reach_far_eave_and_stop_at_fold():
    frame = geometry.Frame(
        Image.new("RGB", (240, 120), "gray"),
        Polygon([(10, 10), (230, 10), (230, 110), (10, 110)]),
        0.1,
    )
    lines = [
        dict(kind="ridge", points=[[45, 60], [98, 60]]),
        dict(kind="hip", points=[[152, 60], [180, 22]]),
    ]
    p, c, x = frame.propose(lines, 0)
    assert np.any(
        (c[:, 2] == geometry.End.EAVE) & (np.linalg.norm(p[:, 1] - [23, 6], axis=1) < 0.01)
    )
    assert np.any(
        (c[:, 2] == geometry.End.FOLD) & (np.linalg.norm(p[:, 1] - [15.2, 6], axis=1) < 0.01)
    )
    assert np.isfinite(x).all()


def test_courtyard_limits_both_sides_of_a_crest():
    outline = Polygon(
        [(0, 0), (16, 0), (16, 9), (0, 9)], holes=[[(6, 3), (10, 3), (10, 6), (6, 6)]]
    )
    assert geometry.span_at(outline, np.array([4, 4]), np.array([1, 0]), 45) == pytest.approx(
        (-4, 2)
    )
    assert geometry.span_at(outline, np.array([12, 4]), np.array([1, 0]), 45) == pytest.approx(
        (-2, 4)
    )


def test_a_duplicate_maps_to_its_survivor_and_distinct_parallel_roofs_remain():
    p = np.array([[[1.0, 3.0], [9.0, 3.0]]])
    c = np.zeros((1, 3), int)
    obs = {
        i: model.prepare(p + np.array([0.0, h]), c, np.array([prob]), np.array([prob]))
        for i, (h, prob) in enumerate(((0, 0.95), (0.22, 0.70), (2.1, 0.92)))
    }
    lines = [dict(kind="ridge", points=v["p"][0].tolist()) for v in obs.values()]
    original = deepcopy(lines)
    out, edits, loc = model.render(
        lines,
        obs,
        1.0,
        dict(
            axis=0.5,
            quality=0.5,
            gain=0.05,
            registeredGain=0.2,
            recheck=0.25,
            overlap=0.65,
            duplicateWidth=0.4,
            nearbyWidth=1.8,
            weakAxis=0.43,
        ),
    )
    assert (
        out == [lines[0], lines[2]]
        and loc == {0: 0, 1: 0, 2: 1}
        and edits[0]["action"] == "duplicate"
    )
    assert lines == original


def test_native_entry_preserves_other_folds_and_rejects_invalid_scale():
    image = Image.new("RGB", (60, 60), "gray")
    shell = Polygon([(2, 2), (56, 2), (56, 55), (2, 55)])
    line = dict(kind="valley", points=[[3, 3], [15, 15]])
    out, edits, locations = model.trace(image, shell, 0.1, [line])
    assert out == [line] and not edits and locations == {0: 0}
    with pytest.raises(ValueError):
        model.trace(image, shell, 0, [line])


def test_a_hip_on_last_two_ridge_pixels_keeps_its_connected_stop():
    from scripts.ml import crest_junction as junction

    frame = geometry.Frame(
        Image.new("RGB", (100, 90), "gray"), Polygon([(10, 10), (90, 10), (90, 80), (10, 80)]), 0.1
    )
    lines = [
        dict(kind="ridge", points=[[50, 70], [50, 30]]),
        dict(kind="hip", points=[[50, 32], [74, 10]]),
    ]
    updated = [dict(lines[0], points=[[50, 70], [50, 10]]), lines[1]]
    move = dict(action="place-end", end=1, inputSlot=0, signedMoveM=2.0, tip=[50, 10])
    rule = dict(metres=0.18, pixels=2)
    result, events, _ = junction.protect(frame, lines, 0.1, (updated, [move], {0: 0, 1: 1}), rule)
    assert result == lines and events[0]["action"] == "keep-junction"
    other = [lines[0], dict(kind="hip", points=[[59, 30], [74, 10]])]
    assert not junction.supported(junction.contacts(frame, other, 0, 1), 0.1, rule)


def test_single_end_candidates_leave_the_visible_crest_axis_fixed():
    from scripts.ml import crest_tip

    poly = Polygon([(10, 10), (230, 10), (230, 110), (10, 110)])
    frame = geometry.Frame(Image.new("RGB", (240, 120), "gray"), poly, 0.1)
    observed = [dict(kind="ridge", points=[[44, 53], [100, 53]])]
    original = deepcopy(observed)
    ends, _, features = crest_tip.options(frame, observed, 0, 1)
    np.testing.assert_allclose(ends[:, 1], 5.3)
    assert (
        ends[:, 0].max() == pytest.approx(23)
        and np.isfinite(features).all()
        and observed == original
    )
