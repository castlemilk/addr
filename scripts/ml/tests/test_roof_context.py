"""Local model tests. No archive, labels or weights required."""

import numpy as np
import pytest
from scripts.ml import roof_context as geom
from scripts.ml.training import (
    features_roof_context as features,
)
from scripts.ml.training import (
    join_roof_context as join,
)
from scripts.ml.training import (
    judge_roof_context as judge,
)
from scripts.ml.training import (
    predict_roof_context as predict,
)
from scripts.ml.training import (
    surfaces_roof_context as fit,
)
from shapely import Polygon, box


def evidence():
    x = np.zeros(140)
    x[[0, 7, 5, 12, 34, 39]] = 0.99
    x[29] = 0.1
    return x


def test_tiny_contact_and_a_drive_are_insufficient():
    main = box(0, 0, 10, 10)
    assert geom.add_surface(main, box(10, 10, 12, 12), 1) is None
    assert geom.add_surface(main, box(11, 1, 14, 5), 1) is None
    assert geom.add_surface(main, box(10.15, 1, 14, 5), 1) is not None


def test_north_cover_does_not_cut_southern_return():
    main = box(0, 0, 10, 10)
    joined, reason = join.add(main, box(0, 0.1, 10, 13), 1, evidence())
    assert reason == "shared eave" and joined.covers(main) and joined.area == 130
    assert join.add(main, joined, 1, evidence(), [box(6, 13.1, 9, 16)])[1] == "mapped neighbour"


def test_opening_protected():
    p = Polygon(box(0, 0, 10, 10).exterior, [box(3, 3, 7, 7).exterior])
    assert join.add(p, box(0, 0, 10, 10), 1, evidence())[1] == "opening"
    masks = list(geom.hypotheses(p, [geom.Part(box(0, 0, 10, 10), "wide", 0.8)], 0.4, [32, 32]))
    assert masks and all(s.poly.intersection(box(3, 3, 7, 7)).area == 0 for s in masks)


def test_one_view_alone_unreliable():
    x = evidence()
    x[39] = 0
    assert join.add(box(0, 0, 10, 10), box(0, 0, 10, 13), 1, x)[1] == "weak in one crop"


def test_two_readings_of_one_footprint():
    p = box(0, 0, 10, 10)
    q = box(0, 0, 10, 13)
    assert fit.targets(p, q, p, 1)[3] == 1
    assert fit.targets(p, q, q, 1)[3] == 0


def test_morelle_two_unit_seam():
    x = evidence()
    x[23] = 0.94
    opts = [{}, dict(x=x)]
    assert fit.select(opts, ([0, 0.5], [0, 0.9], np.zeros((2, 10))), 0.002) == (
        1,
        1,
        0,
        "different surface",
    )
    x[23] = 0
    assert fit.select(opts, ([0, 0.5], [0, 0.9], np.zeros((2, 10))), 0.002)[2] == 1


def test_missing_wide_detection_is_scored():
    target = predict.dump(box(0, 0, 10, 10))
    result = judge.grade(dict(before=None, back=target), target, 0.1, [])
    metrics = judge.summarize([dict(values=result)])
    assert metrics["before"]["misses"] == metrics["before"]["absent"] == 1
    assert metrics["back"]["gained"] == 1 and metrics["back"]["iou"] == 1


def test_address_offset_includes_holes():
    a = dict(
        bounds=[20, 25],
        context={"bounds": [10, 20]},
        annotations=[
            dict(
                ring=list(box(0, 0, 9, 9).exterior.coords),
                holes=[list(box(1, 1, 3, 3).exterior.coords)],
            )
        ],
    )
    p = Polygon(*judge.address(a))
    assert p.bounds == (10, 5, 19, 14) and p.area == 77


def test_different_source_refused(tmp_path):
    file = tmp_path / "old"
    file.write_bytes(b"alien")
    with pytest.raises(ValueError, match="Photo mismatch"):
        features.observe(dict(id="any", photo=file, sha="stale"))


def test_native_window_placement_and_confidence():
    m = np.zeros((2, 16, 16), np.uint8)
    m[:, 3:11, 2:9] = 255
    result = list(geom.instances(m, [0.89, 0.03], np.array([6, 7]), 0.5, "wide"))
    assert len(result) == 1 and result[0].poly.bounds == (8, 10, 14, 17)
    assert not result[0].clipped
    assert geom.primary(result, [100, 100], 0.5) is None
    assert geom.primary(result, [10, 12], 0.5).equals(result[0].poly)


def test_shift_is_different_from_width_error():
    from scripts.ml.training.diagnose_roof_context import bounds

    p = box(0, 0, 10, 8)
    result = bounds(p, box(1, 1, 11, 9), 1)
    assert result["kind"] == "translation fits" and result["diagnostic"]["gapM"] == 0
    result = bounds(p, box(1, 1, 12, 9), 1)
    assert result["kind"] == "different span" and result["lowerBoundM"] == 0.5


def test_internal_return_is_not_explained_by_span():
    from scripts.ml.training.diagnose_roof_context import bounds

    p = box(0, 0, 10, 8)
    notch = p - box(4, 6, 6, 10)
    result = bounds(p, notch, 1)
    assert result["kind"] == "unresolved" and result["lowerBoundM"] == 0
