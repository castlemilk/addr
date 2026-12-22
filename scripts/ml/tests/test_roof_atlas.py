"""Regression checks for evaluation-only straightening, edge coverage, and label conflict."""

import pytest
from scripts.ml.roof_atlas import covered, straight_runs
from shapely import Polygon, box
from shapely.affinity import scale, translate


def test_keep_real_setbacks_but_remove_false_handle():
    roof = Polygon([(0, 0), (50, 0.4), (100, 0), (100, 100), (51, 100), (51, 96), (0, 96)])
    out = straight_runs(roof, 0.1)
    assert list(out.exterior.coords) == [
        (0, 0),
        (100, 0),
        (100, 100),
        (51, 100),
        (51, 96),
        (0, 96),
        (0, 0),
    ]
    assert out.is_valid and out.symmetric_difference(roof).area <= 0.03 * roof.area


def test_unchanged_courtyard_and_square():
    courtyard = Polygon(box(0, 0, 10, 10).exterior, [box(3, 3, 7, 7).exterior])
    for q in [courtyard, box(0, 0, 10, 10), Polygon()]:
        assert straight_runs(q, 0.1) is q
    assert covered(box(0, 0, 10, 10), courtyard, 1) == pytest.approx(40 / 56)


def test_agreement_is_not_iou_or_recall_of_detections():
    truth = box(0, 0, 10, 10)
    shifted = translate(truth, 1, 0)
    assert covered(shifted, truth, 1) == pytest.approx((18 + 4 * 0.35) / 40)
    assert covered(truth, truth, 0.075) == 1
    assert covered(Polygon(), truth, 0.075) == 0
    assert covered(
        scale(shifted, 10, 10, origin=(0, 0)), scale(truth, 10, 10, origin=(0, 0)), 0.1
    ) == pytest.approx(covered(shifted, truth, 1))


def test_partial_eave_is_asymmetric():
    half = box(0, 0, 5, 10)
    whole = box(0, 0, 10, 10)
    assert covered(half, whole, 1) != covered(whole, half, 1)
    assert covered(half, whole, 1) == pytest.approx(20.7 / 40)


@pytest.mark.parametrize("bad", [0, -1, None, float("nan")])
def test_bad_reference_is_never_zero_quality(bad):
    with pytest.raises(ValueError):
        covered(
            box(0, 0, 5, 5),
            Polygon() if bad is None else box(0, 0, 5, 5),
            1 if bad is None else bad,
        )


def test_multiple_chords_cannot_accumulate_without_bound():
    original = Polygon([(0, 0), (2, 0.9), (4, 1.4), (6, 2), (8, 1.1), (10, 0), (10, 40), (0, 40)])
    result = straight_runs(original, 0.1)
    assert result.boundary.hausdorff_distance(original.boundary) * 0.1 <= 0.18
    assert len(result.exterior.coords) > 5


def test_atlas_empty_and_physical_rows_are_separate():
    rows = _archive()
    assert len(rows) == 264 and len({(r["cohort"], r["item"]) for r in rows}) == 264
    missing = [r for r in rows if r["scored"] == "False"]
    assert len(missing) == 22 and all(r["sam_iou"] == r["sam_coverage"] == "" for r in missing)
    assert len([r for r in rows if r["cohort"] == "fresh" and r["sam_iou"]]) == 17
    assert all(
        r["before_iou"] == r["sam_auto_iou"] and r["sam_auto_changed"] != "True" for r in rows
    )
    assert not any(r["label_iou"] for r in rows if r["cohort"] not in ("edited", "accepted"))


def test_high_overlap_still_flags_bad_corner_and_preserves_negative():
    rows = {r["item"]: r for r in _archive() if r["cohort"] in ("edited", "accepted", "fresh")}
    pale = rows["Rb1563"]
    assert float(pale["sam_iou"]) > 0.94 and float(pale["sam_maxM"]) > 1.9
    assert float(rows["228"]["old_sam_maxM"]) <= 0.35 < float(rows["228"]["sam_maxM"])
    assert rows["R83494"]["sam_changed"] == "False"
    assert rows["R83494"]["old_sam_changed"] == "True"
    assert float(rows["236"]["label_iou"]) < 0.50
    # The control over exposed ground needs an aerial read, never a fabricated perfect redraw.
    assert rows["188"]["label_iou"] == "" and rows["188"]["before_iou"] == "1.0"


def _archive():
    import csv
    from pathlib import Path

    path = Path(__file__).resolve().parents[3] / "docs/roof-model-loops/roof-atlas/items.csv"
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))
