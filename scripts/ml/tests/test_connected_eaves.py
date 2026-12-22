"""Geometry regressions independent of local captures, trained weights or test annotations."""

import numpy as np
import pytest
from scripts.ml import roof_connected_corners as corners
from scripts.ml import roof_connected_material as colour
from scripts.ml import roof_connected_repair as solver
from scripts.ml import roof_connected_route as final
from scripts.ml.roof_extent_repairs import same_grid
from scripts.ml.training.angle_connected_eaves import nick
from scripts.ml.training.diagnose_connected_eaves import bound
from scripts.ml.training.select_connected_eaves import labels
from shapely import Polygon, box
from shapely.affinity import translate


def test_no_review_roofs_in_fit():
    for name in ("local", "unseen", "confirmation"):
        with pytest.raises(ValueError):
            labels(name)


def test_unchanged_upper_keeps_footprint_and_hole():
    p = box(0, 0, 40, 40) - box(5, 5, 12, 10)
    main, lower = final.partition(p, box(0, 0, 40, 28))
    assert lower.area and main.intersection(lower).area == 0
    assert (main | lower).equals(p)
    assert final.partition(p, box(1, 1, 3, 3))[0].equals(p)


def test_overlapping_crops_are_not_just_nearby_roofs():
    a = np.arange(10000).reshape(100, 100)
    left = dict(origin=(0, 0), rgb=a[:90, :90])
    right = dict(origin=(10, 10), rgb=a[10:, 10:].copy())
    assert same_grid(left, right)
    right["rgb"][1, 1] += 1
    assert not same_grid(left, right)
    p = box(0, 0, 55, 48)
    assert solver.same_extent(p, box(-1, 0, 55, 47))
    assert not solver.same_extent(p, box(0, 0, 55, 20))
    assert not solver.same_extent(p, box(53, 0, 80, 48))


def test_neighbour_and_capture_veto():
    p = box(0, 0, 30, 20)
    q = box(0, 0, 40, 20)
    assert final.hazard(p, q, 0.12, p) == "wider view"
    assert final.hazard(p, q, 0.12, None, [box(33, 5, 50, 20)]) == "neighbour"
    with pytest.raises(ValueError):
        final.hazard(p, q, float("nan"))


def test_angular_corner_stays_on_two_rays():
    y = box(10, 10, 110, 90)
    assert not list(corners.offer(y - box(80, 75, 130, 100), 0, 0.1))  # 4.5 m² limit
    p = y - box(90, 75, 130, 100)
    q = next(corners.offer(p, 0, 0.1))[0]
    assert q.equals(y)
    assert not list(corners.offer(y, 0, 0.1))


def test_displaced_shape_has_a_rigid_solution_but_wrong_width_does_not():
    p = box(0, 0, 80, 50)
    assert bound(p, translate(p, 8, -5), 0.1)["maxM"] < 1.0e-6
    assert bound(p, box(0, 0, 90, 50), 0.1)["minimum"] == pytest.approx(0.5)


def test_no_cut_across_a_designed_chamfer_or_a_simple_flat_roof():
    for p in [box(0, 0, 50, 40), Polygon([(0, 0), (45, 0), (60, 10), (60, 50), (0, 50)])]:
        assert solver.consensus(p, [box(0, 0, 30, 25)] * 2, 0.1).equals(p)


def test_combined_trim_is_topologically_clean():
    p = Polygon(
        [(0, 0), (25, 0), (34, -4), (41, -5), (53, -4), (61, 0), (90, 0), (90, 50), (0, 50)]
    )
    cover = box(0, 0, 90, 50)
    clean = solver.consensus(p, [cover, cover], 0.25)
    assert clean.is_valid and clean.area < p.area
    assert clean.minimum_clearance > 0.01 and (cover - clean).area < 1.0e-5
    assert solver.consensus(p, [p, cover], 0.25).equals(p)


def test_search_cannot_jump_to_a_distant_roof():
    seed = np.zeros((120, 100), dtype="uint8")
    seed[5:104] = 1
    fg = np.zeros_like(seed, dtype="f")
    fg[90:110] = 1.0
    edge = fg * 0
    mask = colour.anchored_profile(fg, seed, edge, edge, 0.12, 5)
    assert np.all(mask.argmax(0) < 50)


def test_missing_corner_does_not_change_the_pixels_or_the_other_side():
    p = box(2, 4, 108, 61)
    q = nick(p, 0.12, 101)
    assert q.is_valid and p.covers(q) and q.area < p.area and p.bounds == q.bounds


def test_tying_a_kink_keeps_the_far_return():
    from scripts.ml.roof_connected_endpoint import tie

    # Three-pixel mask remnant at the new upper-left corner. The east-side turn is real.
    p = Polygon([(0, 60), (1.5, 2), (22, 2), (22, 0), (80, 0), (80, 50), (78, 61)])
    q = Polygon([(0, 0), (1.5, 2), (0, 60), (78, 61), (80, 50), (80, 0), (22, 0)])
    result = tie(p, q, 0.1, [0, 0, 1, 1])
    assert result.is_valid and result.area >= q.area
    assert set([(78.0, 61.0), (80.0, 50.0)]).issubset(set(result.exterior.coords))
    assert not result.equals(q)
    assert tie(p, q, 0.1, [0, 0, 1, 0.2]).equals(q)
    assert tie(p, q, 0.1, [0, 0, 1, 1], others=[box(-0.5, 60.1, 4, 70)]).equals(q)


def test_no_eave_pair_is_inferred_past_an_unrelated_step():
    from scripts.ml.roof_connected_endpoint import tie

    p = box(0, 0, 60, 60) - box(0, 0, 12, 14) - box(42, 42, 60, 60)
    q = p | box(0, 0, 12, 14)
    assert tie(p, q, 0.125, [0, 0, 1, 1]).equals(q)
