import numpy as np
from scripts.ml import valley_endpoint_choice as model
from shapely.geometry import LineString, Polygon


def test_metric_strip_follows_same_pixels_from_either_end_and_clips_at_image_border():
    y, x = np.mgrid[:128, :128].astype(np.float32)
    fields = np.stack([x, y] * 8)
    xy = np.array([[[3, 4], [21, 4]], [[0, 0], [5, 0]]], np.float32)
    forward, size = model.strip_samples(fields, xy, 0.2)
    back, rev_size = model.strip_samples(fields, xy[:, ::-1], 0.2)
    np.testing.assert_allclose(forward, back[:, ::-1, ::-1], atol=2e-5)
    np.testing.assert_array_equal(size, rev_size)
    np.testing.assert_allclose(forward[0, [2, 14], 1, :2], xy[0])
    assert forward[1, 0, 0, 0] == 0
    np.testing.assert_allclose(forward[0, [0, 1, 15, 16], 1, 0], [0, 0.9, 23.1, 25.75], atol=1e-5)


def test_corner_and_junction_must_support_opposite_ends_with_no_path_across_courtyard():
    roof = Polygon(
        [(0, 0), (60, 0), (60, 30), (35, 30), (35, 60), (0, 60)],
        holes=[[(11, 11), (17, 11), (17, 16), (11, 16)]],
    )
    priors = [dict(kind="hip", points=[[35, 30], [25, 18]])]
    xy = np.array([[[35.0, 30], [25, 18]], [[35.0, 30], [5, 48]]])
    ranked = model.rank(xy, np.array([[0.95, 0.02], [0.93, 0.01]]), roof, 0.2, priors)
    assert ranked[0]["supportM"] == 0
    assert ranked[1]["supportM"] > 2
    heat = np.zeros((128, 128), np.float32)
    offered, _ = model.possible(heat, roof, np.zeros(2), 1.0, 0.2, [], [], [])
    assert len(offered) and all(roof.buffer(0.035 / 0.2).covers(LineString(p)) for p in offered)


def test_supported_automatic_line_and_review_budget_do_not_duplicate_it():
    config = dict(keep=0.19, add=0.955, supportM=0.8, review=0.91, priorBonus=0, ridgeFloor=0.96)

    def fold(a, b, s, gap):
        return dict(kind="valley", points=[a, b], score=s, supportM=gap, family=8)

    supported = fold([0, 0], [5, 6], 0.97, 0.3)
    offset = fold([0, 0], [5.1, 6.1], 0.96, 0.4)
    unanchored = fold([14, 8], [19, 14], 0.98, 3.0)
    weak = fold([25, 0], [28, 5], 0.92, 0.4)
    lines, hints = model.drawing(
        [], [], [unanchored, supported, offset, weak], 1, config, review=True
    )
    assert lines == [supported]
    assert len(hints) == 2 and all(h["reviewOnly"] for h in hints)
    assert [h["points"] for h in hints] == [unanchored["points"], weak["points"]]
