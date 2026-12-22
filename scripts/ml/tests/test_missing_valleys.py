"""New valleys may meet at a point. Rotating the image must preserve their two ends."""

import numpy as np
import pytest
from scripts.ml import missing_valley_field as field
from scripts.ml import missing_valleys as model
from shapely.geometry import LineString, Polygon


def test_oriented_endpoints_roundtrip():
    for tr, fy, fx in ((t, y, x) for t in (0, 1) for y in (0, 1) for x in (0, 1)):
        # The local head predicts divergence independently for the two arms at a junction.
        orig = np.zeros((1, field.BINS * 6 + 2, 48, 48), np.float32)
        orig[:, :] = np.linspace(-0.4, 0.5, orig.shape[1])[None, :, None, None]
        orig[:, :, 8, 13] += 0.3
        j, sign, det, m = field.basis(tr, fy, fx)
        h = orig[:, :-2].reshape(1, field.BINS, 6, 48, 48).copy()
        h[:, :, 2] *= sign[None, :, None, None]
        h[:, :, 3] *= det * sign[None, :, None, None]
        h[:, :, 5] *= det
        v = h[:, np.argsort(j)].reshape(1, -1, 48, 48)
        raw = np.concatenate([v, np.einsum("ij,bjhw->bihw", m, orig[:, -2:])], axis=1)
        if tr:
            raw = raw.swapaxes(-2, -1)
        raw = raw[:, :, :: -1 if fy else 1, :: -1 if fx else 1]
        np.testing.assert_allclose(field.undo(raw, (tr, fy, fx)), orig, rtol=0, atol=1e-7)


def test_junction_allows_two_valleys_and_forbids_overlapping_duplicates():
    ab = np.array([[[0.0, 0.0], [4.0, 4.0]]])
    options = [
        {"points": p}
        for p in [ab[0].tolist(), [[4, 4], [8, 1]], [[0.1, 0.2], [4.1, 4.2]], [[1, 4], [4, 1]]]
    ]
    assert model.pairwise(ab, np.array([q["points"] for q in options]), 1.0).tolist() == [
        [True, False, True, False]
    ]
    assert model.select(options, np.array([0.99, 0.92, 0.87, 0.80]), 1.0, 0.7) == [0, 1]


def test_options_stop_at_eave_and_do_not_bridge_courtyard():
    from PIL import Image

    roof = Polygon(
        [(1, 1), (85, 1), (85, 85), (1, 85)], holes=[[(34, 34), (52, 34), (52, 52), (34, 52)]]
    )
    im = Image.new("RGB", (100, 100))
    windows = list(field.windows(im, roof, 0.24))
    crops = np.stack([v[0] for v in windows])
    origins = np.stack([v[1] for v in windows])
    heads = np.zeros((len(crops), field.BINS, 6, 48, 48))
    p, _, _, _, _ = model.native_options(
        crops,
        origins,
        windows[0][2],
        heads,
        roof,
        0.24,
        {"apexes": [], "lines": []},
        [[[-0.4, 15], [19, 15]], [[8, 43], [79, 43]]],
    )
    assert all(roof.buffer(0.025 / 0.24).covers(LineString(q)) for q in p)
    assert any(np.allclose(q, [[1, 15], [19, 15]]) for q in p)
    assert not any(np.allclose(q, [[8, 43], [79, 43]]) for q in p)


def test_centre_can_emit_branch_with_no_existing_line():
    head = np.zeros((field.BINS, 6, 48, 48))
    head[2, 0, 20, 24] = 0.92
    got = field.proposals(head, np.full((96, 96), 255))
    assert len(got) == 1
    line, _, _ = got[0]
    assert np.linalg.norm(line[1] - line[0]) == pytest.approx(16.0)
    assert line.mean(0) == pytest.approx([48.5, 40.5])


def test_mirrored_dormer_arm_is_a_separate_branch():
    from scripts.ml import missing_valley_evidence as evidence

    roof = Polygon([(0, 0), (20, 0), (20, 20), (0, 20)])
    existing = [
        {"kind": "ridge", "points": [[10, 10], [10, 18]]},
        {"kind": "valley", "points": [[10, 10], [15, 15]]},
    ]
    opposite = [[10, 10], [5, 15]]
    graph = {"lines": existing, "roofFaces": [{"ring": list(roof.exterior.coords), "holes": []}]}
    proposals = evidence.extra(roof, 1, graph, [], [])
    assert any(
        q["source"] == "opposite wing" and np.allclose(q["points"], opposite) for q in proposals
    )
    graph["lines"] = [*existing, {"kind": "valley", "points": opposite}]
    assert evidence.extra(roof, 1, graph, [], []) == []


def test_crossing_legacy_segment_can_stop_at_a_ridge():
    from scripts.ml import missing_valley_evidence as evidence

    roof = Polygon([(0, 0), (20, 0), (20, 20), (0, 20)])
    graph = {"lines": [{"kind": "ridge", "points": [[10, 2], [10, 18]]}], "roofFaces": []}
    proposals = evidence.extra(roof, 1, graph, [], [[[3, 8], [14, 8]]])
    assert [q["points"] for q in proposals] == [[[3, 8], [10, 8]], [[10, 8], [14, 8]]]


def test_opposite_slopes_distinguish_a_valley_from_a_ridge_in_either_direction():
    grade = np.zeros((2, 48, 48), np.float32)
    grade[0, :, :24] = -0.6
    grade[0, :, 24:] = 0.6
    line = np.array([[[47.5, 25.5], [47.5, 61.5]]])
    image = np.full((96, 96, 4), 128, np.uint8)
    head = np.zeros((field.BINS, 6, 48, 48), np.float32)
    for endpoints in (line, line[:, ::-1]):
        valley = model.visual_samples(endpoints, head, grade, image)[0, 16]
        ridge = model.visual_samples(endpoints, head, -grade, image)[0, 16]
        assert valley > 1 and ridge < -1


def test_return_starts_inside_two_eaves_and_points_inward():
    from scripts.ml import valley_return_detector as returns

    roof = Polygon([(0, 0), (20, 0), (20, 10), (10, 10), (10, 20), (0, 20)])
    [(corner, direction, _)] = returns.corners(roof, 1)
    np.testing.assert_allclose(corner, [10, 10])
    np.testing.assert_allclose(direction, [-(2**-0.5), -(2**-0.5)])


def test_evidence_votes_count_distinct_sources_and_ignore_neighboring_seams():
    from scripts.ml import missing_valley_policy as p

    def line(source, y):
        return dict(source=source, points=[[2, y], [12, y]])

    options = [line("seam", 2), line("centre", 2.02), line("eave return", 2.10), line("optical", 3)]
    votes = p.corroboration(options, 1)
    np.testing.assert_array_equal(votes, [2, 2, 2, 1])
    rule = {"threshold": 0.6, "witnesses": 2, "power": 1.0}
    scores = p.score(options, np.zeros(4), np.zeros(4), np.ones(4), votes, {"return": rule})
    assert list(scores >= 0.5) == [False, False, True, False]


def test_measured_planes_draw_the_trough_and_reject_an_equally_sharp_ridge():
    from scripts.ml import measured_valley_branches as measured

    yy, xx = np.mgrid[:53, :53]
    cell = 0.5
    mask = np.zeros(xx.shape, np.uint8)
    mask[7:-7, 7:-7] = 1
    for kind in (1, -1):
        z = (0.12 * yy * cell + kind * 0.6 * abs(xx - 26) * cell).astype(np.float32)
        opts = measured.intersections(z, mask, cell)
        spans = [
            line
            for line, _ in opts
            if abs(line[:, 0] - 26).max() < 0.7 and np.ptp(line[:, 1]) * cell > 10
        ]
        assert bool(spans) == (kind == 1)


def test_height_patch_rejects_missing_or_coarse_elevation():
    from scripts.ml import measured_valley_branches as measured

    roof = Polygon([(9, 9), (9, 28), (28, 28), (28, 9)])
    heights = np.full((50, 50), np.nan, np.float32)
    assert measured.roof_patch(heights, roof, 0.5, np.zeros(2), 0.5) is None
    assert measured.roof_patch(np.ones((50, 50)), roof, 0.5, np.zeros(2), 10) is None


def test_surface_is_bound_to_scene_image_and_height_bytes(tmp_path):
    import hashlib
    import json

    from scripts.ml.scene_measured_valleys import read_surface

    assert read_surface(tmp_path, "this-photo") is None
    data = tmp_path / "roof-surface.npy"
    grid = np.arange(100, dtype=np.float32).reshape(10, 10)
    np.save(data, grid)
    ref = tmp_path / "roof-surface.json"
    spec = dict(
        source="survey flight",
        imageSha256="this-photo",
        heightSha256=hashlib.sha256(data.read_bytes()).hexdigest(),
        originImagePx=[4.0, 8.0],
        cellMetres=0.5,
    )
    ref.write_text(json.dumps(spec))
    val, origin, cell, _ = read_surface(tmp_path, "this-photo")
    np.testing.assert_array_equal(val, grid)
    np.testing.assert_array_equal(origin, [4.0, 8.0])
    assert cell == 0.5
    with pytest.raises(ValueError, match="aerial"):
        read_surface(tmp_path, "different-photo")
    np.save(data, grid + 1)
    with pytest.raises(ValueError, match="changed"):
        read_surface(tmp_path, "this-photo")
