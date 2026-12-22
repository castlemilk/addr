import numpy as np
from scripts.ml import vicmap_long_folds as model
from scripts.ml.training import train_vicmap_long_folds as fit
from shapely.geometry import LineString


def test_collinear_fragments_join_through_a_gap_without_merging_a_second_crest():
    raw = np.array(
        [
            [[0.0, 0.0], [3.0, 0.0]],
            [[8.0, 0.0], [5.0, 0.0]],
            [[5.0, 1.6], [9.0, 1.6]],
            [[4.0, -4.0], [4.0, 7.0]],
        ]
    )
    joined = model.join_fragments(raw, 1.0)
    assert len(joined) == 1
    assert LineString(joined[0]).equals(LineString([(0.0, 0.0), (8.0, 0.0)]))


def test_one_supported_new_line_can_displace_a_crossing_inherited_line():
    prior = [
        dict(kind="valley", points=[[4.0, 0.0], [4.0, 7.0]]),
        dict(kind="hip", points=[[10.0, 4.0], [15.0, 8.0]]),
    ]
    paths = np.array(
        [q["points"] for q in prior] + [[[0.0, 4.0], [10.0, 4.0]], [[2.0, 4.1], [8.0, 4.1]]]
    )
    score = np.array(
        [
            [0.50, 0.05, 0.05, 0.40],
            [0.04, 0.01, 0.94, 0.01],
            [0.01, 0.98, 0.005, 0.005],
            [0.1, 0.87, 0.01, 0.02],
        ]
    )
    policy = dict(priorBonus=0.1, retain=0.1, minNew=[0.2, 0.2, 0.2], limit=8)
    out = model.decode(prior, paths, score, np.ones(4), 1.0, policy, "image-supported folds")
    assert {q["kind"] for q in out} == {"hip", "ridge"}
    assert [q["points"] for q in out if q["kind"] == "ridge"] == [paths[2].tolist()]
    assert (
        model.decode([], paths[2:], score[2:], np.ones(2), 1.0, policy, "single continuous surface")
        == []
    )


def test_extent_targets_reward_full_lines_and_leave_unknown_local_areas_unlabelled(tmp_path):
    truth = np.array([[[0.0, 0.0], [10.0, 0.0]], [[2.0, 4.0], [8.0, 4.0]]])
    paths = np.array([truth[0], [[0.0, 0.0], [6.0, 0.0]], [[0.0, 2.0], [10.0, 2.0]], truth[1]])
    matches, quality, typed = fit.agreement(paths, truth, 1.0)
    assert matches.tolist() == [0, 0, -1, 1] and quality[1] < quality[0]
    source = tmp_path / "fit" / "roof.npz"
    source.parent.mkdir()
    np.savez(
        source, x=np.arange(4)[:, None], mark=matches, quality=quality, typed=typed, kinds=[1, 0]
    )
    (x, y, _), (ex, _, _), _ = fit.samples([source], True)
    assert (
        set(x.ravel()) == {0, 1, 3}
        and set(ex.ravel()) == {0, 1}
        and y[x.ravel() == 3].tolist() == [0]
    )


def test_a_brief_higher_scoring_fragment_keeps_the_continuous_crest():
    from scripts.ml import vicmap_optical_repairs as optics

    prior = [
        dict(kind="ridge", points=[[0, 5], [12, 5]]),
        dict(kind="hip", points=[[12, 5], [16, 9]]),
    ]
    paths = np.asarray([a["points"] for a in prior] + [[[4, 5.1], [9, 5.1]], [[2, 1], [3, 3]]])
    probs = np.array(
        [
            [0.6, 0.35, 0.04, 0.01],
            [0.1, 0.04, 0.8, 0.06],
            [0.02, 0.96, 0.01, 0.01],
            [0.78, 0.12, 0.07, 0.03],
        ]
    )
    p = dict(admit=0.39, margin=0.10, free=0.79, limit=3)
    result = optics.repair(prior, paths, probs, np.ones(4), 1, p, "pitched")
    assert sorted(result, key=lambda line: line["kind"]) == sorted(
        prior, key=lambda line: line["kind"]
    )
    assert optics.repair([], paths, probs, np.ones(4), 1, p, "single continuous surface") == []


def test_a_signed_strip_follows_the_visible_seam_and_excludes_panel_interiors():
    from PIL import Image
    from scripts.ml import vicmap_optical_repairs as optics
    from shapely.geometry import box

    pixels = np.full((105, 140), 155, np.uint8)
    pixels[52:, :] = 103
    pixels[49:52, 62:68] = 145
    roof = box(5, 5, 135, 100)
    panel = box(100, 44, 126, 62)
    raw = optics.strip_candidates(
        Image.fromarray(pixels), roof, 0.1, [{"ring": list(panel.exterior.coords)}]
    )
    assert len(raw) > 0
    assert all(not LineString(a).intersects(panel.buffer(-1)) for a in raw)
    assert any(
        abs(p[0, 1] - 52) < 8 and abs(p[1, 1] - 52) < 8 and abs(p[0, 0] - p[1, 0]) > 45 for p in raw
    )
    assert not len(optics.strip_candidates(Image.new("L", (140, 105), 130), roof, 0.1, []))


def test_graph_evidence_distinguishes_duplicates_from_two_arms_that_meet():
    from scripts.ml import vicmap_graph_choice as graph

    def line(a, b):
        return dict(kind="ridge", points=[a, b])

    a = line([1, 3], [9, 3])
    duplicate = line([1, 3.15], [9, 3.15])
    joint = line([9, 3], [12, 6])
    x = graph.descriptors({"swiss": [a, duplicate], "bounded": [a, joint], "wide": []}, 1)
    assert x[4] > 0 and x[10] == 0 and x[9] > 0
    card = dict(
        left=[1, -1, -1],
        right=[2, -1, -1],
        feature=[4, -2, -2],
        threshold=[0.25, -2, -2],
        advantages=[[0, 0, 0], [1, 0, 0], [0, 1, 0]],
    )
    assert graph.choose(card, x) == "bounded"


def test_independent_photo_checks_report_the_direction_of_a_known_offset():
    import cv2
    from scripts.ml.training.check_vicmap_fold_registration import measure

    rng = np.random.default_rng(874)
    ref = np.full((180, 220), 154, np.uint8)
    for _ in range(160):
        x, y = rng.integers([18, 18], [197, 154])
        w, h = rng.integers(2, 12, 2)
        cv2.rectangle(
            ref, (int(x), int(y)), (int(x + w), int(y + h)), int(rng.integers(30, 230)), -1
        )
    delta = np.array([6, -8])
    target = cv2.warpAffine(ref, np.float32([[1, 0, 6], [0, 1, -8]]), (220, 180))
    r = measure(ref, target, [[12, 12], [207, 12], [207, 167], [12, 167]], [], 0.12)
    assert r["twoChecksAgree"] and np.allclose(r["featureOffsetMetres"], delta * 0.12, atol=0.08)
    assert r["offsetM"] > 1.15
