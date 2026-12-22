from copy import deepcopy

import numpy as np
from PIL import Image
from scripts.ml import ridge_stop_choice as model
from shapely.geometry import Polygon


def scene():
    im = Image.new("RGB", (160, 200), "gray")
    # A skewed seed on a rectangular gable, with an independently observed
    # crest at the opposite end. Geometry in pixels, scale in ground metres.
    outline = Polygon([(30, 25), (130, 25), (130, 171), (30, 171)])
    frame = model.parent.Frame(im, outline, 0.1)
    line = dict(kind="ridge", points=[[80, 25], [82, 155]])
    return frame, line


def test_first_eave_and_wing_direction_recover_the_full_gable_with_reversed_input():
    frame, line = scene()
    for seed, end in ((line, 1), (dict(line, points=line["points"][::-1]), 0)):
        z = model.evidence(frame, [seed], 0, end, [model.parent.geom.base.path(seed) * 0.1])
        wall = z.points[z.kinds == model.STRUCTURAL_EAVE]
        assert len(wall) == 1
        np.testing.assert_allclose(wall[0], [8, 17.1], atol=0.015)
        assert np.all(z.station[1:] > z.station[0]) and np.isfinite(z.features).all()
        assert z.eave[z.kinds == model.STRUCTURAL_EAVE]


def test_next_connected_roof_edge_stops_at_a_courtyard():
    frame = model.parent.Frame(
        Image.new("RGB", (180, 100), "gray"),
        Polygon(
            [(5, 5), (175, 5), (175, 95), (5, 95)],
            holes=[[(90, 32), (118, 32), (118, 66), (90, 66)]],
        ),
        0.1,
    )
    line = dict(kind="ridge", points=[[8, 48], [75, 48]])
    z = model.evidence(frame, [line], 0, 1, [model.parent.geom.base.path(line) * 0.1])
    assert z is not None and z.points[:, 0].max() <= 9.01


def test_existing_verified_cut_and_photographed_end_are_retained():
    _, line = scene()
    ln = dict(
        line,
        inferredEnds=[dict(end=0, basis="photographed")],
        crestTerminalReview=dict(
            ends=[
                dict(end=1, previous=[82, 169], selected=[82, 155], fixedByUpstreamEvidence=False)
            ]
        ),
    )
    assert model.locked_ends([ln], 0, [], {0: 0}) == [True, True]


def test_opposite_end_and_the_original_drawings_survive_a_move():
    frame, line = scene()
    z = model.evidence(frame, [line], 0, 1, [model.parent.geom.base.path(line) * 0.1])
    x = np.where(z.kinds == model.STRUCTURAL_EAVE, 0.99, 0.01)
    s = dict(rank=x, reach=x, path=x, risk=1 - x, axis=x, beyond=x)
    rule = [dict(stop=0.5, risk=0.3, axis=0.3, path=0.3, gain=0.2)] * 3
    original = deepcopy(line)
    out, changed = model.render([line], 0.1, [(0, 1, z, s)], rule)
    assert len(changed) == 1 and out[0]["points"][0] == line["points"][0] and line == original
    assert np.allclose(out[0]["points"][1], [80, 171])
    s["risk"][:] = 0.95
    assert model.render([line], 0.1, [(0, 1, z, s)], rule) == ([line], [])


def test_guard_keeps_one_completed_parallel_and_accepts_a_different_crest():
    lines = [
        dict(kind="ridge", points=[[1, 5], [6, 5]]),
        dict(kind="ridge", points=[[2, 5], [9, 5]]),
    ]
    assert model.double_trace(lines, 0, np.array([[6.0, 5.0], [9.0, 5.0]]), np.array([9.0, 5.0]), 1)
    assert not model.double_trace(
        lines, 0, np.array([[6.0, 6.0], [9.0, 6.0]]), np.array([9.0, 6.0]), 1
    )


def test_a_short_fragment_at_the_far_eave_does_not_veto_the_missing_span():
    lines = [
        dict(kind="ridge", points=[[1, 5], [6, 5]]),
        dict(kind="ridge", points=[[8.5, 5], [9, 5]]),
    ]
    assert not model.double_trace(
        lines, 0, np.array([[6.0, 5.0], [9.0, 5.0]]), np.array([9.0, 5.0]), 1
    )


def test_full_roof_gable_evidence_can_overrule_a_spurious_local_stop_in_either_direction():
    from scripts.ml import ridge_gable_stop as wing

    frame, line = scene()
    for seed, end in ((line, 1), (dict(line, points=line["points"][::-1]), 0)):
        z = model.evidence(frame, [seed], 0, end, [model.parent.geom.base.path(seed) * frame.g])
        h = wing.hypothesis(frame, [seed], 0, end, z)
        assert h is not None
        j, x = h
        assert z.kinds[j] == model.STRUCTURAL_EAVE and np.isfinite(x).all()
        assert x[2] > 0.98 and 0 < x[4] < 0.4
        high = np.full(len(z.points), 0.05)
        high[0] = 0.99
        s = dict(
            rank=high,
            reach=high,
            path=np.full_like(high, 0.8),
            axis=high,
            risk=1 - high,
            beyond=high,
        )
        local = [dict(stop=0.95, risk=0.1, axis=0.8, path=0.6, gain=0.2)] * 3
        rule = dict(gable=1.05, axis=0.6, prior=0.6, path=0.4, reach=1.0, veto=0.2)
        idx, val = wing.decide(z, s, local, j, [0.8, 0.8, 0.8, 5.0, 0.22], rule)
        assert idx == j and val[j] > val[0]
        assert model.selected(z, s, local)[0] == 0
        assert wing.decide(z, s, local, j, [0.04, 0.8, 0.0, 5.0, 0.22], rule)[0] == 0


def test_corroboration_can_support_the_eave_without_displacing_an_existing_junction():
    from scripts.ml import ridge_gable_stop as wing

    frame, line = scene()
    z = model.evidence(frame, [line], 0, 1, [model.parent.geom.base.path(line) * frame.g])
    j, _ = wing.hypothesis(frame, [line], 0, 1, z)
    good = np.full(len(z.points), 0.85)
    s = dict(
        rank=good.copy(),
        risk=np.full_like(good, 0.1),
        path=good,
        axis=good,
        reach=good,
        beyond=good,
    )
    s["rank"][0] = 0.98
    opts = wing.corroboration(z, s, j, [0.83, 0.79, 0.92, 4.0, 0.22])
    assert any(k == 0 and i == j for k, i, _ in opts)
    val = np.ones(len(good))
    ix, _, proof = wing.corroborated(0, val, opts, [0.60, 0.95, 0.95])
    assert ix == j and proof["evidence"] == "opposite-gable"
    assert wing.corroborated(1, val, opts, [0.60, 0.95, 0.95])[0] == 1
    assert wing.corroborated(0, val, opts, [1.1] * 3)[0] == 0


def test_a_parcel_edge_in_continuous_roofing_does_not_supply_a_photographic_end_wall():
    from scripts.ml import ridge_gable_stop as wing

    frame, line = scene()
    z = model.evidence(frame, [line], 0, 1, [model.parent.geom.base.path(line) * frame.g])
    x = wing.wall.features(frame, z)
    assert x[-9] < 0.01 and x[-1] > 0.97
    votes = [(0, 1, 0.80)]
    assert not wing.at_true_wall(votes, dict(visible=1.0, contrast=x[-9], physical=0.90))
    assert not wing.at_true_wall(votes, dict(visible=0.4, contrast=0.8, physical=0.90))
    assert wing.at_true_wall(votes, dict(visible=1.0, contrast=0.8, physical=0.70))[0][0:2] == (
        0,
        1,
    )


def test_fragment_vote_distinguishes_the_same_crest_from_an_offset_parallel():
    from scripts.ml import ridge_fragment_stop as frag

    frame, line = scene()
    z = model.evidence(frame, [line], 0, 1, [model.parent.geom.base.path(line) * frame.g])
    same = dict(kind="ridge", points=[[81, 118], [80.3, 168]])
    parallel = dict(kind="ridge", points=[[96, 118], [95.3, 168]])
    assert frag.observations(frame, [line, same], 0, z)
    assert not frag.observations(frame, [line, parallel], 0, z)


def test_a_high_overrun_vote_needs_a_visible_end_wall_and_both_roof_faces():
    from scripts.ml import ridge_gable_stop as wing

    frame, line = scene()
    z = model.evidence(frame, [line], 0, 1, [model.parent.geom.base.path(line) * frame.g])
    i = int(np.where(z.kinds == model.STRUCTURAL_EAVE)[0][0])
    s = dict(path=np.full(len(z.points), 0.55), risk=np.full(len(z.points), 0.68))
    rank = np.arange(len(z.points), dtype=float)
    r = [0.73, 0.8, 0.76, 5.0, 0.2]
    w = dict(physical=0.67, contrast=0.7, visible=1.0)
    assert wing.choose_final(z, s, i, rank, None, r, w, [], 1.0)[0] == i
    assert wing.choose_final(z, s, i, rank, None, r, dict(w, contrast=0.12), [], 1.0)[0] == 0
    assert wing.choose_final(z, s, i, rank, None, [0.9, 0.9, 0.1, 5.0, 0.2], w, [], 1.0)[0] == 0


def test_two_opposing_hips_close_the_crest_before_the_eave_and_one_branch_alone_does_not():
    from scripts.ml import ridge_hip_junction as hips

    frame, line = scene()
    seed = dict(line, points=[[80.0, 27.0], [80.0, 135.0]])
    folds = [
        seed,
        dict(kind="hip", points=[[79.5, 137.0], [46.0, 170.0]]),
        dict(kind="hip", points=[[111.0, 169.0], [80.5, 137.0]]),
    ]
    measured = hips.crossing(folds, 0, 1, 0.1)
    assert len(measured) == 1
    assert not hips.crossing(folds[:2], 0, 1, 0.1)
    z = model.evidence(frame, folds, 0, 1, [model.parent.geom.base.path(seed) * 0.1])
    i = int(np.where(z.kinds == model.parent.geom.End.EAVE)[0][0])
    v = np.zeros(len(z.points))
    assert hips.cap(z, {}, i, v, None, measured, 0.45)[0] == 0
    assert hips.cap(z, {}, i, v, None, [], 0.45)[0] == i


def test_competing_parallel_requires_substantial_shared_extent_and_evidence_for_one_axis():
    from scripts.ml import ridge_axis_owner as owner

    strong = 1
    weak = 0
    rival = [0.88, 0.40, 0.82, 0.87, 0.998, 0.10, 0.02, 0.85]
    scores = {
        weak: dict(score=0.22, rivals=[(strong, rival)]),
        strong: dict(score=0.88, rivals=[(weak, rival)]),
    }
    assert not owner.keep(scores, weak, 1.2, 8.0, 0.10)
    assert owner.keep(scores, strong, 1.2, 8.0, 0.10)
    # Two distinct, well-separated ridges can end at the same transverse eave.
    scores[weak]["rivals"][0][1][1] = 1.9
    assert owner.keep(scores, weak, 1.2, 8.0, 0.10)


def test_short_terminal_correction_preserves_the_existing_crest_direction():
    from scripts.ml import ridge_stop_bearing as bearing

    frame, line = scene()
    seed = dict(line, points=[[80, 25], [84.5, 168.5]])
    z = model.evidence(frame, [seed], 0, 1, [model.parent.geom.base.path(seed) * 0.1])
    i = int(np.where(z.kinds == model.STRUCTURAL_EAVE)[0][0])
    assert z.advance[i] < 0.5
    chosen = bearing.along_ray(z, i, 0.1, [0.5, 0.38])
    assert chosen != i and chosen != 0
    n = model.parent.geom.normal(z.outward)
    assert abs((z.points[chosen] - z.points[0]) @ n) < 0.065
