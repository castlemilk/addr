import json

import numpy as np
from scripts.ml import vicmap_fold_rescue as model
from scripts.ml.experiments.roof_benchmark.reviews import line_match_pairs
from scripts.ml.training import draw_vicmap_rescue_moves as draw
from scripts.ml.training import fit_vicmap_fold_rescue as fit
from scripts.ml.training import fit_vicmap_rescue_moves as trained
from scripts.ml.training import guard_vicmap_fold_endpoints as stops
from scripts.ml.training import preserve_vicmap_crest as crest
from scripts.ml.training import rank_vicmap_crest_pairs as pairs
from scripts.ml.training import vicmap_rescue_moves as bank


def line(kind, points):
    return dict(kind=kind, points=np.asarray(points, dtype=float).tolist(), score=0.85)


def test_vectorized_training_agreement_matches_the_registered_line_test():
    ref = np.array([[1.0, 2.0], [11.0, 2.0]])
    rng = np.random.default_rng(941)
    spans = np.tile(ref, (75, 1, 1)) + rng.uniform([-3.2, -0.8], [3.2, 0.8], size=(75, 2, 2))
    spans = np.vstack([spans, spans[:, ::-1], ref[None], np.array([[[1.0, 2.0], [5.0, 2.0]]])])
    expected = [bool(line_match_pairs([ref.tolist()], [p.tolist()])) for p in spans]
    assert fit.agreement(spans, ref)[0].tolist() == expected


def test_straight_join_rejects_a_bend_an_offset_parallel_and_a_missing_piece():
    crest = np.array([[0.0, 0.0], [13.0, 0.0]])
    pieces = np.array([[[2.0, 0.1], [7.0, 0.0]], [[7.0, 0.0], [12.0, -0.1]]])
    assert bank.continuous_run(crest, pieces, 1.0)
    assert bank.continuous_run(crest[::-1], pieces[::-1, ::-1], 1.0)
    assert not bank.continuous_run(
        crest, pieces + np.array([[[0.0, 0.0], [0.0, 0.0]], [[1.9, 0.0], [0.0, 0.0]]]), 1.0
    )
    assert not bank.continuous_run(
        crest, np.array([[[1.0, 0.0], [9.0, 0.0]], [[1.0, 0.7], [9.0, 0.7]]]), 1.0
    )
    assert not bank.continuous_run(
        crest, np.array([[[1.0, 0.0], [6.0, 0.0]], [[6.0, 0.0], [10.0, 1.5]]]), 1.0
    )


def test_join_atomically_preserves_the_branch_and_removes_duplicate_interiors():
    a = line("ridge", [[0.0, 0.0], [4.0, 0.0]])
    b = line("ridge", [[4.0, 0.0], [8.0, 0.0]])
    peer = line("valley", [[4.0, 0.0], [4.0, -4.0]])
    whole = line("ridge", [[0.0, 0.0], [9.0, 0.0]])
    move = dict(action="merge", replaces=[0, 1], slot=0, after=whole, support=0.8, value=0.9)
    doc = dict(
        base=[a, b, peer],
        routes=dict(roof=1.0, ridge=1.0, valley=1.0),
        prunable=[],
        choices=[move, move],
        g=1.0,
    )
    got, edits = draw.draw(doc, ("none", "clear", "none"))
    assert got == [whole, peer] and len(edits) == 1
    assert doc["base"] == [a, b, peer]
    assert model.keeps_junctions(
        np.array(a["points"]), np.array(whole["points"]), [np.array(peer["points"])], 1.0
    )
    off = line("ridge", [[0.0, 0.7], [9.0, 0.7]])
    assert (
        draw.draw(dict(doc, choices=[dict(move, after=off)]), ("none", "clear", "none"))[0]
        == doc["base"]
    )


def test_two_actual_bends_cannot_earn_two_matches_by_joining_their_marks():
    a = line("ridge", [[0.0, 0.0], [5.0, 0.0]])
    b = line("ridge", [[5.0, 0.0], [10.0, 2.0]])
    bad = dict(action="merge", replaces=[0, 1], slot=0, after=line("ridge", [[0, 0], [10, 2.0]]))
    result = trained.outcomes([a, b], [a, b], [bad], 1.0)[0]
    assert result[0] < 0 and result[2] < 0


def test_through_line_is_not_a_valid_replacement_for_an_established_t_stop():
    crest = np.array([[[0.0, 0.0], [9.0, 0.0]]])
    old = np.array([[4.0, 0.0], [7.0, 5.0]])
    traced_past = np.array([[2.8, -2.0], [7.0, 5.0]])
    assert stops.terminal_slip(old, traced_past, crest) > 2.0
    assert stops.terminal_slip(old, old[::-1], crest) < 1.0e-7
    branch = np.array([[[4.0, 0.0], [4.0, -2.0]]])
    assert stops.terminal_slip(old, traced_past, branch) == 0.0


def test_duplicate_cleanup_preserves_only_one_supported_crest_in_either_direction():
    base = [line("ridge", [[0, 0], [16, 0]]), line("ridge", [[16, 0.65], [0, 0.65]])]
    p = np.array([model.path(q) for q in base])
    same = crest.related(p, np.array([0, 0]), 1.0)
    edits = [
        dict(action="remove", slot=i, replaces=[i], before=[row], after=None)
        for i, row in enumerate(base)
    ]
    ev = np.array([0.44, 0.32]), same
    kept, accepted, protected = crest.select(base, edits, 1.0, ev, (0.72, 0.38, False))
    assert kept == [base[0]] and accepted == [edits[1]] and protected == [0]
    assert (
        crest.select(base, edits, 1.0, (np.array([0.01, 0.02]), same), (0.72, 0.38, False))[0] == []
    )
    assert crest.select(base, [edits[0]], 1.0, ev, (0.30, 0.23, False))[0] == [base[1]]


def test_pair_evidence_excludes_end_to_end_pieces_perpendiculars_and_distinct_folds():
    p = np.array(
        [
            [[0, 0], [12, 0]],
            [[0, 0.5], [12, 0.5]],
            [[12, 0], [20, 0]],
            [[0, 2], [12, 2]],
            [[6, -4], [6, 4]],
            [[12, 0], [0, 0]],
        ],
        dtype=float,
    )
    same = crest.related(p, np.array([0, 0, 0, 0, 0, 2]), 1)
    assert set(map(tuple, np.argwhere(same))) == {(0, 1), (1, 0)}


def test_parallel_choice_swaps_the_removed_slot_and_cannot_draw_both(monkeypatch):
    base = [line("ridge", [[0, 0], [16, 0]]), line("ridge", [[0, 0.65], [16, 0.65]])]
    r = dict(
        previous=base,
        revised=[base[0]],
        chip="native",
        g=1.0,
        retained=[dict(slot=0, line=base[0], probability=0.44)],
        edits=[dict(action="remove", slot=1, replaces=[1], before=[base[1]], after=None)],
    )
    a = dict(chip="native", base=json.dumps(base))
    monkeypatch.setattr(pairs, "card", lambda: "optical")
    monkeypatch.setattr(
        crest,
        "evidence",
        lambda _: (np.array([0.44, 0.32]), np.array([[False, True], [True, False]])),
    )
    monkeypatch.setattr(pairs, "features", lambda *args: np.array([[0.21], [0.68]]))
    monkeypatch.setattr(pairs, "ranking", lambda _x, _previous, optical: {"optical": optical})
    result = pairs.choose(r, {}, a)
    assert result["revised"] == [base[1]]
    assert result["retained"][0]["slot"] == 1
    assert result["edits"] == [
        dict(action="remove", slot=0, replaces=[0], before=[base[0]], after=None)
    ]
    assert r["revised"] == [base[0]]
