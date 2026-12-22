"""Portable source-photo checks for multi-step perimeter proposals."""

from copy import deepcopy

import pytest
from scripts.ml.training import check_eave_steps as replay
from scripts.ml.training.audit_eave_steps import mismatch
from scripts.ml.training.check_eave_steps import OUT, model, prior, read, verify
from shapely.geometry import Polygon, box

LOCAL = {
    c["roof"]: c["input"] for c in read(prior.prior.OUT / "portable.json") if c["set"] == "local"
}
REFS = prior.labels("local")
GUIDES = read(prior.OUT / "guides.json")
LOCK = read(OUT / "lock.json")
GRAPH = dict(source="aerial", roofForm=dict(family="mixed"))
CAMBRIDGE = "r1012-7-corner-232-p25740262"
SWINBURNE = "r1012-7-corner-163-pa340da45"
INSET = "r1012-7-corner-117-p93370f4f"
HITS = {
    INSET: 1,
    CAMBRIDGE: 3,
    SWINBURNE: 2,
    "r1012-7-corner-170-pfa2fce47": 2,
    "r1012-7-corner-123-pd19fc2e7": 1,
}


def test_inputs():
    assert len(LOCAL) == 56
    verify(OUT / "lock.json", replay.LOCK)
    verify(prior.OUT / "guides.json", prior.GUIDES)
    assert LOCK["local"]["accepted"]["changes"] == 0
    assert LOCK["photo"]["checked"]["unaltered"]["changes"] == 0


def review(uid, **overrides):
    r = LOCAL[uid]
    b = {**deepcopy(GRAPH), **overrides}
    initial = deepcopy(b)
    guide = prior.footprint(GUIDES[uid]) if GUIDES[uid] else None
    result = model.review(
        b, replay.image(r), prior.footprint(r["eave"]), r["metresPerPixel"], detector_outline=guide
    )
    assert initial == b
    return result


@pytest.mark.parametrize("uid", LOCAL)
def test_real_outlines(uid):
    draft = review(uid)
    if uid not in HITS:
        assert draft is None
        return
    assert draft and draft["reviewOnly"]
    data = dict(before=draft["prior"], after=draft["outline"], draft=draft)
    assert prior.signature(data) == LOCK["decisions"]["local"][uid]
    result = replay.measure(LOCAL[uid], data, REFS[uid])
    assert not result["falseCut"]
    a, b = result["before"], result["after"]
    assert b["hits"] - a["hits"] == HITS[uid]
    assert b["extras"] == a["extras"]
    assert b["iou"] > a["iou"]
    if uid == CAMBRIDGE:
        assert b["hits"] == 4 and not b["residual"]
    if uid == SWINBURNE:
        assert draft["inferredShoulder"] and b["residual"]


@pytest.mark.parametrize(
    "guard",
    [
        dict(checked=True),
        dict(humanEdited=True),
        dict(geometry_reviewed=True),
        dict(locked=True),
        dict(roofForm=dict(family="low-slope")),
        dict(lines=[{}]),
        dict(apexes=[{}]),
        dict(roofFaces=[{}]),
        dict(visibleSeams=[{}]),
    ],
)
def test_prior_decisions_and_folds_are_protected(guard):
    assert review(CAMBRIDGE, **guard) is None


def test_check_the_actual_inset_only_with_a_detector():
    # At the original depth this fails the step gate. Keeping the same
    # threshold at the final, shifted eave recovers the observed corner.
    for uid, expected in [(INSET, True), ("r1012-7-corner-122-pf1dd446e", False)]:
        row = LOCAL[uid]
        roof = prior.footprint(row["eave"])
        guide = prior.footprint(GUIDES[uid])
        photo = replay.image(row)
        candidates = []
        for side in model.sides(roof, row["metresPerPixel"]):
            trace = model.runs(side, guide)
            if len(trace) != 2:
                continue
            assert model.fit_side(photo, side, trace, None) is None
            fit = model.fit_side(photo, side, trace, None, detector_guided=True)
            if fit:
                assert min(fit.scores) >= 0.80
                candidates.append(fit)
        assert len(candidates) == int(expected)


def test_wrong_guide_and_missing_guide():
    r = LOCAL[CAMBRIDGE]
    seed = prior.footprint(r["eave"])
    im = replay.image(r)
    for guide in (None, Polygon(), box(10, 10, 70, 70)):
        assert model.review(GRAPH, im, seed, r["metresPerPixel"], detector_outline=guide) is None


def test_missed_marks_are_not_duplicated():
    shape = prior.footprint(REFS[CAMBRIDGE])
    assert mismatch(shape, shape, 0.12) == ([], [])
    assert len(mismatch(shape, box(0, 0, 260, 260), 0.12)[0]) == 4


def test_controlled_corner_dropout_uses_only_photograph_and_coarse_input():
    examples = [
        r
        for r in prior.stream(OUT / "inputs.jsonl.gz")
        if (OUT / "photos" / (r["id"] + ".png")).is_file()
    ]
    assert len(examples) == 3
    for r in examples:
        uid = r["id"]
        r["image"]["path"] = str(OUT / "photos" / (uid + ".png"))
        trial = replay.photo.predict_photo(r)
        assert trial["checked"]["control"] is None
        assert prior.signature(trial) == LOCK["decisions"]["blind"][uid]
