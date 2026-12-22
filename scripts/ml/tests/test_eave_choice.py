"""Exercise every pictured case from the frozen benchmark, including known failures."""

from copy import deepcopy

import numpy as np
import pytest
from PIL import Image
from scripts.ml import roof_eave_choice as model
from scripts.ml import roof_eave_registration as photo
from scripts.ml.training import check_eave_choice as replay
from scripts.ml.training import train_eave_choice as fit
from shapely.geometry import box

LOCK = replay.read(replay.OUT / "lock.json")
GALLERY = replay.read(replay.OUT / "portable.json")


@pytest.mark.parametrize("case", GALLERY, ids=lambda c: c["key"])
def test_actual_decisions(case):
    row = case["input"]
    name = case["set"]
    uid = row["id"]
    triple = replay.predict(row)
    expected = LOCK["decisions"][name][uid]
    assert replay.archive.decisions({name: {uid: triple}})[name][uid] == expected
    _, before, after = triple
    if before["proposal"]:
        assert before == after
    elif after["proposal"]:
        assert after["proposal"]["reviewOnly"]
        graph = dict(roofForm={"family": "mixed"}, source="aerial", lines=[])
        untouched = deepcopy(graph)
        assert (
            model.review(
                graph,
                replay.previous.image(row),
                replay.previous.footprint(row["eave"]),
                row["metresPerPixel"],
            )
            == after["proposal"]
        )
        assert graph == untouched
    if case["group"] == "False cuts":
        assert before == after and case["after"] == "intact cut"


def test_distinct_photos_locate_displaced_eaves_without_changing_score():
    case = next(c for c in GALLERY if c["key"] == "07618F63")
    uid = case["roof"]
    fixed = LOCK["alignment"][uid]
    folder = replay.previous.OUT / "photos"
    photos = [
        replay.previous.image(
            dict(id=uid, image=dict(path=str(folder / (uid + suffix)), sha256=sha))
        )
        for suffix, sha in zip((".png", "-paired.png"), fixed["photos"], strict=True)
    ]
    upper = replay.previous.footprint(case["afterShape"])
    g = case["input"]["metresPerPixel"]
    aligned = photo.paired(upper, photos, g)
    assert aligned["reviewOnly"]
    assert np.linalg.norm(aligned["shift"]) * g == pytest.approx(1.30, abs=0.01)
    assert aligned["shift"] == pytest.approx(fixed["display"]["shift"])
    assert replay.previous.footprint(aligned).area == pytest.approx(upper.area)
    assert upper.equals_exact(replay.previous.footprint(fixed["original"]), 1e-8)
    with pytest.raises(ValueError, match="distinct"):
        photo.paired(upper, [photos[0], photos[0].copy()], g)
    assert photo.paired(upper, [photos[0], Image.new("RGB", photos[0].size)], g) is None


def test_disagreement_is_not_an_offset(monkeypatch):
    shifts = iter(([3, 4], [3, 10]))
    monkeypatch.setattr(photo, "fit", lambda *_: dict(shift=next(shifts)))
    assert (
        photo.paired(
            box(0, 0, 10, 10), [Image.new("RGB", (10, 10), c) for c in ("grey", "white")], 0.125
        )
        is None
    )


@pytest.mark.parametrize(
    "props",
    [
        dict(checked=True),
        dict(geometry_reviewed=True),
        dict(humanEdited=True),
        dict(roofForm=dict(family="low-slope")),
        dict(lines=[dict(source="manual")]),
    ],
)
def test_untouched(props):
    graph = {"source": "aerial", "roofForm": dict(family="pitched"), "lines": [], **props}
    assert model.review(graph, None, box(16, 16, 136, 80), 0.125) is None


def test_thin_band_cannot_cut_even_with_high_scores():
    lower = model.strips.polygon(box(0, 0, 0.5, 10))
    p = dict(upper=model.strips.polygon(box(0.5, 0, 10, 10)), lower=lower, depthM=0.5)
    assert model.approval(np.ones(125), 1, 1, p, 1, p) is None


def test_no_evaluation_targets_in_fit():
    for tag in ("test", "local", "fresh", "cities", "audit"):
        with pytest.raises(ValueError, match="unavailable"):
            fit.development(tag)


def test_local_inward_edits_do_not_reward_removing_real_roof():
    r = dict(
        id="example",
        image={"sha256": "a"},
        metresPerPixel=1,
        eave=model.strips.polygon(box(0, 0, 10, 10)),
    )
    z = dict(
        id="example",
        photo="a",
        status="confirmed",
        group="edited",
        **model.strips.polygon(box(1, 0, 10, 10)),
    )

    def grade(x):
        p = (
            dict(
                upper=model.strips.polygon(box(x, 0, 10, 10)),
                lower=model.strips.polygon(box(0, 0, x, 10)),
                reviewOnly=True,
            )
            if x
            else None
        )
        return replay.local_grade(r, z, dict(proposal=p, reason="", candidates=1))

    assert grade(0)["role"] == "separate"
    assert grade(1)["outcome"] == "improved"
    assert grade(1.1)["outcome"] == "upper loss"
    z["photo"] = "another"
    with pytest.raises(ValueError, match="Unbound"):
        grade(0)


def test_review_gate_holds_inherited_harm_and_new_uncertain_splits():
    def outcome(label):
        return {"outcome": label}

    good = outcome("improved")
    idle = outcome("unchanged")
    bad = outcome("intact cut")
    cases = {
        "1": (idle, bad, bad),
        "2": (idle, idle, outcome("uncertain")),
        "3": (idle, good, idle),
    }
    assert replay.blockers({"sample": cases}) == {
        "1": "intact cut",
        "2": "uncertain",
        "3": "lost improvement",
    }
