"""Positive, negative and tampering checks for the shadow replay on real and synthetic inputs."""

from copy import deepcopy

import pytest
from scripts.ml.training import backtest_shadow_eaves as gate
from shapely.geometry import box, mapping

FIXED = "ID_4C3F7143-7C37-47EA-9259-4989F062F4B0"


def test_replay_photographs():
    report = gate.replay_all(portable=True)
    assert not report["issues"]
    assert (report["archived"], report["fresh"]) == (4, 39)
    assert report["cases"] == {"intact": 6, "review": 4, "separate": 29}
    assert (
        sum(
            v["darkExtension"] and v["hips"] == 4 and v["policy"] == "separate"
            for v in report["stats"].values()
        )
        == 7
    )


def test_development_photos_cannot_be_scored_as_unseen():
    first = next(gate.stream(gate.OUT / "development" / "train.jsonl.gz"))
    with pytest.raises(ValueError, match="split contaminated"):
        gate.check_splits(gate.read(gate.OUT / "lock.json"), [first["input"]], [])


def test_no_op_loses_bellinzona(monkeypatch):
    lock, _, archived, prior = gate.load()
    assert FIXED in lock["portable"]
    row = next(r for r in archived if r["id"] == FIXED)
    row["image"]["path"] = str(gate.OUT / "photos" / (FIXED + ".png"))
    monkeypatch.setattr(gate.model, "apply", lambda b, *_: b)
    assert gate.replay(row, prior[FIXED]) == "lost an accepted separation"


def test_scores_can_vary_but_positions_and_ownership_cannot():
    expected = gate.read(gate.PRIOR / "proposals" / (FIXED + ".json"))["after"]
    result = deepcopy(expected)
    result["lines"][0]["score"] -= 0.0009
    assert gate.same_drawing(result, expected)
    result["lines"][0]["points"][0][0] += 0.00001
    assert not gate.same_drawing(result, expected)
    result = deepcopy(expected)
    result["shadowEave"]["reviewOnly"] = False
    assert not gate.same_drawing(result, expected)
    result = deepcopy(expected)
    result["shadowEave"]["hipSupport"][0][0] -= 0.02
    assert not gate.same_drawing(result, expected)


def example():
    row = dict(
        id="test",
        image=dict(sha256="abc"),
        metresPerPixel=1.0,
        eave=dict(ring=list(box(0, 0, 15, 8).exterior.coords), holes=[]),
    )
    label = dict(
        id="test",
        photo="abc",
        g=1.0,
        usage="evaluation-only",
        policy="separate",
        levels=[dict(outline=mapping(box(0, 0, 10, 8)))],
    )
    return row, label


def test_better_average_does_not_excuse_losing_a_real_roof_corner():
    row, label = example()
    stats, issue = gate.grade(row, label, dict(ring=list(box(0, 0, 9.5, 8).exterior.coords)))
    assert stats["after"]["iou"] > stats["before"]["iou"]
    assert issue == "cut into the upper roof"
    assert not gate.grade(row, label, dict(ring=list(box(0, 0, 10, 8).exterior.coords)))[1]


@pytest.mark.parametrize("role", ["intact", "review"])
def test_uncertain_and_intact_roofs_cannot_be_silently_cut(role):
    row, label = example()
    label["policy"] = role
    assert gate.grade(row, label, dict(ring=list(box(0, 0, 10, 8).exterior.coords)))[1]


def test_changed_image_or_reference_cannot_pass(tmp_path):
    row, label = example()
    with pytest.raises(ValueError, match="Wrong reference"):
        gate.grade(row, dict(label, photo="different"), None)
    p = tmp_path / "photo.png"
    p.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Image mismatch"):
        gate.image(dict(id="x", image=dict(sha256="abc", path=str(p))))
