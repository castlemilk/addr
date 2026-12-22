"""Regression checks for the local review-only corner and wing experiment."""

from collections import Counter

import numpy as np
import pytest
from scripts.ml.roof_missing_wings import design, predict, proposals, select
from scripts.ml.training.redraw_uncertain_roofs import OUT, REPORT, digest, read
from scripts.ml.training.train_missing_wings import validate_split
from shapely.geometry import Polygon, box


def test_additions_are_outside_and_preserve_real_voids():
    im = np.zeros((140, 140, 3), np.uint8)
    p = Polygon([(15, 20), (125, 20), (125, 95), (95, 95), (95, 120), (15, 120)])
    full = box(15, 20, 125, 120)
    for roof in [p, p.reverse()]:
        options = proposals(im, roof, 0.125)
        assert any(q.kind == "corner" and Polygon(q.ring).equals(full) for q in options)
        for q in options:
            assert Polygon(q.ring).is_valid
            assert roof.union(Polygon(q.points)).equals(Polygon(q.ring))
    courtyard = Polygon(p.exterior, [box(35, 35, 56, 66).exterior])
    assert proposals(im, courtyard, 0.125) == []
    assert proposals(im, Polygon(), 0.125) == []
    assert select([], [], [0.7, 0.8]) is None
    assert select([0.7, 0.7], [1, 2], [0.7, 0.8]) is None
    assert select([0.85, 0.98], [1, 2], [0.7, 0.8]) == 1


def test_rgb_returns_retrieve_a_real_projection():
    im = np.zeros((140, 140, 3), np.uint8)
    im[50:120, 15:125] = 150
    im[23:50, 35:85] = 150
    roof = box(15, 50, 125, 120)
    expected = box(35, 23, 85, 50)
    assert not proposals(np.zeros_like(im), roof, 0.125)
    weights = dict(np.load(REPORT / "completion.npz"))
    options, scores, chosen = predict(im, roof, 0.125, weights)
    assert any(
        q.kind == "wing" and Polygon(q.points).symmetric_difference(expected).area < 100
        for q in options
    )
    assert design(im, 0.125, options).shape[1] == read(REPORT / "model.json")["features"]
    assert len(scores) == len(options)
    assert all(0 <= v <= 1 for v in scores)
    if chosen is not None:
        assert scores[chosen] > weights["floors"][1]


def test_every_uncertain_outline_is_accounted_for_and_offline():
    review = read(REPORT / "redraws.json")
    assert review["source"] == digest(OUT / "current.json")
    assert review["traces"] == digest(REPORT / "traces.txt")
    rows = read(OUT / "current.json")["cases"]
    original = {
        (r["id"], i): a
        for r in rows
        for i, a in enumerate(r["annotations"])
        if any(e["confidence"] == "low" for e in a["edges"])
    }
    assert len(original) == len(review["cases"]) == 209
    assert set(original) == {(r["id"], r["index"]) for r in review["cases"]}
    assert {r["n"] for r in review["cases"] if r["retained"]} == {250, 269, 289, 309}
    for r in review["cases"]:
        assert r["reviewOnly"] and not (r["humanReviewed"] or r["trainingEligible"])
        start = original[r["id"], r["index"]]
        proposal = r["drawn"]
        assert Polygon(proposal["ring"]).is_valid
        assert len(proposal["ring"]) == len(proposal["edges"])
        assert (proposal["ring"] == start["ring"]) == r["retained"]
        xy = np.asarray(proposal["ring"]) + r["offset"]
        assert (xy >= 0).all() and (xy <= r["size"]).all()


def test_disjoint_rosters_and_replay():
    train, valid, repeat = [
        read(REPORT / (k + "-roofs.json")) for k in ["train", "validation", "repeat"]
    ]
    cal = validate_split(valid)
    assert cal.any() and not cal.all()
    with pytest.raises(ValueError, match="Shared validation roof"):
        validate_split([dict(id="X", tile=str(i), photo=str(i)) for i in (0, 1)])
    for field in ("id", "tile", "photo"):
        seen = set()
        for part in (train, valid, repeat):
            values = {r[field] for r in part}
            assert not seen & values
            seen.update(values)
    local = read(REPORT / "local.json")
    assert not {r["id"] for r in local} & {r["id"] for r in train}
    assert not {r["photo"] for r in read(REPORT / "redraws.json")["cases"]} & {
        r["photo"] for r in train
    }
    assert len({r["id"] for r in local}) == 190
    assert Counter(r["scope"] for r in local) == {"edited": 56, "accepted": 134}
    assert not any(r["changed"] for r in local if r["scope"] == "accepted")
    assert read(REPORT / "model.json")["sha256"] == digest(REPORT / "completion.npz")
    measured = read(REPORT / "results.json")["local"]
    assert measured["edited"]["before"]["iou"] == pytest.approx(0.8503041873)
    for group, metrics in measured.items():
        rows = [r for r in local if r["scope"] == group]
        for stage in ("before", "after"):
            assert np.mean([r[stage]["iou"] for r in rows]) == pytest.approx(metrics[stage]["iou"])
        assert sum(r["changed"] for r in rows) == metrics["changed"]
    assert all(z["diagnosticOnly"] for z in read(REPORT / "skipped.json"))
