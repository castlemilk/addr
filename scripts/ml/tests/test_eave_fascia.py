"""Regression checks for the frozen two-ended trial and its camera fallback."""

from pathlib import Path

import numpy as np
import pytest
from scripts.ml import roof_eave_fascia as model
from scripts.ml.training import anchor_eave_fascia as anchor
from scripts.ml.training import gate_eave_fascia as gate
from scripts.ml.training import register_eave_fascia as register
from scripts.ml.training import train_eave_fascia as train
from scripts.ml.training.collect_eave_shadow_join import digest, read

DOC = Path(__file__).resolve().parents[3] / "docs/roof-model-loops/eave-fascia"


def test_one_end_is_not_enough():
    assert not model.vote(np.array([0.99, 0.49]), 0.70)
    assert model.vote(np.array([0.89, 0.84]), 0.81)
    assert not model.vote(np.array([np.nan, 0.98]), 0.75)


def test_clipped_corner_falls_back_even_with_good_strip():
    r = next(x["input"] for x in read(DOC / "local.json") if x["decision"]["action"] == "hold")
    assert (
        model.predict(r, np.zeros((80, 80, 3), np.uint8), {}, 0.5)["reason"] == "clipped corner"
    )
    assert model.predict(r, None, {}, 0.5)["action"] == "hold"
    assert model.oriented(dict(r, after=r["before"])) is None
    assert model.oriented(dict(r, before=r["after"], after=r["before"])) is None


def test_changed_winding_and_offset():
    r = next(x["input"] for x in read(DOC / "local.json") if x["decision"]["action"] == "hold")
    a, b, n = model.oriented(r)
    np.testing.assert_allclose(
        (a - b) * r["g"], np.tile(n * r["evidence"]["delta"], (2, 1)), atol=1e-6
    )
    alt = model.oriented(dict(r, after=r["after"][::-1], before=r["before"][::-1]))
    for p, q in zip(alt, (a, b, n), strict=True):
        np.testing.assert_allclose(p, q)


def test_vote_survives_reload_and_rejects_changed_weights(tmp_path, monkeypatch):
    for mod, file in [(train, "WEIGHTS"), (anchor, "MODEL")]:
        w, t = mod.load()
        assert w and 0 < t < 1
        path = tmp_path / "refused"
        path.write_bytes(b"changed")
        with monkeypatch.context() as m:
            m.setattr(mod, file, path)
            with pytest.raises(ValueError):
                mod.load()


def test_guard_retains_old_geometry_when_alignment_is_weak():
    x = {"input": {"code": "x", "after": [2], "before": [1]}}
    for quality, ok in [
        ([0.1, 0.2], True),
        ([0.03, 0.2], False),
        ([0.5, 0.6], False),
        ([0.2, 0.86], False),
    ]:
        r = dict(
            code="x", draw=True, review=False, ring=[2], vote=dict(action="draw", quality=quality)
        )
        out = gate.final(r, x)
        assert out["ring"] == ([2] if ok else [1])
        assert out["action"] == ("draw" if ok else "review")


def test_registration_keeps_source_coordinates():
    rng = np.random.default_rng(4)
    a = rng.integers(0, 255, size=(150, 150, 3), dtype=np.uint8)
    b = np.roll(a, (6, -4), axis=(0, 1))
    ring = [[45, 45], [106, 45], [106, 102], [45, 102]]
    fit = register.match(a, b, ring, 0.1)
    assert fit["px"] == [-4, 6] and fit["status"] == "offset"
    assert register.match(a, a, ring, 0.1)["status"] == "close"
    assert register.match(a * 0, b * 0, ring, 0.1)["status"] == "flat"
    assert (
        register.match(a, b, [[0, 0], [10, 0], [100, 90], [40, 40]], 0.1)["status"] == "clipped"
    )


def test_untouched_local_replay_and_drafts_are_distinct():
    results = read(DOC / "results.json")["metrics"]
    edits = results["local-edited"]
    controls = results["local-accepted"]
    assert edits["strict"] == edits["after"] and edits["after"]["misses"] == 47
    assert controls["after"]["n"] == 134 and controls["after"]["iou"] == 1
    submitted = read(DOC / "review.json")["cases"]
    assert set(edits["review"]) == {submitted[k]["code"] for k in ["312", "310"]}
    assert "ring" not in submitted["221"]
    assert read(DOC / "review-scores.json")["summary"]["edited"]["steps"]["misses"] == 45
    assert results["replay-intact"]["after"]["falseCut"] == 0
    assert results["extended-intact"]["after"]["falseCut"] == 1
    for n in ("92984472", "E353C78E"):
        assert any(n in x for x in results["replay-intact"]["gained"])
    assert digest(DOC / "final-lock.json") == read(DOC / "results.json")["lock"]
