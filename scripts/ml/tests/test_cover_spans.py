"""Check interrupted ground, real returns, protected drawings, splits and single-roof inference."""

import numpy as np
import pytest
from scripts.ml import roof_cover_spans as model
from scripts.ml import roof_span_search as search
from scripts.ml.training import freeze_cover_spans as run
from scripts.ml.training import score_cover_spans as judge
from scripts.ml.training import train_cover_spans as trainer
from shapely import Polygon


@pytest.fixture(scope="module")
def models():
    return model.load()


def sample(group, uid, kind):
    for j in run.jobs(group):
        src, _, _ = run.data.inputs(j)
        ix = [i for i, v in enumerate(src) if v["uid"][3:11] == uid]
        if ix:
            target = ix[0] if kind == "intact" else ix[-1]
            return next(row[1:] for i, row in enumerate(run.raw.inputs(j)) if i == target)
    raise KeyError(uid)


def test_channel_requires_sustained_low_ground():
    grid = np.zeros((176, 176), "f4")
    grid[:30] = 7
    grid[30:110] = 3
    part = np.array([[[20, 30], [20, 110], [100, 110], [100, 30]]])

    def is_gap():
        return search.gap(search.separation(search.supports(grid, part, 0.125))[0])

    assert not is_gap()
    grid[46:52] = 0.2
    assert not is_gap()
    grid[30:110] = np.linspace(3.4, 2.2, 80)[:, None]
    assert not is_gap()
    grid[31:78] = 0.45
    assert is_gap()


def test_garden_reproduction(models):
    p, rgb, args = sample(run.REPLAY, "DD972CD7", "intact")
    pixels = rgb.copy()
    before = model.propose(p, rgb, 0.125, models, mode="before", **args)
    assert model.footprint(before) and before.get("accepted")
    for mode in ("gap", "combined"):
        out = model.propose(p, rgb, 0.125, models, mode=mode, **args)
        assert not model.footprint(out)
        assert out["spanReview"]["reason"] == "interrupted span"
        assert out["spanReview"]["review"] and not out["spanReview"]["confirmed"]
    assert model.footprint(
        model.propose(p, rgb, 0.125, models, mode="spans", **args)
    ) == model.footprint(before)
    np.testing.assert_array_equal(pixels, rgb)


def test_shadow_colour_cannot_cancel_a_supported_garage():
    p = Polygon([(64, 20), (152, 20), (152, 80), (64, 80)])
    grid = np.zeros((200, 220), "f4")
    grid[20:81, 64:153] = 6.0
    grid[81:131, 108:173] = 3.0
    rgb = np.full((*grid.shape, 3), 92, "u1")
    rgb[83:99] = 16
    near = []
    candidates = search.proposed(p, rgb, 0.125, grid, near)
    ref = Polygon([(108, 80), (172, 80), (172, 130), (108, 130)])

    def hit(q):
        b = Polygon(q["part"])
        return b.intersection(ref).area / b.union(ref).area > 0.75

    assert any(hit(q) and model.eligible(q) for q in candidates)
    assert not any(
        hit(q) and model.eligible(q) for q in search.proposed(p, rgb, 0.125, grid, [ref])
    )
    assert not any(hit(q) for q in search.proposed(p, rgb, 0.125, grid, [], [ref.boundary]))


def test_confirmed_outline_and_separate_roofs_are_untouched():
    s = [2.0, 2.0, 3.0, 0.4, 0.9, 0.9, 0.45]
    q = {"accepted": {"confirmed": True, "review": True}}
    assert model.route(q, [], [], 0.1, s, "combined") is q
    assert not model.available({"separateCovers": [True]})
    assert not model.available({"sectionReview": {"review": False, "confirmed": True}})
    with pytest.raises(ValueError):
        model.route(q, [], [], 0.1, s, "unrecognised")


def test_missing_transform_keeps_rgb_fallback(models):
    p, rgb, args = sample(run.REPLAY, "DD972CD7", "intact")
    target = model.parent.propose(p, rgb, 0.125, models[0], neighbours=args["neighbours"])
    for mask in [
        dict(surface=None),
        dict(origin=None),
        dict(origin=(np.nan, 0)),
        dict(spacing=0),
    ]:
        got = model.propose(p, rgb, 0.125, models, **(args | mask))
        assert model.footprint(got) == model.footprint(target)
        assert not (got or {}).get("spanReview")
    for mask in [dict(protected=True), dict(incomplete=True), dict(neighbours=None)]:
        out = model.propose(p, rgb, 0.125, models, **(args | mask)) or {}
        assert (
            not out.get("spanReview")
            and (out.get("footprintReview") or {}).get("source") != model.SOURCE
        )


def test_training_does_not_read_holdout():
    for g in run.GROUPS:
        with pytest.raises(ValueError, match="Development only"):
            trainer.examples(g)


def test_seal_and_rejudge():
    with pytest.raises(ValueError, match="Already locked"):
        trainer.train()
    with pytest.raises(ValueError, match="Preserve"):
        run.freeze()
    judge.output()


def test_separate_shelter_control_stays_separate(models):
    p, rgb, args = sample("shelter", "E4E996D0", "intact")
    for mode in ("before", "combined"):
        out = model.propose(p, rgb, 0.125, models, mode=mode, **args)
        assert not model.footprint(out)


def test_positive_draft_requires_review(models):
    p, rgb, args = sample(run.REPLAY, "1093F790", "level")
    cut = run.read(run.OUT / "fit.json")["experimental"]["cut"]
    assert model.footprint(model.propose(p, rgb, 0.125, models, **args)) is None
    relaxed = model.propose(p, rgb, 0.125, (*models[:2], cut), **args)
    assert not relaxed.get("accepted")
    draft = relaxed["footprintReview"]
    assert draft["review"] and draft["confirmed"] is False
    assert draft["source"] == model.SOURCE


def test_failed_trial_stays_on_hold():
    # Prevent a future reader from presenting these tempting drafts as accepted gains.
    import csv

    with (run.OUT / "scores.csv").open() as f:
        rows = list(csv.DictReader(f))
    blocked = [r for r in rows if r["group"] == run.NAME and r["combinedAction"] == "add"]
    assert {r["uid"][3:11] for r in blocked} == {"274FF139", "07FF9604"}
    assert all(r["combined_false"] == "True" and r["auto"] == "False" for r in blocked)
    report = run.read(run.OUT / "results.json")
    assert report["hold"]
    assert report["known"]["missing"]["matches"] == 10
    assert report["known"]["wrong"]["matches"] == 3
    assert report["groups"][run.NAME]["gap"] == report["groups"][run.NAME]["before"]
    assert report["groups"][run.REPLAY]["gap"]["lost"] == 0
    assert report["groups"][run.REPLAY]["gap"]["prevented"] == 1
