"""Matched live and frozen draws, including rejection, protection and reload."""

import cv2
import numpy as np
import pytest
from scripts.ml import roof_attachment_consensus as model
from scripts.ml.training import judge_attachment_seams as scores
from scripts.ml.training.freeze_extension_check import OUT, first, jobs, prior, read, signature
from shapely import Polygon, from_wkt


@pytest.fixture(scope="module")
def models():
    return model.load()


def sample(group, i, *, with_bank=False):
    for job, (_, items, near, _) in zip(jobs(group), prior.inputs(prior.DEST / group), strict=True):
        if i >= len(items):
            i -= len(items)
            continue
        a = items[i]
        b = prior.src.collected(job)[i]
        assert a["uid"] == b["uid"]
        rgb = cv2.imread(str(prior.CHIPS / (a["uid"] + ".png")))[:, :, ::-1].copy()
        result = (
            from_wkt(a["p"]),
            rgb,
            dict(neighbours=near[a["uid"]], surface=prior.raster(job[-1]), origin=b["origin"]),
        )
        return (*result, b["bank"]) if with_bank else result
    raise IndexError(i)


@pytest.mark.parametrize(
    "g,i",
    [
        ("abut", 188),
        ("abut", 314),
        ("offset", 104),
        ("offset", 7),
        ("offset", 96),
        ("abut", 114),
        ("garageWest", 1443),
        ("garageEast", 1380),
        ("garageEast", 1492),
        ("garageWest", 561),
        ("garageEast", 1357),
        ("wall", 178),
        ("outer", 66),
    ],
)
def test_replay(g, i, models):
    p, rgb, opts = sample(g, i)
    result = model.propose(p, rgb, 0.125, models, **opts)
    expected = read(OUT / (g + "-drawings.json")).get(str(i), {}).get("proposed")
    assert result.get("accepted") is None
    actual = result.get("wallReview")
    assert bool(actual) == bool(expected)
    if actual:
        np.testing.assert_allclose(actual["outline"], expected["outline"], atol=1e-4, rtol=0)
        assert actual["review"] and actual["level"] == "unverified"
        assert p.difference(Polygon(actual["outline"])).area < 1e-5
        assert all(Polygon(actual["part"]).distance(q) * 0.125 > 1.25 for q in opts["neighbours"])
        if actual.get("corroborated"):
            assert result["separate"]["level"] == "unverified"
    if (g, i) == ("abut", 114):
        assert result["straightReview"]["review"]


def test_missing_context_and_local_protection(models):
    p, rgb, opts = sample("offset", 104)
    original = model.propose(p, rgb, 0.125, models, **opts)["wallReview"]
    patch = Polygon(original["part"])
    for change in (
        dict(surface=None),
        dict(protected=True),
        dict(incomplete=True),
        dict(scope="level"),
        dict(neighbours=None),
        dict(seams=[patch]),
        dict(neighbours=[patch]),
    ):
        r = model.propose(p, rgb, 0.125, models, **dict(opts, **change)) or {}
        assert not r.get("wallReview")
    assert read(OUT / "rule.json") == signature()
    assert read(first.OUT / "fit.json")["matches"] == 499
    scores.check()
    local = read(first.OUT / "local.json")["scores"]
    assert len(local) == 190 and all(r["metrics"]["prior"] == r["metrics"]["new"] for r in local)
    assert {
        r["code"]: round(r["metrics"]["new"]["iou"] * 100, 2)
        for r in local
        if r["code"] in ("227", "238")
    } == {"227": 82.64, "238": 91.16}


def test_only_two_ends_can_rescue_weak_evidence():
    q = dict(
        index=1,
        source="laser",
        aligned=2.0,
        widthFraction=1.0,
        contact=0.75,
        front=0.8,
        depth=4,
        score=0.2,
        priorFit=0.19,
        part=[[0, 0], [0, 4], [6, 4], [6, 0]],
    )
    rule = dict(add=0.5)
    for ends, shift, expected in [(2, 0, True), (1, 0, False), (2, 1, False)]:
        prior_shape = dict(part=(np.asarray(q["part"]) + [shift, 0]).tolist())
        plan = dict(earlier=prior_shape, baseline=None, options=[dict(q, aligned=ends)])
        _, result, _ = model.variants(plan, rule)
        assert bool(result) == expected


def test_keeps_separate_when_step_and_prior_span_conflict():
    draft = dict(index=7, clearance="clear", part=[[0, 0], [0, 3], [4, 3], [4, 0]])
    q = dict(draft, corroborated=True, widthFraction=0.5, shape=True)
    plans = dict(baseline=draft, earlier=None, options=[q])
    _, result, why = model.variants(plans, {})
    assert result is None and why == "uncertain step"
    assert plans["baseline"] == draft


def test_trained_model_has_no_confirmation_leakage():
    from scripts.ml.training.freeze_extension_check import verify

    verify()


def test_garden_strip_is_trimmed_only_with_height_and_edge_evidence():
    from scripts.ml import roof_return_comparison as edge

    p, rgb, opts, bank = sample("veranda", 3576, with_bank=True)
    z = prior.geo.grid(rgb, 0.125, opts["surface"], opts["origin"], 0.5)
    pick = read(OUT / "veranda-drawings.json")["3576"]["proposed"]
    alt = edge.compare(p, rgb, z, 0.125, pick, bank, opts["neighbours"])
    assert alt and alt["review"] and alt["level"] == "unverified"
    assert alt["offset"] == pytest.approx(1.264, abs=0.002)
    assert Polygon(alt["outline"]).difference(Polygon(pick["outline"])).area < 1e-6
    assert (
        alt["index"]
        == read(OUT / "return-check.json")["groups"]["veranda"]["changes"]["3576"]["index"]
    )
    for photo, grid, neighbours in [
        (rgb, None, []),
        (rgb, z, None),
        (rgb, np.ones_like(z), []),
        (np.zeros_like(rgb), z, []),
        (rgb, z, [Polygon(alt["part"])]),
    ]:
        assert edge.compare(p, photo, grid, 0.125, pick, bank, neighbours) is None
