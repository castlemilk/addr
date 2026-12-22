"""End to end checks on saved inputs, including a real remote wall and an overlong shadow."""

import cv2
import numpy as np
import pytest
from scripts.ml import (
    roof_shadow_front as front,
)
from scripts.ml import (
    roof_wall_agreement as live,
)
from scripts.ml import (
    roof_wall_sections as geo,
)
from scripts.ml.training import outer_wall_roofs as more
from scripts.ml.training.freeze_wall_sections import (
    CHIPS,
    DEST,
    OUT,
    G,
    collected,
    inputs,
    raster,
    read,
    tables,
)
from scripts.ml.training.judge_wall_agreement import check
from shapely import Polygon, box, from_wkt


@pytest.fixture(scope="module")
def model():
    return live.load()


def scene(g, index):
    jobs = more.tasks() if g == more.NAME else tables(g)
    for job, (_, items, others, _) in zip(jobs, inputs(DEST / g), strict=True):
        if index >= len(items):
            index -= len(items)
            continue
        r = items[index]
        a = collected(job)[index]
        uid = r["uid"]
        assert uid == a["uid"]
        rgb = cv2.imread(str(CHIPS / (uid + ".png")))[:, :, ::-1].copy()
        return (
            from_wkt(r["p"]),
            rgb,
            dict(neighbours=others[uid], surface=raster(job[-1]), origin=a["origin"]),
        )
    raise ValueError("Not in split")


@pytest.mark.parametrize(
    ("g", "i"), [("oblique", 202), ("outer", 479), ("outer", 518), ("outer", 66)]
)
def test_reloaded_suggestion_keeps_ownership_separate(g, i, model):
    p, rgb, ctx = scene(g, i)
    actual = live.propose(p, rgb, G, model, **ctx)
    expected = read(OUT / (g + "-review.json"))[str(i)]
    assert not actual["accepted"]
    shape = actual["wallReview"]
    assert shape["review"] and shape["level"] == "unverified"
    np.testing.assert_allclose(shape["outline"], expected["outline"], rtol=0, atol=1e-4)
    assert Polygon(shape["outline"]).is_valid
    assert p.difference(Polygon(shape["outline"])).area < 1e-5
    assert min(Polygon(shape["part"]).distance(o) * G for o in ctx["neighbours"]) > 1.25
    if g == "oblique":
        assert shape["clearance"] == "remote"
        for change in (
            dict(protected=True),
            dict(incomplete=True),
            dict(surface=None),
            dict(neighbours=None),
            dict(scope="surface"),
            dict(seams=[Polygon(shape["part"]).centroid.buffer(1)]),
        ):
            assert "wallReview" not in (live.propose(p, rgb, G, model, **dict(ctx, **change)) or {})


def test_untouched_shadow_and_angled_returns():
    p, rgb, ctx = scene("oblique", 1095)
    z = geo.grid(rgb, G, ctx["surface"], ctx["origin"], 0.5)
    a = read(OUT / "oblique-shadows.json")["1095"]
    q = a["prior"]
    e = next(i for i in range(len(geo.axes(p))) if geo.join(p, i, q) is not None)
    fit = front.fit(p, e, q, G, rgb, z)
    assert fit["review"] and fit["advance"] == [-1.75, -0.5]
    assert not front.fit(p, e, q, G, rgb, None)
    assert not front.fit(p, e, q, G, np.full_like(rgb, 80), z)
    np.testing.assert_allclose(fit["part"], a["fit"]["part"])


def test_mapped_gaps_and_partial_context():
    p = box(0, 0, 10, 10)
    q = [[2, 0], [2, -4], [8, -4], [8, 0]]
    assert geo.clearance(p, q, 1, None) == "unknown"
    assert geo.clearance(p, q, 1, []) == "clear"
    assert geo.clearance(p, q, 1, [box(2, 10, 8, 14)]) == "remote"
    assert geo.clearance(p, q, 1, [box(5, 9, 8, 14)]) == "ambiguous"
    assert geo.clearance(p, q, 1, [box(8, -4, 10, 2)]) == "close"
    assert geo.clearance(p, q, 1, [], [box(5, -6, 6, -3)]) == "seam"
    invalid = Polygon([(1, 0), (4, 6), (4, 0), (1, 6)])
    assert live.wall_model.context(p, [dict(ring=q)], 1, [invalid]) is None
    assert geo.join(p, 3, [[2, 0], [2, 4], [8, 4], [8, 0]]) is None


def test_two_depth_and_missing_grid():
    p = Polygon([[120, 120], [200, 120], [200, 215], [120, 215]])
    z = np.zeros((360, 360), "f4")
    z[120:215, 120:200] = 10
    z[80:120, 120:155] = 5
    z[97:120, 155:200] = 5
    choices = [q for i, q, t in geo.flood(p, z, G) if t == "step" and i == 0]
    assert choices
    q = choices[0]
    assert abs(q[1, 1] - 80) < 4 and abs(q[4, 1] - 97) < 4
    assert geo.join(p, 0, q).is_valid
    assert not list(geo.flood(p, np.zeros_like(z), G))
    assert geo.grid(np.zeros((128, 128, 3)), G, z, (0, 0), 0.5) is None


def test_run_lock_and_local_protection():
    check()
    local = read(OUT / "local.json")["scores"]
    assert len(local) == 190
    assert all(s["metrics"]["new"] == s["metrics"]["prior"] for s in local)
    for s in local:
        if s["code"] in ("227", "238"):
            assert (
                round(s["metrics"]["new"]["iou"] * 100, 2)
                == {"227": 82.64, "238": 91.16}[s["code"]]
            )


def test_thin_step_alternative_preserves_surveyed_section(model):
    from scripts.ml import roof_shadow_step as shadow

    p, rgb, ctx = scene("outer", 518)
    result = shadow.propose(p, rgb, G, model, **ctx)
    assert not result["accepted"] and result["wallReview"]["source"] == "step"
    alt = result["straightReview"]
    example = next(v for v in read(OUT / "steps.json") if v["group"] == "outer")
    np.testing.assert_allclose(alt["outline"], example["candidate"]["outline"], atol=1e-5)
    assert example["after"]["missingM2"] < 1e-6
    assert example["before"]["excessM2"] - example["after"]["excessM2"] == pytest.approx(7.0)
    assert not next(v for v in read(OUT / "steps.json") if v["group"] == "confirm")["candidate"]
    assert not shadow.propose(p, rgb, G, model, **ctx, protected=True)


def test_do_not_approve_measurement_agreement_alone():
    assert read(OUT / "agreement.json")["rule"] is None
    runs = read(OUT / "comparison.json")["results"]
    for group in runs.values():
        for k in ("intact", "level"):
            assert group[k]["review"]["neighbour"] == 0
    assert runs["fresh"]["intact"]["review"]["false"] > runs["fresh"]["intact"]["before"]["false"]
