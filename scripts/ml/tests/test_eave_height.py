"""Step labels, crop safety and the held shadow experiment."""

import json
from pathlib import Path

import numpy as np
from scripts.ml.training import confirm_eave_height as confirm
from scripts.ml.training import contour_eave_height as contour
from scripts.ml.training import score_eave_height as score
from scripts.ml.training import train_eave_height as fit
from shapely import box

DOC = Path(__file__).resolve().parents[3] / "docs/roof-model-loops/eave-height"


def load(key):
    return json.loads((DOC / (key + ".json")).read_text())


def plane(start, end, z, slope=0.0):
    def point(x, y):
        return [x, y, z + slope * (y - 5)]

    a, b, c, d = point(0, start), point(10, start), point(10, end), point(0, end)
    return [[a, b, c], [c, d, a]]


def test_top_triangle_and_no_survey():
    wall = [[[2, 2, 0], [2, 2, 6], [2, 2, 8]]]
    z = fit.elevation(
        plane(0, 10, 3) + plane(4, 7, 7) + wall, np.array([[3.0, 4.5], [5.0, 1.0], [11.0, 1.0]])
    )
    np.testing.assert_allclose(z, [7, 3, np.nan])
    assert np.isnan(fit.elevation(wall, np.array([[2.0, 2.0]]))).all()


def test_remove_both_slopes_and_keep_step_direction():
    def label(far):
        entry = dict(mesh=plane(0, 5, 10, -0.7) + far, pixelOrigin=[0, 100])
        beam = np.array([[[10.0, 50.0], [90.0, 50.0]]])
        return fit.categories(entry, beam, 0.1)[0]

    assert label(plane(5, 10, 10, 0.4)) == 0
    assert label(plane(5, 10, 7, 0.4)) == 1
    assert label(plane(5, 10, 13, 0.4)) == 4
    assert label([]) == 2


def test_no_neighbour_context_or_protected_is_not_a_free_pass():
    rgb = np.full((180, 180, 3), 110, np.uint8)
    p = box(25, 30, 140, 150)
    assert contour.propose(p, rgb, 0.1, None, {}) == {"route": "protected"}
    assert contour.propose(p, rgb, 0.1, [], {}, protected=True) == {"route": "protected"}


def test_weak_strip_never_published():
    row = dict(route="bounded run", detail=dict(inside=0.65), full=[0, 1])
    assert confirm.check_strip(row) == {"route": "weak continuation"}
    assert "full" in row
    row["detail"]["inside"] = 0.8
    assert confirm.check_strip(row) == row


def test_shade_alone_cannot_erase_an_existing_level():
    old = dict(status="split", proposed=[1], cover=[2])
    new = dict(route="dark", repeat=0.75, cover=[2])
    assert confirm.decide(old, new)["route"] == "split"
    assert confirm.decide(old, dict(new, repeat=0.23))["route"] == "dark review"
    assert confirm.decide(old, dict(new, repeat=0.23, cover=[3]))["route"] == "split"


def test_proposal_needs_agreement_at_weak_end():
    new = dict(route="split", base=0.95, score=0.88, step=0.72, weak=0.38, repeat=0.75, rim=0.65)
    assert confirm.decide({}, new) == {"route": "unconfirmed"}
    assert confirm.decide({}, dict(new, weak=0.62))["route"] == "split"


def test_estimate_is_separable_from_supported_improvements():
    p = box(10, 10, 60, 100)
    q = box(10, 10, 60, 140)
    row = dict(
        code="strip",
        before=list(p.exterior.coords),
        holes=[],
        full=list(q.exterior.coords),
        route="bounded run",
        g=0.1,
    )
    result = score.measure(row, q)["values"]
    assert result["supported"] == result["before"]
    assert result["after"]["iou"] == 1
    assert score.measure(row, p)["values"]["after"]["falseAdd"]


def test_frozen_experiment_counts_and_safety():
    x = load("report")["metrics"]
    assert x["edited"]["before"]["n"] == 56 and x["accepted"]["after"]["n"] == 134
    assert x["accepted"]["changes"] == 0
    assert x["edited"]["before"]["misses"] == 50
    assert x["edited"]["after"]["misses"] == x["edited"]["supported"]["misses"] == 48
    assert x["edited"]["after"]["falseAdd"] == 0 and x["edited"]["extraDelta"] > 0
    assert x["edited"]["long"]["falseAdd"] == 1
    rows = load("confirmed-local")
    assert len({r["code"] for r in rows}) == 190
    assert sum("blocker" in r for r in rows) == 4
    assert all("blocker" in r for r in rows if "full" in r)
    assert load("decision")["decision"] == "hold"


def test_holdout_does_not_enter_training():
    assert load("split")["counts"]["train"] == 7646
    assert load("train")["counts"]["1"] == 800
    assert load("weights")["tasks"]["step"]["positiveBuildings"] == 585
    for key in ("local", "holdout", "replica", "cities"):
        try:
            fit.collect(key)
        except ValueError as err:
            assert "Training data only" in str(err)
        else:
            raise AssertionError(key)


def test_fixed_dark_cohort_keeps_the_lost_step_in_view():
    cohort = load("matched-dark")["groups"]
    assert len(cohort["cities"]["roster"]) == 94
    assert cohort["cities"]["guardedCheck"]["before"]["found"] == 8
    assert cohort["cities"]["guardedCheck"]["after"]["found"] == 7
    for group in cohort.values():
        assert group["originalCheck"]["before"] == group["guardedCheck"]["before"]
        assert len(set(group["roster"])) == group["guardedCheck"]["n"]
    ids = {r["code"][3:11] for group in cohort.values() for r in group["changed"]}
    assert {"25E90555", "40E02634"} <= ids
