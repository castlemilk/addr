import numpy as np
import pytest
from PIL import Image
from scripts.ml import valley_full_span as model
from scripts.ml.training import valley_span_metrics as metric
from shapely import union_all
from shapely.geometry import Polygon, box


def line(uid, kind, points):
    return dict(id=uid, kind=kind, points=points, faces=[])


def graph(roof, g, rows):
    return dict(
        lines=rows,
        roofFaces=[model.field.parent.trial.parent.trial.face_data(roof, 0, g)],
        apexes=[],
        faceAudit={},
        visibleSeams=[],
    )


def test_full_line_stops_at_the_first_intersection_in_both_directions():
    roof, g = box(2, 2, 97, 97), 0.1
    seed = line("v", "valley", [[25, 45], [60, 45]])
    ridge = line("r", "ridge", [[83, 30], [83, 65]])
    surface = model.Surface(Image.new("RGB", (100, 100)), roof, g, graph(roof, g, [seed, ridge]))

    def alternatives(p):
        return {model.line_key(x["points"]) for x in surface.extensions(p, "v")}

    candidates = alternatives(seed["points"])
    assert candidates == alternatives(seed["points"][::-1])
    assert ((2.0, 45.0), (83.0, 45.0)) in candidates
    assert all(max(p[0] for p in q) <= 83.00001 for q in candidates)
    assert all(p[1] == 45 for q in candidates for p in q)


def test_a_courtyard_and_an_existing_join_are_hard_stops():
    roof = Polygon(
        [(2, 2), (98, 2), (98, 98), (2, 98)], holes=[[(70, 20), (82, 20), (82, 75), (70, 75)]]
    )
    rows = [line("v", "valley", [[2, 43], [44, 43]])]
    s = model.Surface(Image.new("RGB", (100, 100)), roof, 0.1, graph(roof, 0.1, rows))
    choices = s.extensions(rows[0]["points"], "v")
    assert len(choices) == 1
    assert np.allclose(choices[0]["points"], [[2, 43], [70, 43]])
    scored = [{**choices[0], "score": 0.79}]
    rule = dict(extend=0.5, add=2.0, replace=2.0, limit=1)
    after = model.draw(s, scored, rule)
    assert after["lines"][0]["id"] == "v" and len(after["lines"]) == 1
    assert np.allclose(s.graph["lines"][0]["points"], [[2, 43], [44, 43]])
    assert len(after["valleySpanChanges"]) == 1
    assert union_all([Polygon(p["ring"], p["holes"]) for p in after["roofFaces"]]).equals(roof)
    assert model.draw(s, scored, {**rule, "extend": 0.80})["lines"] == s.graph["lines"]


def test_nearby_crest_tip_can_complete_a_valley_on_a_slightly_different_axis():
    roof = box(2, 2, 97, 97)
    seed = line("v", "valley", [[2, 45], [60, 45]])
    ridge = line("r", "ridge", [[73, 48], [84, 82]])
    s = model.Surface(Image.new("RGB", (100, 100)), roof, 0.1, graph(roof, 0.1, [seed, ridge]))
    ends = {model.line_key(q["points"]) for q in s.snap_ends(seed["points"], "v")}
    assert ((2, 45), (73, 48)) in ends
    assert ends == {model.line_key(q["points"]) for q in s.snap_ends(seed["points"][::-1], "v")}
    assert not s.snap_ends([[2, 45], [73, 48]], "v")


def test_moving_a_closed_crease_replaces_the_wall_between_its_faces():
    roof, g = box(2, 2, 97, 97), 0.1
    seed = line("v", "valley", [[2, 50], [97, 50]])
    seed["faces"] = ["face-1", "face-2"]
    before = graph(roof, g, [seed])
    before["roofFaces"] = [
        model.field.parent.trial.parent.trial.face_data(p, i, g)
        for i, p in enumerate((box(2, 2, 97, 50), box(2, 50, 97, 97)))
    ]
    s = model.Surface(Image.new("RGB", (100, 100)), roof, g, before)
    q = dict(old="v", family="snap", previous=seed["points"], points=[[2, 47], [97, 50]], score=0.9)
    after = model.draw(s, [q], dict(snap=0.5, limit=1))
    regions = [Polygon(f["ring"], f["holes"]) for f in after["roofFaces"]]
    assert len(regions) == 2 and union_all(regions).equals(roof)
    assert (
        regions[0]
        .boundary.intersection(regions[1].boundary)
        .hausdorff_distance(model.LineString(q["points"]))
        < 0.01
    )


def test_full_match_penalises_gaps_overrun_and_duplicate_strokes():
    reference = [[[0, 0], [10, 0]]]
    short = metric.measure(reference, [[[0, 0], [7, 0]]])
    full = metric.measure(reference, [[[10.1, 0.1], [0.2, 0.1]]])
    over = metric.measure(reference, [[[0, 0], [14, 0]]])
    fragments = metric.measure(reference, [[[0, 0], [5, 0]], [[5, 0], [10, 0]]])
    double = metric.measure(reference, [reference[0], reference[0]])
    assert short["coveredM"] == 7 and not short["whole"]
    assert full["whole"] == full["precise"] == [0]
    assert over["matches"] == [0] and not over["whole"] and over["unsupportedM"] == 4
    assert not fragments["whole"] and fragments["coveredM"] == pytest.approx(10)
    assert double["whole"] == [0] and double["coveredM"] == 10 and double["drawn"] == 2


def test_protected_valley_can_continue_to_a_supported_stop_without_moving_the_old_crease():
    from scripts.ml import valley_full_line_guard as guard

    old = [[0, 0], [5, 0]]
    replace = dict(
        family="replace",
        old="v",
        previous=old,
        points=[[0.3, 0.2], [7.1, 0.3]],
        score=0.7,
        risk=0.8,
        finish=0.3,
    )
    extend = dict(
        family="extend",
        old="v",
        previous=old,
        points=[[0, 0], [7, 0]],
        score=-0.2,
        risk=0.1,
        finish=0.67,
    )
    unrelated = {**extend, "old": "other", "points": [[0, 4], [8, 4]], "finish": 0.70}
    choices = guard.shortlist([replace, extend, unrelated], dict(replace=0.5, extend=0.6))
    assert choices == (replace, unrelated, extend)
    assert guard.select(choices, dict(risk=0.45, finish=0.8, continuation=0.6)) is extend
    assert guard.select(choices, dict(risk=0.45, finish=0.8, continuation=0.8)) is None
    assert guard.select(choices, dict(risk=0.9, finish=0.8, continuation=0.8)) is replace
