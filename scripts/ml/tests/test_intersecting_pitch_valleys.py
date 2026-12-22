import numpy as np
from scripts.ml import intersecting_pitch_valleys as model
from shapely.geometry import Polygon


def partial(lines=()):
    return dict(
        lines=list(lines),
        roofFaces=[],
        visibleSeams=[],
        apexes=[],
        source="aerial",
        faceAudit={"status": "needs review", "uncertainBoundaries": 0, "openFolds": 0},
    )


def policy():
    return dict(add=0.25, anchoredAdd=0.12, lowSlopeAdd=0.4, withdraw=0.04, weightsSha256="test")


def test_two_diverging_mini_valleys_can_share_the_same_crest_tip():
    roof = Polygon([(0, 0), (8, 0), (8, 8), (0, 8)])
    tip = [4, 4]
    ridge = dict(id="ridge", kind="ridge", points=[tip, [4, 7]])
    graph = partial([ridge])
    paths = np.array([[[2, 2], tip], [[6, 2], tip]], float)
    result = model.apply(graph, roof, 1.0, "pitched", paths, np.array([0.8, 0.77]), [], policy())
    assert [q["points"] for q in result["lines"] if q["kind"] == "valley"] == paths.tolist()
    assert model.apply(result, roof, 1.0, "pitched", paths, np.ones(2), [], policy()) is result


def test_earlier_duplicate_proposals_cannot_block_a_valid_second_approach():
    roof = Polygon([(0, 0), (8, 0), (8, 8), (0, 8)])
    ridge = dict(id="ridge", kind="ridge", points=[[1, 4], [7, 4]])
    candidates = np.array(
        [[[1, 4 + d], [7, 4 + d]] for d in np.linspace(-0.1, 0.1, 8)] + [[[5, 2], [4, 4]]]
    )
    result = model.apply(
        partial([ridge]),
        roof,
        1.0,
        "pitched",
        candidates,
        np.linspace(0.9, 0.4, len(candidates)),
        [],
        policy(),
    )
    assert [q["points"] for q in result["lines"] if q["kind"] == "valley"] == [
        candidates[-1].tolist()
    ]


def test_eave_and_cross_crest_anchor_only_the_right_endpoints():
    roof = Polygon([(0, 0), (9, 0), (9, 9), (4, 9), (4, 6), (0, 6)])
    lines = [dict(id="main", kind="ridge", points=[[4, 2], [9, 2]])]
    p = np.array([[[4, 6], [6, 2]], [[4, 6], [5, 4]], [[1, 1], [2, 2]]], float)
    assert model.anchored(p, roof, 1.0, lines).tolist() == [True, False, False]


def test_measured_and_flat_surfaces_and_witnessed_level_change_are_protected():
    roof = Polygon([(0, 0), (7, 0), (7, 7), (0, 7)])
    graph = partial([])
    p = np.array([[[2, 1], [4, 4]]], float)
    assert model.apply(graph, roof, 1.0, "low-slope", p, np.array([0.99]), [], policy()) is graph
    assert not model.allowed({**graph, "heightSource": "registered survey"}, roof, 0.2)
    graph = {**graph, "valleyContactCheck": {"checks": [{"decision": "withheld"}]}}
    assert model.apply(graph, roof, 1.0, "pitched", p, np.array([0.99]), [], policy()) is graph


def test_opposite_short_return_needs_an_observed_far_shoulder_in_each_capture(monkeypatch):
    class View:
        origin = np.zeros(2)
        scale = 1

        def __init__(self, edges):
            self.edges = np.array(edges, float)

        def profiles(self, paths):
            return np.ones((len(paths), 10))

    roof = Polygon([(0, 0), (10, 0), (10, 10), (0, 10)])
    graph = {
        "valleyContactCheck": {
            "checks": [{"decision": "withheld", "lineId": "old", "observedSide": [[4, 1], [4, 4]]}]
        }
    }
    crest = [[1, 5], [5, 5]]
    shoulder = [[4.3, 6.1], [4.3, 8.2]]
    monkeypatch.setattr(model.evidence, "observed", lambda view, g: (view.edges, np.empty((0, 2))))
    a, b = View([crest, shoulder]), View([crest, shoulder])
    both = model.step_returns(graph, roof, 1.0, [a, b])
    assert len(both) == 2 and both[0]["points"][1] == both[1]["points"][1]
    assert all(q["reviewOnly"] for q in both)
    assert len(model.step_returns(graph, roof, 1.0, [a, View([crest])])) == 1
    assert model.step_returns(graph, roof, 1.0, [a]) == []


def test_single_capture_keeps_branch_as_review_and_does_not_divide_the_face():
    roof = Polygon([(0, 0), (8, 0), (8, 8), (0, 8)])
    graph = partial([dict(id="r", kind="ridge", points=[[4, 4], [4, 7]])])
    p = np.array([[[2, 2], [4, 4]]], float)
    result = model.apply(
        graph, roof, 1.0, "pitched", p, np.array([0.8]), [], policy(), views=[object()]
    )
    assert result["lines"] == graph["lines"]
    assert (
        result["visibleSeams"][0]["reviewOnly"]
        and result["visibleSeams"][0]["points"] == p[0].tolist()
    )
