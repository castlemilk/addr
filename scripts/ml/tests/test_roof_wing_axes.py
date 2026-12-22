import numpy as np
import pytest
from scripts.ml import roof_wing_axes as geometry
from scripts.ml import roof_wing_release as release
from shapely.affinity import rotate
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union


class NoOpticalOffset:
    def align(self, line, roof, width):
        return None


@pytest.mark.parametrize("angle", [0, 31, 88])
def test_whole_wing_and_return_reach_the_roof_end_after_rotation(angle):
    shape = [(0, 0), (21, 0), (21, 5), (12, 5), (12, 13), (7, 13), (7, 5), (0, 5)]
    roof = rotate(Polygon(shape), angle, origin=(0, 0))
    bank = geometry.wing_geometry(roof, geometry.axes_for(roof, NoOpticalOffset()))
    assert any(abs(LineString(p).length - 21) < 1e-6 for p, _ in bank["ridge"])
    valleys = [p for p, _ in bank["valley"]]
    assert valleys
    assert all(
        roof.boundary.distance(Point(p[0])) < 1e-6 and roof.buffer(1e-6).covers(LineString(p))
        for p in valleys
    )
    assert bank["apex"]


def test_span_stops_at_courtyard_and_dangling_crease_does_not_split_a_face():
    roof = Polygon([(0, 0), (18, 0), (18, 12), (0, 12)], holes=[[(6, 4), (12, 4), (12, 8), (6, 8)]])
    line = geometry.span(roof, np.array([3, 6]), np.array([1, 0]))
    assert np.allclose(line, [[0, 6], [6, 6]])
    assert len(release.close_faces(roof, [roof], [[[2, 3], [3, 4]]], 1)) == 1
    result = release.close_faces(roof, [roof], [[[0, 2], [18, 2]]], 1)
    assert len(result) == 2
    assert unary_union(result).equals(roof)
    assert sum(f.area for f in result) == pytest.approx(roof.area)


def test_competing_parallel_lines_and_peaks_only_take_one_slot():
    candidates = [
        dict(points=[[0, 3], [18, 3]], occupied=True),
        dict(points=[[0, 4], [18, 4]], occupied=False),
        dict(points=[[12, 4.15], [2, 4.15]], occupied=False),
        dict(points=[[0, 7], [18, 7]], occupied=False),
    ]
    assert release.ranked("ridge", candidates, [1, 0.96, 0.94, 0.92], 1) == [1, 3]
    assert release.ranked(
        "apex", [dict(points=[x, 4], occupied=False) for x in (2, 2.4, 6)], [0.9, 0.8, 0.7], 1
    ) == [0, 2]


def test_confidence_margin_and_review_do_not_change_accepted_geometry(monkeypatch):
    roof = box(0, 0, 18, 12)
    base = dict(
        lines=[dict(id="old", points=[[0, 2], [18, 2]], kind="ridge")],
        apexes=[],
        roofFaces=[release.parent.trial.face_data(roof, 0, 1)],
        visibleSeams=[],
        faceAudit={},
    )
    options = {
        "valley": [
            dict(points=[[0, 5], [18, 5]], x=[0] * 38, occupied=False),
            dict(points=[[0, 9], [18, 9]], x=[0] * 38, occupied=False),
        ]
    }
    monkeypatch.setattr(release, "probabilities", lambda xs, w: np.array([0.88, 0.86]))
    output = release.decode(
        base,
        roof,
        1,
        options,
        {"valley": {}},
        {"valley": {"minimum": 0.8, "limit": 1, "margin": 0.1}},
    )
    assert len(output["wingReview"]) == 2
    assert output["lines"] == base["lines"]
    assert output["roofFaces"] == base["roofFaces"]
    chosen = release.decode(
        base,
        roof,
        1,
        options,
        {"valley": {}},
        {"valley": {"minimum": 0.8, "limit": 1, "margin": 0}},
    )
    assert chosen["lines"][0]["points"] == base["lines"][0]["points"]
    assert len(chosen["lines"]) == 2 and len(chosen["roofFaces"]) == 2
    assert len(chosen["lines"][1]["faces"]) == 2


def test_survey_sliver_does_not_trap_skeleton_in_a_repeated_split():
    from scripts.ml.roof_structure import structural_prior

    # Swiss development footprint with triangular gaps between survey planes.
    roof = Polygon(
        [
            (-8.412649, -0.536154),
            (3.843351, -6.765154),
            (7.919351, 1.252846),
            (-1.943649, 6.267846),
            (-3.295649, 3.606846),
            (-5.688649, 4.822846),
        ],
        holes=[
            [(-0.187649, 2.026846), (-0.026649, 1.944846), (-2.251649, 3.075846)],
            [(-4.863649, 1.994846), (-4.699649, 1.910846), (-4.86343, 1.994232)],
            [(3.206351, -1.202154), (4.216351, -1.699154), (5.182351, -2.190154)],
        ],
    )
    assert roof.is_valid
    with pytest.raises(ValueError, match="Roof skeleton could not be constructed"):
        structural_prior(roof, 0, 2)
    assert len(roof.interiors) == 3


def test_ridge_release_moves_only_additional_summits_to_review():
    from scripts.ml import roof_wing_ridges

    earlier = {"id": "signed-model-peak", "point": [3.0, 5.0]}
    extra = {"id": "wing-apex-2", "point": [6.0, 5.0], "kind": "apex", "score": 0.84}
    ridge = {"id": "wing-ridge-3", "points": [[3.0, 5.0], [7.0, 5.0]], "kind": "ridge"}
    candidates = [{"id": "valley-choice", "kind": "valley", "points": [[2.0, 4.0], [6.0, 5.0]]}]
    graph = {
        "lines": [ridge],
        "roofFaces": [{"id": "face-2"}],
        "apexes": [earlier, extra],
        "wingReview": candidates,
    }
    output = roof_wing_ridges.select({"apexes": [earlier]}, graph, "frozen")
    assert output["apexes"] == [earlier]
    assert output["wingReview"] == [extra, *candidates]
    assert output["lines"] == [ridge] and output["roofFaces"] == graph["roofFaces"]
    assert graph["apexes"] == [earlier, extra] and graph["wingReview"] == candidates


@pytest.mark.parametrize("visible_separation", [False, True])
def test_new_ridges_need_two_visible_crests_to_split_a_face(monkeypatch, visible_separation):
    from scripts.ml import roof_wing_guard as guard

    roof = box(0, 0, 18, 8)
    earlier = {"id": "old", "kind": "ridge", "points": [[0, 3], [18, 3]]}
    new = {"id": "wing-ridge-1", "kind": "ridge", "points": [[0, 4], [18, 4]]}
    base = dict(
        lines=[earlier], roofFaces=[{"id": "before"}], visibleSeams=[], faceAudit={"openFolds": 1}
    )
    trial = dict(
        **{**base, "lines": [earlier, new], "roofFaces": [{"id": "split"}]},
        wingReview=[],
        apexes=[],
    )
    monkeypatch.setattr(guard.continuity, "Aerial", lambda *_: object())
    monkeypatch.setattr(guard.continuity, "separated", lambda *_: visible_separation)
    result = guard.compute(None, roof, 1, base, trial, "checkpoint")
    if visible_separation:
        assert result["lines"] == trial["lines"] and result["roofFaces"] == trial["roofFaces"]
        assert not result["wingReview"]
    else:
        assert result["lines"] == base["lines"] and result["roofFaces"] == base["roofFaces"]
        assert result["wingReview"][0]["competesWith"] == ["old"]
        assert result["wingReview"][0]["source"] == "checkAdjacentCrestOrValley"
