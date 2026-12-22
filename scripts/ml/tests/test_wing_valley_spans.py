from copy import deepcopy

import numpy as np
from scripts.ml import roof_form_router, wing_valley_field
from scripts.ml import wing_valley_spans as wings
from scripts.ml.roof_segment_model import face_data
from shapely.geometry import Polygon, box


def test_new_outlet_can_land_in_the_middle_of_an_eave_or_stop_at_a_crease():
    shape = box(0, 0, 12, 9)
    points = np.array(shape.exterior.coords)
    rim = np.stack([points[:-1], points[1:]], axis=1)
    crossing = np.array([[[2, 6], [11, 6]]], float)
    p = wings.ray_stops(np.array([[4, 2]]), np.array([[0, 1]]), rim, crossing)
    assert set(map(tuple, p[:, 1])) == {(4, 9), (4, 6)}
    assert all(tuple(q) == (4, 2) for q in p[:, 0])


def test_two_wing_valleys_share_a_real_junction_and_close_the_faces():
    roof = box(0, 0, 100, 100)
    g = 0.10
    graph = dict(roofFaces=[face_data(roof, 0, g)], lines=[], faceAudit={"status": "segmented"})
    snapshot = deepcopy(graph)
    a = np.array([[50, 50], [0, 92]], float)
    b = np.array([[100, 93], [50, 50]], float)
    result = wings.insert_pair(graph, a, b, roof, g, [0.72, 0.71])
    assert graph == snapshot
    assert len(result["roofFaces"]) == 2
    assert len(result["lines"]) == 2
    assert all(q["points"][0] == [50, 50] and q["kind"] == "valley" for q in result["lines"])
    assert roof_form_router.envelope_ok(result, roof, g)
    assert wings.insert_pair(result, a, b, roof, g, [0.72, 0.71]) is None


def test_an_open_valley_can_leave_one_face_pending_without_cutting_a_hole():
    outer = box(0, 0, 100, 100)
    roof = Polygon(outer.exterior.coords, [box(52, 54, 66, 70).exterior.coords])
    graph = dict(roofFaces=[face_data(roof, 0, 0.1)], lines=[], faceAudit={"status": "candidate"})
    valid = np.array([[0, 80], [28, 48]], float)
    through_hole = np.array([[0, 80], [74, 55]], float)
    r = wings.open_face(graph, valid, roof, 0.1, 0.73)
    assert r["lines"][0]["openInFace"] == r["roofFaces"][0]["id"]
    assert r["roofFaces"][0]["subdivisionPending"]
    assert r["faceAudit"]["openFolds"] == 1
    assert roof_form_router.envelope_ok(r, roof, 0.1)
    assert wings.open_face(graph, through_hole, roof, 0.1, 0.9) is None


def test_protected_straight_junction_and_step_exclude_conflicting_offers():
    roof = box(0, 0, 100, 100)
    g = 0.1
    straight = dict(
        id="straight", kind="valley", points=[[28, 42], [45, 30]], inferredFromJunctions=True
    )
    step = dict(id="raised", kind="terrace-step", points=[[30, 65], [80, 65]])
    graph = dict(
        lines=[straight], roofFaces=[], terraceSteps=[step], faceAudit={"status": "needs review"}
    )

    def offer(a, b):
        return dict(points=[a, b], score=0.96, pairScore=0, mate=None, junctionEvidence=True)

    entries = [offer([30, 65], [80, 65]), offer([26, 40], [55, 59])]
    future = wings.draw(
        graph, roof, g, entries, {"straight": 0}, dict(add=0.3, pair=2, withdraw=0.9)
    )
    assert future is graph
    assert (
        wings.active_outline(
            {**graph, "roofAttachments": [{"ring": list(roof.exterior.coords)}]}, roof, g
        )
        is None
    )


def test_outlet_geometry_is_independent_of_winding_and_endpoint_order():
    roof = Polygon([(0, 0), (8, 0), (8, 4), (4, 4), (4, 8), (0, 8)])
    p = np.array([[[4, 4], [1, 1]]], float)
    r = wing_valley_field.drainage_geometry(p, roof, {"lines": []}, 0.1)
    assert r[0, 0] < 0.01 and r[0, 2] > 0.98 and r[0, 6] == 1
    rev = wing_valley_field.drainage_geometry(
        p[:, ::-1], Polygon(reversed(roof.exterior.coords)), {"lines": []}, 0.1
    )
    np.testing.assert_allclose(r, rev)
