import numpy as np
from scripts.ml.roof_join_network import assemble, evidence_lines, face_data
from shapely.geometry import LineString, Polygon, box


def example(lines):
    roof = box(-6, -5, 6, 5)
    graph = dict(
        lines=[dict(kind=k, points=p, score=0.9) for k, p in lines],
        apexes=[dict(point=[0, 0], score=0.8)],
        roofFaces=[face_data(roof, 0, 1.0)],
    )
    return roof, graph


def test_drawn_join_requires_shared_faces_and_short_photographic_gaps_can_close():
    roof, graph = example([("ridge", [[-5.8, 0], [5.6, 0]]), ("valley", [[0, -4.8], [0, -0.3]])])
    opt = assemble(roof, 1.0, graph, evidence_lines(graph, 1.0), None, 1.1)
    assert len(opt["roofFaces"]) == 3
    assert len([p for p in opt["lines"] if p["kind"] == "valley"]) == 1
    faces = {q["id"]: Polygon(q["ring"], q["holes"]) for q in opt["roofFaces"]}
    for p in opt["lines"]:
        a, b = p["faces"]
        assert a != b
        line = LineString(p["points"])
        assert faces[a].boundary.intersection(faces[b].boundary).buffer(0.0001).covers(line)
    assert np.isclose(sum(q["areaM2"] for q in opt["roofFaces"]), roof.area)


def test_floating_stroke_is_excluded_and_overlapping_descriptions_do_not_split_a_face():
    roof, g = example([("valley", [[-1, 0.1], [1, 0.1]])])
    trial = assemble(roof, 1.0, g, evidence_lines(g, 1.0), None, 1.1)
    assert not trial["lines"] and len(trial["roofFaces"]) == 1
    _, g = example([("valley", [[-5.0, 1], [5.0, 1]]), ("valley", [[-4.8, 1.35], [4.8, 1.35]])])
    assert len(evidence_lines(g, 1.0)) == 1


def test_two_parallel_returns_survive_a_real_intervening_crest():
    _, g = example(
        [
            ("ridge", [[-5, 0], [5, 0]]),
            ("valley", [[-5, -0.4], [5, -0.4]]),
            ("valley", [[-5, 0.4], [5, 0.4]]),
        ]
    )
    assert len(evidence_lines(g, 1.0)) == 3
