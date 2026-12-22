import numpy as np
from PIL import Image
from scripts.ml import roof_aerial_terraces as sides
from scripts.ml.roof_segment_model import face_data
from scripts.ml.roof_terrace_evidence import RoofImage
from shapely.geometry import Polygon, box


def test_square_with_continuous_surface_has_no_fourth_side():
    roof = box(10, 10, 86, 86)
    image = Image.new("RGB", (96, 96), (136, 135, 132))
    reader = RoofImage(image, roof, 0.15)
    graph = dict(
        lines=[],
        apexes=[],
        roofFaces=[face_data(roof, 0, 0.15)],
        terraceSteps=[],
        terraceModel=dict(evidence="aerial", version="previous"),
    )
    out = sides.revise(graph, "low-slope", [reader], roof, 0.15)
    assert not list(sides.rectangular_bays(roof, 0.15))
    assert len(out["roofFaces"]) == 1
    assert out["terraceSteps"] == out["lines"] == []


def test_three_eaves_propose_only_the_shared_side():
    roof = Polygon([(0, 0), (10, 0), (10, 3), (12, 3), (12, 6), (10, 6), (10, 10), (0, 10)])
    paths = [p[[0, 3]] for p in sides.rectangular_bays(roof, 1)]
    expected = np.array([[10, 3], [10, 6]])
    assert any(np.allclose(p, expected) or np.allclose(p[::-1], expected) for p in paths)
    assert all(abs((p[1] - p[0]).prod()) < 1e-8 for p in paths)


def test_a_second_rim_of_the_same_parapet_is_not_another_terrace():
    first = [[0, 0], [15, 0]]
    same = dict(points=[[14.5, 0.42], [-1, 0.83]])
    separate = dict(points=[[0, 1.55], [15, 1.55]])
    corner = dict(points=[[15, 0], [15, 5]])
    assert sides.unique_sides([same, separate, corner], [first], 1, 1) == [separate, corner]
    assert not sides.same_parapet([[0, 0], [3, 0]], [[0, 0.65], [3, 0.65]], 1, 1)


def test_height_assisted_graph_is_preserved():
    graph = dict(terraceModel=dict(evidence="aerial and registered heights", version="previous"))
    assert sides.revise(graph, "mixed", [], None, 0) is graph
