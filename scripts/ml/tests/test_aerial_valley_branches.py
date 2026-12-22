import numpy as np
from PIL import Image
from scripts.ml import aerial_valley_geometry as geom
from scripts.ml import aerial_valley_model as model
from scripts.ml.roof_fold_evidence import Evidence
from scripts.ml.roof_segment_model import face_data
from shapely.geometry import LineString, Point, Polygon, box


def test_inside_corner_reaches_an_interior_junction_without_an_existing_face_cut():
    roof = Polygon([(2, 2), (20, 2), (20, 11), (12, 11), (12, 18), (2, 18)])
    graph = dict(lines=[], roofFaces=[face_data(roof, 0, 1)], apexes=[])
    opts, _ = geom.proposals(Evidence(Image.new("RGB", (22, 22), "gray"), roof, 1), graph)
    q = next(r for r in opts if "skeleton" in r["sources"])
    new = geom.attach(graph, q, roof, 1, 0.92)
    assert new is not None and model.previous.previous.valid(new, roof, 1)
    assert [r["kind"] for r in new["lines"]] == ["valley"]
    assert new["lines"][0]["points"][0] == [12, 11]
    assert roof.boundary.distance(Point(new["lines"][0]["points"][1])) > 4
    assert len(new["roofFaces"]) == 2


def test_new_valley_cannot_cross_a_crest_or_duplicate_an_existing_line():
    roof = box(0, 0, 10, 10)
    fs = [face_data(p, i, 1) for i, p in enumerate([box(0, 0, 10, 5), box(0, 5, 10, 10)])]
    ridge = dict(
        id="continuous", kind="ridge", points=[[0, 5], [10, 5]], faces=["face-1", "face-2"]
    )
    gr = dict(roofFaces=fs, lines=[ridge], apexes=[])
    for path in ([[1, 0], [7, 10]], [[1, 5], [8, 5]]):
        assert geom.attach(gr, dict(points=path, tail=[]), roof, 1, 0.97) is None
    joined = geom.attach(gr, dict(points=[[1, 0], [4, 5]], tail=[]), roof, 1, 0.95)
    assert model.previous.previous.valid(joined, roof, 1)
    assert LineString(joined["lines"][0]["points"]).length == 10


def test_open_dormer_seam_requires_a_second_supported_path_to_bound_its_faces():
    roof = box(0, 0, 12, 12)
    gr = dict(lines=[], roofFaces=[face_data(roof, 0, 1)], apexes=[])
    open_ends = dict(points=[[3, 4], [8, 8]], tail=[])
    assert geom.attach(gr, open_ends, roof, 1, 0.9) is None
    joined = geom.attach(gr, {**open_ends, "head": [[0, 4]], "tail": [[12, 7]]}, roof, 1, 0.9)
    assert model.previous.previous.valid(joined, roof, 1)
    assert joined["lines"][0]["points"] == open_ends["points"]


def test_weak_valley_on_a_simple_roof_moves_to_review_while_a_strong_one_stays():
    graph = {
        "roofFaces": [],
        "lines": [
            dict(kind="valley", id=k, points=[[i, 0], [i + 1, 1]])
            for i, k in enumerate(("weak", "strong"))
        ],
    }
    rows = [
        dict(uid=r["id"], points=r["points"], contrary=0, sources=["existing"])
        for r in graph["lines"]
    ]
    policy = dict(
        simple=0.5,
        anyMax=0.4,
        remove=0.08,
        contrary=0.12,
        contraryCut=0.06,
        add=2,
        anyMin=0,
        maxAdds=2,
    )
    form = np.array([0.1, 0.91])
    probs = np.array([[0.01, 0.6, 0.01], [0.82, 0.03, 0.81]])
    new, decisions = model.revise_graph(graph, box(0, 0, 3, 3), 1, rows, form, probs, policy)
    assert [r["id"] for r in new["lines"]] == ["strong"]
    assert new["visibleSeams"][0]["id"] == "weak" and decisions == [
        dict(action="withhold", lineId="weak")
    ]
    assert len(graph["lines"]) == 2


def test_signed_slopes_distinguish_a_valley_from_a_crest_in_both_directions():
    slopes = model.drainage.Field.__new__(model.drainage.Field)
    slopes.g = slopes.scale = 1
    slopes.origin = np.zeros(2)
    y = np.indices((23, 23))[0]
    slopes.slope = np.array([np.zeros_like(y), np.sign(y - 11)], dtype=float)
    slopes.seams = np.zeros((2, 23, 23))
    forward = [[4, 11], [19, 11]]
    paths = [forward, forward[::-1]]
    inward = slopes.profiles(paths)
    slopes.slope *= -1
    outward = slopes.profiles(paths)
    assert inward[:, 8].min() > 0.8 and outward[:, 8].max() < -0.8
    np.testing.assert_allclose(inward[0], inward[1])


def test_reclassification_keeps_the_original_full_crease_and_face_ids():
    roof = box(0, 0, 10, 10)
    faces = [face_data(p, i, 1) for i, p in enumerate([box(0, 0, 10, 5), box(0, 5, 10, 10)])]
    ridge = dict(id="edge", kind="ridge", points=[[0, 5], [10, 5]], faces=["face-1", "face-2"])
    graph = dict(roofFaces=faces, lines=[ridge], apexes=[])
    after = geom.attach(graph, dict(change="edge"), roof, 1, 0.85)
    assert graph["lines"][0]["kind"] == "ridge"
    closed = after["lines"][0]
    assert closed["kind"] == "valley" and closed["previousKind"] == "ridge"
    assert closed["faces"] == ridge["faces"] and closed["points"] == ridge["points"]
    assert after["roofFaces"] == faces and model.previous.previous.valid(after, roof, 1)


def test_a_continuous_line_cannot_touch_a_reentrant_eave_between_its_ends():
    roof = Polygon([(0, 0), (10, 0), (10, 10), (6, 10), (5, 5), (4, 10), (0, 10)])
    graph = dict(roofFaces=[face_data(roof, 0, 1)], lines=[], apexes=[])
    assert geom.attach(graph, dict(points=[[0, 5], [10, 5]], tail=[]), roof, 1, 0.98) is None


def test_dormer_plane_can_close_inside_a_larger_face_without_a_fictitious_eave():
    roof = box(0, 0, 12, 12)
    graph = dict(roofFaces=[face_data(roof, 0, 1)], lines=[], apexes=[])
    row = dict(points=[[3, 4], [8, 8]], tail=[[9, 4], [3, 4]])
    revised = geom.attach(graph, row, roof, 1, 0.83)
    assert revised is not None and model.previous.previous.valid(revised, roof, 1)
    assert len(revised["roofFaces"]) == 2
    assert revised["lines"][0]["points"] == row["points"]
    assert len(revised["lines"][0]["faces"]) == 2


def test_native_patch_compares_the_same_roof_surfaces_when_the_endpoints_reverse():
    from scripts.ml import native_valley_patches as native

    xx, yy = np.meshgrid(np.arange(64), np.arange(64))
    rgb = np.stack([80 + xx, 90 + yy, 55 + xx + yy], axis=2).astype("u1")
    reader = native.Reader(Image.fromarray(rgb), box(3, 3, 61, 61), 0.23)
    reader.light = np.array([0.25, -0.15])
    path = [[8, 24], [42, 39]]
    chips, context = reader.inputs([path, path[::-1]])
    np.testing.assert_array_equal(chips[0], chips[1])
    np.testing.assert_allclose(context[0], context[1], atol=1e-6)


def test_native_review_keeps_an_existing_valley_when_the_image_supports_it():
    from scripts.ml import native_valley_model as native

    graph = dict(lines=[dict(id="v", kind="valley", points=[[0, 1], [4, 5]])])
    opts = dict(simpleRemove=0.8, retain=0.35)
    filtered, actions = native.remove(
        graph, [{"uid": "v"}], [0.1, 0.9], ["v"], np.array([[0.1, 0.8, 0.1]]), opts
    )
    assert filtered is graph and not actions
    filtered, actions = native.remove(
        graph, [{"uid": "v"}], [0.1, 0.9], ["v"], np.array([[0.1, 0.05, 0.85]]), opts
    )
    assert not filtered["lines"] and filtered["visibleSeams"][0]["id"] == actions[0]["lineId"]
