from copy import deepcopy

import numpy as np
from PIL import Image, ImageDraw
from scripts.ml import roof_junction_completion as model
from shapely import union_all
from shapely.geometry import LineString, Polygon, box


def faces(graph):
    return {f["id"]: Polygon(f["ring"], f["holes"]) for f in graph["roofFaces"]}


def test_stepped_footprint_preserves_its_perimeter_and_assigns_two_faces_to_every_fold():
    g = 0.12
    roof = Polygon(
        [
            (20, 20),
            (60, 20),
            (110, 20),
            (110, 55),
            (143, 55),
            (143, 105),
            (110, 105),
            (110, 194),
            (20, 194),
        ]
    )
    aerial = Image.new("RGB", (180, 220), "#676767")
    layout, xy, graph, *_ = model.geometry.candidate(aerial, roof, g)
    assert len(layout.rings) == 8
    assert {q["kind"] for q in graph["lines"]} == {"hip", "ridge", "valley"}
    assert sum(k == "valley" for k in layout.kinds) == 2
    cells = faces(graph)
    assert union_all(list(cells.values())).symmetric_difference(roof).area * g**2 < 1e-6
    assert any([60, 20] in f["ring"] for f in graph["roofFaces"])
    for q in graph["lines"]:
        path = LineString(q["points"])
        assert len(set(q["faces"])) == 2
        assert all(path.difference(cells[i].boundary.buffer(0.001)).is_empty for i in q["faces"])
        assert sum(set(q["faces"]) == set(other["faces"]) for other in graph["lines"]) == 1
    np.testing.assert_allclose(xy[: len(layout.rings)], layout.xy[: len(layout.rings)])
    courtyard = Polygon(roof.exterior, [box(40, 45, 60, 75).exterior.coords])
    assert model.geometry.candidate(aerial, courtyard, g) is None


def hip_cap_fixture():
    g = 0.1
    roof = box(20, 20, 100, 175)
    shape = model.geometry.hypothesis(roof, g)
    graph = shape.drawing(shape.xy, g)
    image = Image.new("RGB", (125, 200), "#565656")
    colors = ("#76909a", "#526874", "#686968", "#696472")
    painter = ImageDraw.Draw(image)
    for f, color in zip(graph["roofFaces"], colors, strict=True):
        painter.polygon([tuple(p) for p in f["ring"]], fill=color)
    missing = next(q for q in graph["lines"] if [100.0, 175.0] in q["points"])
    graph["lines"] = [q for q in graph["lines"] if q is not missing]
    graph["visibleSeams"] = [{**missing, "kind": "unclassified"}]
    return image, roof, g, graph, missing


def test_terminal_ridge_and_opposite_hip_only_restore_a_photographed_shared_edge():
    im, roof, g, base, missed = hip_cap_fixture()
    # Give the faint hip in the fixture an unbroken narrow highlight at source resolution.
    ImageDraw.Draw(im).line([tuple(p) for p in missed["points"]], fill="#c4bbae", width=2)
    original = deepcopy(base)
    trial = model.geometry.candidate(im, roof, g)
    options = model.face_edges.proposals(im, roof, g, base, None, trial, model.proximity)
    assert len(options) == 1
    q, optical = options[0]
    assert q["kind"] == "hip" and np.isfinite(optical).all()
    assert set(q["faces"]) == set(missed["faces"])
    assert LineString(q["points"]).equals(LineString(missed["points"]))
    changed = model.face_edges.extend(base, [q], g)
    assert (
        changed["roofFaces"] == base["roofFaces"]
        and len(changed["lines"]) == len(base["lines"]) + 1
    )
    assert changed["visibleSeams"] == [] and base == original
    assert not model.face_edges.proposals(im, roof, g, changed, None, trial, model.proximity)
    blank = Image.new("RGB", im.size, "#777777")
    assert not model.face_edges.proposals(blank, roof, g, base, None, trial, model.proximity)
    # A painted diagonal alone cannot change a roof whose fitted faces never meet along it.
    no_faces = {**base, "roofFaces": base["roofFaces"][:1]}
    assert not model.face_edges.proposals(im, roof, g, no_faces, None, trial, model.proximity)


def test_faint_hip_needs_both_photographic_evidence_and_an_anchored_ridge_end():
    # Eight image-supported arms share two hips and a crest with the prior drawing.
    edges = np.array([[0, 8], [1, 8], [8, 9], [2, 9], [3, 9], [4, 10], [5, 10], [6, 10]])
    present = np.array([1, 0, 1, 1, 0, 0, 0, 0])
    optical = np.tile([0.9, 0.4, 0.7, 0.03, 0, 0.1, 0.1], (8, 1))
    optical[1] = [0.61, 0.15, 0.36, 0.02, 0, 0.05, -0.15]
    info = dict(
        edges=edges,
        outer=8,
        types=np.array([1, 1, 0, 1, 1, 1, 2, 2]),
        lengths=np.full(8, 3.0),
        oldLength=np.array([3.0, 3.0, 3.0]),
        oldSupport=np.ones(3),
        incumbent=1.0,
        slope=None,
        present=present,
        optical=optical,
        angles=np.array([[1, 0], [0, 1], [1, 0], [0, 1], [1, 0], [0, 1], [1, 0], [0, 1]]),
    )
    scores = np.where(present, 0.85, 0.20)
    rule = dict(backbone=0.6, layout=0.94, line=0.72, anchor=0.58)
    assert model.selection(info, scores, rule)[1]
    isolated = edges.copy()
    isolated[1] = [1, 10]
    assert not model.selection({**info, "edges": isolated}, scores, rule)[1]
    blank = optical.copy()
    blank[1, :] = 0
    assert not model.selection({**info, "optical": blank}, scores, rule)[1]
