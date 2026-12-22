import json
from copy import deepcopy

from PIL import Image, ImageDraw
from scripts.ml import roof_valley_contacts as contacts
from scripts.ml import scene_registered_aerials as archive
from scripts.ml.fieldwork_roof_outline import fits_eave
from scripts.ml.roof_form_router import step_readers
from scripts.ml.roof_terrace_evidence import RoofImage
from shapely.geometry import LineString, Polygon
from shapely.ops import polygonize, unary_union

G = 0.1
ROOF = Polygon([(10, 10), (150, 10), (150, 150), (65, 150), (65, 110), (10, 110)])
OUTLET, FORK = [65, 110], [107, 62]


def drawing():
    return dict(
        source="aerial",
        roofFaces=[],
        visibleSeams=[],
        apexes=[dict(point=FORK)],
        faceAudit=dict(status="needs review", uncertainBoundaries=0, openFolds=0),
        lines=[
            dict(id="v", kind="valley", points=[OUTLET, FORK]),
            dict(id="r", kind="ridge", points=[[10, 62], FORK]),
            dict(id="h", kind="hip", points=[FORK, [150, 10]]),
        ],
    )


def photo(tone=120, *, real=False, tree=False):
    im = Image.new("RGB", (170, 165), (tone, tone, tone))
    d = ImageDraw.Draw(im)
    d.polygon([(63, 110), (63, 70), (66, 70), (66, 110)], fill="#eaeaea")
    if real:
        d.line([tuple(OUTLET), tuple(FORK)], fill="#4e4e4e", width=3)
    if tree:
        d.ellipse((74, 65, 112, 100), fill="#276532")
    return im


def readers(a, *others):
    optics = dict(image=a, views=others, origin=(0, 0), factor=1)
    return step_readers(RoofImage(a, ROOF, G), a, ROOF, G, optics)


def test_two_captures_withhold_one_branch_preserving_the_fork_and_measured_seam_extent():
    graph, views = drawing(), readers(photo(), photo(135))
    revised = contacts.revise(graph, views, ROOF, G)
    assert revised["lines"] == graph["lines"][1:] and revised["apexes"] == graph["apexes"]
    (check,) = revised["valleyContactCheck"]["checks"]
    assert check["decision"] == "withheld" and check["junction"] == FORK and check["ridgeId"] == "r"
    (seam,) = revised["visibleSeams"]
    assert seam["kind"] == "unclassified" and seam["points"][0] == OUTLET
    assert seam["points"][1][0] == OUTLET[0] and 68 <= seam["points"][1][1] <= 78
    assert contacts.revise(revised, views, ROOF, G) == revised


def test_a_second_independent_view_is_required_and_can_resolve_a_previous_review():
    graph = drawing()
    a = photo()
    single = contacts.revise(graph, readers(a, a.copy()), ROOF, G)
    assert single["lines"] == graph["lines"] and not single["visibleSeams"]
    assert single["valleyContactCheck"]["checks"][0]["decision"] == "review"
    views = readers(a, photo(130))
    assert contacts.revise(single, views, ROOF, G) == contacts.revise(graph, views, ROOF, G)
    for contrary in (photo(135, real=True), photo(135, tree=True)):
        assert contacts.revise(single, readers(a, contrary), ROOF, G) == graph


def test_crossing_another_fold_or_a_hole_is_invalid_and_measured_lines_are_protected():
    graph, views = drawing(), readers(photo(), photo(135))
    crossing = deepcopy(graph)
    crossing["lines"].append(dict(id="t", kind="hip", points=[[20, 84], [65, 84]]))
    assert contacts.revise(crossing, views, ROOF, G) == crossing
    hole = Polygon(ROOF.exterior, [[(63, 82), (67, 82), (67, 88), (63, 88)]])
    assert contacts.revise(graph, views, hole, G) == graph
    for protected in (
        {**graph, "heightSource": {"source": "survey"}},
        {**graph, "source": "reviewer"},
    ):
        assert contacts.revise(protected, views, ROOF, G) == protected


def test_a_complete_graph_merges_only_the_two_faces_of_the_withdrawn_valley():
    graph = drawing()
    folds = [LineString(q["points"]) for q in graph["lines"]]
    faces = list(polygonize(unary_union([ROOF.boundary, *folds])))
    graph["roofFaces"] = [
        dict(id=str(i), ring=list(f.exterior.coords), holes=[]) for i, f in enumerate(faces)
    ]
    for path, q in zip(folds, graph["lines"], strict=True):
        q["faces"] = [str(i) for i, f in enumerate(faces) if f.boundary.covers(path)]
    graph["faceAudit"]["status"] = "segmented"
    assert fits_eave(graph, ROOF, G)
    result = contacts.revise(graph, readers(photo(), photo(130)), ROOF, G)
    assert fits_eave(result, ROOF, G)
    assert len(result["roofFaces"]) == len(faces) - 1
    assert [q["points"] for q in result["lines"]] == [q["points"] for q in graph["lines"][1:]]


def test_registered_pair_survives_partial_reads_and_remains_bound_to_its_frame(
    tmp_path, monkeypatch
):
    primary, peer = photo(), photo(135)
    source = dict(image_sha256="source", region=dict(bounds=[0, 0, 1, 1]))

    def acquire(*args, optics, **kwargs):
        optics.update(image=primary, views=[peer], origin=(0, 0), factor=1)
        return ROOF, dict(tiles=["first tile"], secondAerial=dict(tiles=["second tile"]))

    monkeypatch.setattr(archive.query_small_eaves, "blind", acquire)
    assert archive.for_scene(tmp_path, source, primary, ROOF, G)["views"] == [peer]

    def missing(*args, **kwargs):
        raise OSError("archive unavailable")

    monkeypatch.setattr(archive.query_small_eaves, "blind", missing)
    restored = archive.for_scene(tmp_path, source, primary, ROOF, G)
    assert restored["views"][0].tobytes() == peer.tobytes()
    assert not archive.for_scene(tmp_path, {**source, "image_sha256": "new"}, primary, ROOF, G)
    assert not archive.for_scene(tmp_path, source, primary, ROOF.buffer(1), G)

    def changed(*args, optics, **kwargs):
        optics.update(image=photo(155), views=[], origin=(0, 0), factor=1)
        return ROOF, {}

    monkeypatch.setattr(archive.query_small_eaves, "blind", changed)
    assert not archive.for_scene(tmp_path, source, primary, ROOF, G)["views"]
    monkeypatch.setattr(archive.query_small_eaves, "blind", missing)
    (cache,) = tmp_path.rglob("*.json")
    tampered = json.loads(cache.read_bytes())
    tampered["origin"] = [1, 2]
    cache.write_text(json.dumps(tampered))
    assert not archive.for_scene(tmp_path, source, primary, ROOF, G)
    monkeypatch.setattr(archive.query_small_eaves, "blind", acquire)
    archive.for_scene(tmp_path, source, primary, ROOF, G)
    monkeypatch.setattr(archive.query_small_eaves, "blind", missing)
    assert (
        archive.for_scene(tmp_path, source, primary, ROOF, G)["views"][0].tobytes()
        == peer.tobytes()
    )
