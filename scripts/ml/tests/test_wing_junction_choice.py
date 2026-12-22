import numpy as np
from PIL import Image
from scripts.ml import wing_junction_choice as model
from scripts.ml.roof_terrace_evidence import RoofImage
from shapely.geometry import box


def test_two_end_adjustment_round_trips_in_either_direction():
    paths = np.array([[[2.0, 6.0], [8.0, 2.0]], [[4.0, 1.0], [4.0, 10.0]]])
    targets = paths + np.array([[[0.3, -0.5], [-0.4, 0.7]], [[-0.2, 1.0], [0.5, 0.3]]])
    for p, t in ((paths, targets), (paths[:, ::-1], targets[:, ::-1])):
        np.testing.assert_allclose(model.adjusted(p, model.offsets(p, t)), t)


def test_reversing_an_image_strip_reads_the_same_crease_and_both_junctions():
    data = np.random.default_rng(530).integers(0, 256, size=(88, 96, 3), dtype=np.uint8)
    view = RoofImage(Image.fromarray(data), box(21, 12, 84, 74), 0.1)
    paths = np.array([[[2.1, 4.1], [6.9, 4.8]]])
    a = model.strips(view, paths)
    b = model.strips(view, paths[:, ::-1])[:, ::-1, ::-1]
    np.testing.assert_allclose(a, b, atol=2)
    assert a.shape == (1, 24, 40, 4) and np.ptp(a[..., 3]) > 0


def test_correct_junction_can_win_after_crease_gate_without_accepting_a_parallel():
    shape = box(0, 0, 100, 100)
    g = 0.1
    paths = np.array([[[2.0, 2.0], [6.0, 3.4]], [[2.0, 2.0], [6.0, 3.0]], [[2.0, 4.0], [6.0, 5.0]]])
    graph = dict(lines=[], roofFaces=[], faceAudit={"status": "needs review"})
    context = (shape, paths, [], np.zeros((3, 58)))
    confidence = np.array([0.7, 0.43, 0.43])
    placement = np.array([0.42, 0.88, 0.91])
    opts = dict(capture="single", add=0.6, keep=0.6, withdraw=0)
    drawing, evidence = model.selection(
        graph,
        context,
        g,
        (paths, np.zeros((3, 72)), []),
        None,
        opts,
        legacy=(graph, {}),
        ranking=(confidence, placement, []),
    )
    assert [q["points"] for q in drawing["lines"]] == [(paths[1] / g).tolist()]
    assert (confidence >= evidence["gates"]).tolist() == [True, True, False]
    assert drawing["wingJunctionChoice"]["version"] == model.VERSION


def test_flat_roof_and_human_geometry_are_kept_before_any_model_call():
    shape = box(0, 0, 80, 80)
    for protected in (
        dict(roofForm={"family": "low-slope"}),
        dict(geometry_reviewed=True),
        dict(roofAttachments=[{"ring": list(shape.exterior.coords)}]),
    ):
        graph = dict(lines=[], **protected)
        assert model.revise(graph, shape, 0.12, [None]) is graph


def test_optical_agreement_requires_both_bearing_and_ends_on_the_same_crease():
    from scripts.ml import wing_crease_agreement as check

    scores = np.array([0.0, 0.04, 0.01])
    policy = dict(degrees=5.0, metres=0.55, contrast=4.0, use="colour edge")
    assert check.decide((1, 2, 2.0, 0.32, 8.0), scores, 0.14, policy) == 2
    assert check.decide((1, 2, 9.0, 0.32, 8.0), scores, 0.14, policy) == 0
    assert check.decide((1, 2, 2.0, 0.8, 8.0), scores, 0.14, policy) == 0
    assert check.decide((1, 2, 2.0, 0.32, 1.0), scores, 0.14, policy) == 0


def test_straight_fit_respects_the_surveyed_face_topology_before_reading_an_image():
    from scripts.ml import wing_crease_fit as fit

    q = dict(
        id="shared",
        kind="valley",
        source="aerial wing valley",
        points=[[0, 0], [5, 5]],
        faces=["f0", "f1"],
    )
    graph = dict(lines=[q])
    assert fit.apply(graph, box(0, 0, 9, 9), 0.15, []) is graph


def test_retention_only_reconsiders_a_previously_drawn_branch():
    from scripts.ml import wing_crease_confirmation as review

    graph = {"lines": []}
    settled = {"lines": [], "confirmedWingCreases": {"changes": [{"line": "earlier"}]}}
    assert model.revise(settled, box(0, 0, 80, 80), 0.12, [None]) is settled
    assert review.apply(graph, graph, [], box(0, 0, 20, 20), 0.1, [], True) is graph
    assert review.apply(graph, graph, [{}], box(0, 0, 20, 20), 0.1, [], False) is graph
