"""Geometry and provenance checks for the individual valley trial."""

from copy import deepcopy

import numpy as np
import pytest
from PIL import Image, ImageDraw
from scripts.ml import roof_interior_valleys as model
from scripts.ml import roof_return_boundary as front
from scripts.ml import valley_branch_pairs as joint
from shapely.geometry import Polygon, box


def partial():
    return dict(
        lines=[],
        source="aerial",
        roofForm={"family": "pitched"},
        visibleSeams=[],
        faceAudit={"status": "needs review"},
        roofFaces=[],
    )


def clipped(reverse=False):
    # A former outline uses one bevel from just above the projection down to
    # its outer wall, then erroneously continues back to the tree corner.
    ring = [[60, 20], [60, 62], [50, 77], [60, 170], [155, 170], [155, 20]]
    if reverse:
        ring = ring[::-1]
    photo = Image.new("RGB", (185, 195), "#292929")
    ImageDraw.Draw(photo).rectangle([50, 70, 140, 110], fill="#b7b7b7")
    before = partial()
    arms = [
        dict(id=str(i), points=[[80, 90], tip], kind="valley", source="paired valley on the aerial")
        for i, tip in enumerate([[60, 110], [60, 70]])
    ]
    before.update(
        lines=arms,
        canopyEave=dict(
            inferred=True,
            apex=[60, 170],
            ring=ring,
            holes=[],
            inferredSpans=[[[60, 170], [60, 140]], [[60, 170], [105, 170]]],
        ),
        eaveKeypoints=dict(applied=True, ring=ring, holes=[]),
        valleyForks=dict(added=deepcopy(arms), outletReview=[dict(id="0", extraM=0.9)]),
    )
    return before, photo, Polygon(ring)


@pytest.mark.parametrize("reverse", [False, True])
def test_two_outlets_and_fascia_give_a_box_and_perpendicular_tree_corner(reverse):
    graph, photo, roof = clipped(reverse)
    orig = deepcopy(graph)
    result = front.refine(graph, photo, roof, 0.1)
    assert graph == orig
    assert result is not graph
    edge = result["canopyEave"]
    assert edge["previousRing"] == orig["canopyEave"]["ring"]
    assert edge["returnFit"]["projectionM"] == pytest.approx(1.0, abs=0.16)
    assert edge["returnFit"]["widthM"] == pytest.approx(4.0, abs=0.15)
    assert Polygon(edge["ring"]).is_valid
    assert len(edge["ring"]) == 8
    assert result["valleyForks"]["outletReview"] == []
    assert {tuple(v["points"][-1]) for v in result["lines"]} == {
        tuple(edge["returnFit"]["corners"][i]) for i in [0, 3]
    }
    ring = np.asarray(edge["ring"])
    i = edge["ring"].index(edge["apex"])
    assert abs((ring[i - 1] - ring[i]) @ (ring[(i + 1) % len(ring)] - ring[i])) < 0.0003
    assert front.refine(result, photo, Polygon(ring), 0.1) is result


def test_no_guess_from_shape_alone_or_from_one_arm():
    graph, photo, roof = clipped()
    assert front.refine(graph, Image.new("RGB", photo.size), roof, 0.1) is graph
    graph["valleyForks"]["added"].pop()
    assert front.refine(graph, photo, roof, 0.1) is graph


@pytest.mark.parametrize(
    "protected",
    [
        dict(geometry_reviewed=True),
        dict(roof_line_edits=True),
        dict(source="reviewer"),
        dict(heightSource="survey"),
        dict(roofForm={"family": "low-slope"}),
        dict(roofAttachments=[{}]),
        dict(singlePlaneModel=True),
        dict(terraceSteps=[{}]),
        dict(singlePlaneReview=True),
    ],
)
def test_human_and_non_pitch_surfaces_stay_locked(protected):
    graph, photo, roof = clipped()
    graph.update(protected)
    assert front.refine(graph, photo, roof, 0.1) is graph
    assert not model.active(graph, roof, 0.1)


def test_parallel_segments_cannot_invent_a_junction():
    p = np.array([[[2.0, 5.0], [4.9, 5.0]], [[5.0, 5.2], [5.0, 8.0]]])
    x = np.ones((2, 83))
    x[:, 0] = np.linalg.norm(np.diff(p, axis=1), axis=2).ravel()
    ids, arms, features = joint.propose(p, x)
    assert ids.tolist() == [[0, 1]]
    np.testing.assert_allclose(arms[0, :, 0], [[5.0, 5.0], [5.0, 5.0]])
    assert np.isfinite(features).all()
    assert joint.propose(p[:, ::-1], x)[1].tolist() == arms.tolist()
    assert joint.propose(np.stack([p[0], p[0] + [0, 1]]), x) is None
    assert joint.propose(np.stack([p[0], p[1] + [3, 0]]), x) is None


def test_new_pair_is_atomic_on_crossing_and_keeps_other_joins():
    g = partial()
    g["lines"] = [dict(kind="ridge", id="r", points=[[10, 50], [90, 50]])]
    before = deepcopy(g)
    roof = box(0, 0, 100, 100)
    arms = np.array([[[3.0, 3.0], [1.0, 3.0]], [[3.0, 3.0], [3.0, 8.0]]])
    assert model.connect(g, arms, roof, 0.1, 0.9) is None
    assert g == before
    arms[1, 1] = [3.0, 5.0]
    joined = model.connect(g, arms, roof, 0.1, 0.9)
    assert len(joined["lines"]) == 3 and joined["lines"][0] == g["lines"][0]
    assert model.connect(joined, arms, roof, 0.1, 0.9) is None


def test_reflection_requires_both_visible_opposite_runs():
    graph = partial()
    graph["lines"].append(dict(kind="ridge", id="spine", points=[[0, 0], [100, 100]]))
    arms = np.array([[[5.0, 5.0], [5.0, 0.0]], [[5.0, 5.0], [10.0, 5.0]]])
    p = np.array([[[5.0, 5.1], [5.0, 9.0]], [[4.9, 5.0], [1.0, 5.0]]])
    roof = box(0, 0, 100, 100)
    x = np.ones((2, 83))
    assert model.crest_return(arms, graph, roof, 0.1, p, x, np.array([0.8, 0.02])) is None
    all_arms = model.crest_return(arms, graph, roof, 0.1, p, x, np.array([0.8, 0.4]))
    np.testing.assert_allclose(all_arms[2:, 1], [[5.0, 10.0], [0.0, 5.0]])
    assert np.all(all_arms[:, 0] == [5, 5])


def test_card_is_sealed_and_disjoint():
    card, head = model.registered()
    assert card["version"] == model.VERSION
    assert len(head["pair_roots"]) and len(head["roots"])
    for k, h in [("existing", "geometry"), ("continuation", "continuation"), ("joint", "joint")]:
        assert np.array_equal(head[h], list(card["edits"][k].values()))
    assert not set(card["training"]["train"]["tiles"]) & set(
        card["training"]["calibration"]["tiles"]
    )
    assert card["calibration"]["edited"]["demotedMatches"] == 0


def test_existing_seam_is_reviewable_and_cannot_shorten_a_recognised_channel():
    graph = partial()
    graph["lines"] = [
        dict(id=str(i), kind="valley", source=s, points=[[10, 10 + i], [30, 30 + i]])
        for i, s in enumerate(
            [
                "first valley from the aerial",
                "photographed pitch junction",
                "pitched layout for review",
            ]
        )
    ]
    card, head = model.registered()
    bank = np.ones((3, 2, 2)), np.zeros((3, 83)), 0
    result = model.selection(
        graph, box(0, 0, 100, 100), 0.1, bank, {**card["policy"], "reviewOpen": 1.0}, head
    )
    assert [v["id"] for v in result["lines"]] == ["0", "1"]
    assert result["visibleSeams"][0]["points"] == graph["lines"][2]["points"]
    assert result["visibleSeams"][0]["reviewOnly"]
    assert model.selection(result, box(0, 0, 100, 100), 0.1, bank, card["policy"], head) is result
