"""Protect photographed roof corners, adjoining crests and evaluation provenance."""

from copy import deepcopy

import numpy as np
import pytest
from PIL import Image, ImageDraw
from scripts.ml import roof_eave_intersection as corner
from scripts.ml import roof_valley_choices as model
from shapely.geometry import Polygon, box


def layout():
    return dict(
        source="aerial",
        roofForm={"family": "pitched"},
        lines=[],
        visibleSeams=[],
        faceAudit={"status": "needs review"},
        roofFaces=[],
    )


def bevel(*, visible=False, reverse=False, offset=0):
    ring = [[30, 25], [30, 160], [145, 160], [165, 140], [165, 25]]
    if reverse:
        ring.reverse()
    ring = ring[offset:] + ring[:offset]
    image = Image.new("RGB", (195, 190), "#232c26")
    if visible:
        ImageDraw.Draw(image).polygon([tuple(t) for t in ring], fill="#d5d5da")
    else:
        ImageDraw.Draw(image).rectangle([30, 25, 165, 160], fill="#d5d5da")
    graph = layout()
    graph.update(
        canopyEave=dict(
            inferred=True, ring=ring, apex=[30, 160], inferredSpans=[[[30, 160], [65, 160]]]
        ),
        eaveKeypoints=dict(applied=True, ring=ring, corners=[]),
        lines=[
            dict(id="hip", kind="hip", points=[[120, 115], [155, 150]]),
            dict(id="val", kind="valley", points=[[30, 60], [85, 105]]),
        ],
    )
    return graph, image, Polygon(ring)


@pytest.mark.parametrize("reverse,offset", [(False, 0), (True, 0), (False, 3), (True, 2)])
def test_intersect_eaves_and_continue_the_same_hip(reverse, offset):
    graph, photo, roof = bevel(reverse=reverse, offset=offset)
    saved = deepcopy(graph)
    result = corner.refine(graph, photo, roof, 0.1)
    assert saved == graph
    eave = result["canopyEave"]
    assert eave["cornerFit"]["point"] == [165, 160]
    assert eave["apex"] == [30, 160] and len(eave["inferredSpans"]) == 3
    assert result["lines"][0]["points"] == [[120, 115], [165, 160]]
    assert result["lines"][1] == graph["lines"][1]
    assert result["eaveKeypoints"]["ring"] == eave["ring"]
    assert len(eave["ring"]) == len(result["eaveKeypoints"]["corners"]) == 4
    assert corner.refine(result, photo, Polygon(eave["ring"]), 0.1) is result


@pytest.mark.parametrize(
    "reason",
    [
        "chamfer",
        "no evidence",
        "no hip",
        "wrong heading",
        "two joins",
        "locked",
        "faces",
        "human",
        "flat",
        "terrace",
    ],
)
def test_do_not_invent_a_corner(reason):
    graph, photo, roof = bevel(visible=reason == "chamfer")
    if reason == "no evidence":
        photo = Image.new("RGB", photo.size)
    if reason == "no hip":
        graph["lines"].pop(0)
    if reason == "wrong heading":
        graph["lines"][0]["points"][0] = [80, 150]
    if reason == "two joins":
        graph["lines"].append(dict(id="b", kind="ridge", points=[[120, 145], [155, 150]]))
    if reason == "locked":
        graph["eaveKeypoints"]["locked"] = True
    if reason == "faces":
        graph["roofFaces"] = [{"ring": graph["canopyEave"]["ring"]}]
    if reason == "human":
        graph["lines"][1]["source"] = "human"
    if reason == "flat":
        graph["roofForm"]["family"] = "low-slope"
    if reason == "terrace":
        graph["terraceSteps"] = [{"id": "step"}]
    assert corner.refine(graph, photo, roof, 0.1) is graph


def test_end_at_first_ridge_instead_of_rejecting_leg_or_crossing():
    graph = layout()
    graph["roofFaces"] = [
        dict(id="north", ring=list(box(0, 0, 100, 50).exterior.coords)),
        dict(id="south", ring=list(box(0, 50, 100, 100).exterior.coords)),
    ]
    graph["lines"] = [dict(id="crest", kind="ridge", points=[[0, 50], [100, 50]])]
    roof = box(0, 0, 100, 100)
    a = np.array([[0.5, 0], [5.9, 5.4]])
    after = model.attach(graph, a, roof, 0.1, 0.91)
    assert after["lines"][-1]["points"] == [[5, 0], [55, 50]]
    assert after["roofFaces"][0]["subdivisionPending"]
    assert graph["lines"] == after["lines"][:-1]
    assert model.attach(graph, np.array([[0.5, 0], [8.5, 8]]), roof, 0.1, 0.91) is None
    assert model.attach(after, a, roof, 0.1, 0.91) is None


def test_consistent_gradient_protects_occluded_valley():
    graph = layout()
    old = [
        dict(
            id="crease",
            kind="valley",
            source="pitched layout for review",
            points=[[10, 20], [90, 60]],
        )
    ]
    graph["lines"] = old
    x = np.zeros((1, 83))
    x[0, [27, 41, 39, 53]] = 30
    bank = np.array([old[0]["points"]]) * 0.1, x, 0
    args = (
        box(0, 0, 100, 100),
        0.1,
        bank,
        np.array([[0.01, 0]]),
        old,
        model.registered()[0]["policy"],
    )
    assert model.apply(graph, *args) is graph
    x[0, [27, 41, 39, 53]] = 0
    result = model.apply(graph, *args)
    assert not result["lines"] and result["visibleSeams"][0]["reviewOnly"]
    assert result["visibleSeams"][0]["points"] == old[0]["points"]
    old[0]["source"] = "human"
    assert model.apply(graph, *args) is graph


def test_one_choice_per_run_and_no_parallel_copies():
    graph = layout()
    p = np.array([[[0.0, 2.0], [5.0, 7.0]], [[0.0, 2.0], [5.1, 7.1]]])
    x = np.zeros((2, 83))
    x[:, [0, 1, 3, 4, 5, 8]] = [7, 1, 4, 0.95, 2.2, -0.3]
    s = np.array([[0.9, 0.85], [0.89, 0.76]])
    roof = box(0, 0, 100, 100)
    policy = model.registered()[0]["policy"]
    assert model.apply(graph, roof, 0.1, (p[:1], x[:1], 1), s[:1], [], policy) is graph
    result = model.apply(graph, roof, 0.1, (p, x, 2), s, [], policy)
    assert len(result["lines"]) == 1
    assert result["lines"][0]["points"] == [[0, 20], [50, 70]]
    assert model.apply(result, roof, 0.1, (p, x, 2), s, [], policy) is result
    graph["lines"] = [dict(id="n", kind="hip", points=[[0, 23], [50, 73]])]
    assert model.apply(graph, roof, 0.1, (p, x, 2), s, [], policy) is graph


def test_disjoint_registered_model_and_finite_reversed_support():
    card, head = model.registered()
    assert set(card["training"]["train"]["tiles"]).isdisjoint(
        card["training"]["calibration"]["tiles"]
    )
    assert len(card["policy"]["endWeights"]) == 18
    p = np.array([[[0, 0], [3, 3]], [[3, 3], [0, 0]], [[6, 0], [3, 3]]], dtype=float)
    x = np.zeros((3, 83))
    x[:, 0] = np.sqrt(18)
    x[:, 4] = 1
    z = model.context(p, x)
    assert z.shape[1] == card["features"]
    assert np.allclose(z[0], z[1]) and np.isfinite(z).all()
    assert np.all(np.isfinite(model.scores((p, x, 3), head)))
