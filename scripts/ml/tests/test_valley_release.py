"""Constraints on learning and drawing valleys inside a pitched face."""

from copy import deepcopy

import numpy as np
import pytest
from PIL import Image
from scripts.ml import roof_valley_release as model
from shapely.geometry import LineString, box

G = 0.125
SHAPE = box(0, 0, 80, 80)


def graph():
    return dict(
        source="aerial",
        roofForm={"family": "pitched"},
        lines=[],
        roofFaces=[dict(id="a", ring=list(SHAPE.exterior.coords))],
        visibleSeams=[],
    )


@pytest.mark.parametrize(
    "flags",
    [
        dict(canopyEave=dict(cornerFit=dict(extendedM=1.66))),
        dict(roofForm=dict(family="low-slope")),
        dict(roofForm=dict(family="mixed")),
        dict(geometry_reviewed=True),
        dict(lines=[dict(source="human")]),
        dict(lines=[dict(source="reviewer")]),
        dict(lines=[dict(heightSource="survey")]),
        dict(valleyLayouts={"method": "crossing gables"}),
        dict(valleyRelease={"version": "existing"}),
    ],
)
def test_leave_protected_roofs_and_corners_alone(flags):
    original = {**graph(), **flags}
    assert model.revise(original, None, SHAPE, G) is original


def test_endpoint_roundoff_cannot_enable_a_crossing(monkeypatch):
    b = graph()
    b["lines"] = [dict(id="crest", points=[[0, 40], [80, 40]], kind="ridge")]

    def attach(b, p, *args):
        return {**b, "lines": [*b["lines"], dict(points=p.tolist(), kind="valley")]}

    monkeypatch.setattr(model.parent.previous, "attach", attach)
    short = model.place(b, SHAPE, G, np.array([[0.0, 0.0], [40.0, 40.000003]]), 0.9)
    line = LineString(short["lines"][-1]["points"])
    ridge = LineString(b["lines"][0]["points"])
    assert line.distance(ridge) * G < 1e-6 and not line.crosses(ridge)
    for points in (
        [[0.0, 0.0], [41.0, 41.0]],
        [[20.0, 40.0], [40.0, 40.0]],
        [[0.0, 0.0], [83.0, 38.0]],
    ):
        assert model.place(b, SHAPE, G, np.array(points), 0.9) is None


def test_release_draws_once_and_keeps_face_pending():
    b = graph()
    saved = deepcopy(b)
    p = np.array([[[0.0, 0.0], [4.0, 4.0]], [[0.03, 0.03], [4.0, 4.0]]])
    x = np.zeros((2, 83))
    x[:, 0] = np.linalg.norm(p[:, 1] - p[:, 0], axis=1)
    x[:, 1] = x[:, 4] = 1.0
    x[:, 5] = 2
    v = np.array([[0.03, 0.97, 0.0, 0.0]] * 2)
    opt = np.full(2, 0.97)
    w = dict(rank=np.zeros(27), intercept=8.0)
    a = model.apply(b, SHAPE, G, p, x, v, opt, w, 0.6)
    assert b == saved
    assert len(a["lines"]) == 1 and a["lines"][0]["kind"] == "valley"
    assert a["roofFaces"][0]["subdivisionPending"]
    assert model.revise(a, None, SHAPE, G) is a


def test_stop_cannot_follow_only_a_short_fragment():
    q = dict(length=4.0, eave=0.0, junction=0.3, weak=0.5, crease=1.0, retained=1.0, role=0.9)
    assert model.grounded(q)
    assert not model.grounded({**q, "retained": 0.85})
    assert not model.grounded({**q, "eave": 2.5})
    assert not model.grounded({**q, "junction": 4.0})


def test_supported_crest_protects_faint_valley():
    b = graph()
    b["lines"] = [
        dict(id=str(i), points=points, kind=kind, source="pitched layout for review")
        for i, (kind, points) in enumerate(
            [
                ("valley", [[0, 0], [24, 24]]),
                ("ridge", [[24, 24], [56, 24]]),
                ("valley", [[80, 80], [64, 64]]),
            ]
        )
    ]
    p = np.array([[[3.0, 3.0], [7.0, 3.0]], [[0.0, 9.0], [4.0, 6.0]]])
    x = np.zeros((2, 83))
    x[:, 4] = 1.0
    v = np.eye(4)[[3, 1]]
    assert not model.uncertain(b, G, p, x, v, np.zeros(2))
    hold = model.uncertain(b, G, p, x, v, np.array([0.01, 0.96]))
    assert set(hold) == {"2"}


def test_registered_photo_and_geometry_scores_are_finite():
    card, w = model.registered()
    assert not set(card["placement"]["tiles"]) & set(card["train"]["tiles"])
    p = np.array([[[2.0, 3.0], [7.0, 6.0]], [[7.0, 6.0], [9.0, 2.0]]])
    x = np.ones((2, 83))
    im = Image.new("RGB", (80, 80), "gray")
    optical = model.strip(im, G, p)
    np.testing.assert_allclose(optical, 0.0)
    feats = model.features(im, G, p, x, model.parent.previous.context(p, x))
    assert feats.shape[1] == card["train"]["features"]
    probs = model.probability(feats, w)
    assert ((probs >= 0) & (probs <= 1)).all()


def test_different_start_length_does_not_resurrect_a_clipped_run():
    first = dict(line=[[0.0, 0.0], [4.0, 4.0]], photo=0.85, role=0.9, retained=0.85, index=8)
    twin = {**first, "line": [[4.0, 4.0], [0.02, 0.03]], "index": 3, "retained": 0.96, "role": 0.8}
    separate = {**twin, "line": [[4.0, 4.0], [0.04, 1.0]], "index": 5}
    independent = {
        **twin,
        "line": [[4.0, 4.0], [0.04, 0.02]],
        "index": 6,
        "photo": 0.98,
        "role": 0.98,
    }
    assert model.clipped_variants([first, twin, separate, independent]) == {3, 8}
    assert not model.clipped_variants([twin, separate])
