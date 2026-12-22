"""Preserve blind inference, physical clipping and the exact published ridge edit."""

import hashlib
import json

import numpy as np
from PIL import Image
from scripts.ml import ridge_position as position
from scripts.ml import roof_ridge_spans as model
from shapely.geometry import LineString, box


def test_wing_needs_interior_junction_and_native_contrast():
    roof = box(10, 10, 110, 60)
    photo = Image.new("RGB", (125, 75), (105, 105, 105))
    base = dict(lines=[], apexes=[], reviewCrests={"lines": [], "apexes": []})
    assert model.evidence(photo, roof, 0.15, None, base) is None
    base["apexes"] = [dict(point=[55, 35])]
    assert model.evidence(photo, roof, 0.15, None, base) is None


def test_registered_span_ends_preserve_the_courtyard():
    roof = box(0, 0, 20, 10).difference(box(9, 3, 11, 7))
    line = np.array([[[1, 2.6], [19, 2.6]]])
    native = np.zeros(
        (1, len(model.SHAPE_FEATURES) + len(model.SPAN_TYPES) + len(model.PROFILE_FEATURES))
    )
    points = [dict(point=[4, 3.3]), dict(point=[16, 3.3])]
    clipped = model.registered_spans(line, native, roof, 1, dict(lines=[], apexes=points))
    assert clipped is not None
    assert all(roof.covers(LineString(p)) for p in clipped[0])
    assert not any(p[:, 0].min() < 9 and p[:, 0].max() > 11 for p in clipped[0])


def test_only_ridge_hypotheses_change_in_both_drawings():
    def line(kind, xy, id):
        return dict(kind=kind, points=xy, id=id, score=0.8)

    v = line("valley", [[4, 1], [4, 6]], "valley")
    h = line("hip", [[6, 6], [10, 10]], "review-hip")
    r = line("ridge", [[0, 5], [4, 5]], "weak-ridge")
    base = dict(lines=[v], apexes=[], reviewCrests=dict(lines=[v, h, r], apexes=[]))
    ranked = [(0.9, np.array([[0, 5], [4, 5.1]])), (0.7, np.array([[6, 5], [12, 5.1]]))]
    result = model.drawing(
        base,
        ranked,
        1,
        dict(
            threshold=0.8,
            reviewThreshold=0.65,
            limit=3,
            reviewLimit=3,
            checkpointSha256="synthetic",
        ),
    )
    assert result["lines"][0] == v and result["apexes"] == []
    review = result["reviewCrests"]["lines"]
    assert [p for p in review if p["kind"] != "ridge"] == [v, h]
    assert [p["id"] for p in review if p["kind"] == "ridge"] == ["wing-ridge-1", "wing-ridge-2"]
    assert base["reviewCrests"]["lines"] == [v, h, r]


def test_position_observation_is_reversal_equivariant():
    roof = box(4, 4, 104, 54)
    pixels = np.full((60, 110, 3), 50, np.uint8)
    pixels[25:29, 10:90] = 190
    photo = Image.fromarray(pixels)
    p = [(15, 25), (85, 25)]
    nodes = np.array([[16.1, 27], [84, 26]], float)
    rows = [dict(id="a", kind="ridge", points=p), dict(id="b", kind="ridge", points=p[::-1])]
    data = position.observations(photo, roof, 0.18, rows, nodes)
    new = position.move(roof, 0.18, rows, data, np.array([0.4, 0.1, 0.1, 0.1, 0.35, 0.25]), 1)
    assert new[0]["points"] != p
    np.testing.assert_allclose(new[0]["points"], new[1]["points"][::-1], atol=1e-4)


def test_published_tensors_match_inference_and_only_touch_the_ridge_filter():
    import torch

    card, w = model.registered(model.REGISTRATION.read_bytes())
    before = json.loads(model.parent.REGISTRATION.read_bytes())

    def pack(c):
        path = model.REGISTRATION.with_name(c["trainingFile"])
        assert hashlib.sha256(path.read_bytes()).hexdigest() == c["trainingFileSha256"]
        return torch.load(path, weights_only=True, map_location="cpu")

    old, new = pack(before), pack(card)
    ridge = model.parent.ROWS[0]
    for k, tensor in old["state"].items():
        edited = new["state"][k]
        if k in ("head.weight", "head.bias"):
            different = (tensor != edited).reshape(tensor.shape[0], -1)
            assert torch.nonzero(different.any(1)).flatten().tolist() == [ridge]
        else:
            assert torch.equal(tensor, edited)
    np.testing.assert_array_equal(new["state"]["head.weight"][ridge, :, 0, 0], w["weight"][:28])
    assert float(new["state"]["head.bias"][ridge]) == float(w["bias"])
    np.testing.assert_array_equal(new["wingRidgeContext"], w["weight"][28:])
    np.testing.assert_array_equal(new["wingRidgePosition"], w["position"])
