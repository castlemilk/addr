"""Regression checks for an interior crossbar and real perpendicular roof junctions."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from scripts.ml import ridge_crossings as model
from shapely.geometry import Polygon, box


def line(name, a, b):
    return dict(id=name, kind="ridge", points=[a, b])


def test_interior_cross_is_frame_order_and_direction_independent():
    a = np.array([[0.0, 0.0], [100.0, 0.0]])
    b = np.array([[55.0, -26.0], [55.0, 18.0]])
    for x, y in ((a, b), (a[::-1], b), (a, b[::-1]), (b, a)):
        np.testing.assert_allclose(model.interior_cross(x, y, 0.10), [55, 0])
    assert model.interior_cross(a, np.array([[55, 0], [55, 26]]), 0.1) is None
    assert model.interior_cross(a, np.array([[55, -3], [55, 28]]), 0.1) is None
    assert model.interior_cross(a, np.array([[108, -26], [108, 18]]), 0.1) is None
    assert model.interior_cross(a, a + [0, 1], 0.1) is None


def test_arbitration_keeps_anchored_or_visually_supported_branches():
    bar = line("bar", [45, 30], [45, 72])
    host = line("backbone", [10, 55], [100, 55])
    q = np.array([45.0, 55.0])
    weak = np.array([4.2, 1.5, 0, 0, 0.19, 0.32, 0.28, 0.04, 0.05, 0.0])
    strong = np.array([9.0, 0, 1, 2, 0.56, 0.66, 0.60, 0.07, 0.09, 0.0])
    card = dict(
        weights=np.zeros(len(model.FEATURES)), bias=6.0, threshold=0.8, maxArm=0.50, margin=0.08
    )

    def resolve(a, b):
        return model.decisions([(bar, host, q, a, b)], card)

    assert list(resolve(weak, strong)) == ["bar"]
    anchored = weak.copy()
    anchored[3] = 2
    assert not resolve(anchored, strong)
    eave = weak.copy()
    eave[2:4] = 1
    assert not resolve(eave, strong)
    partly_real = weak.copy()
    partly_real[model.STRONG] = 0.78
    assert not resolve(partly_real, strong)
    dangling = strong.copy()
    dangling[3] = 1
    assert not resolve(weak, dangling)
    assert not resolve(strong, strong)
    partial = weak.copy()
    partial[-1] = 0.38
    assert not resolve(partial, strong)


def test_visible_continuation_on_one_arm_protects_the_crossbar():
    p = np.array([[10.0, 50.0], [100.0, 50.0]])
    q = np.array([45.0, 50.0])
    parallel = np.array([[[51.0, 52.0], [80.0, 52.0]]])
    transverse = np.array([[[45.0, 20.0], [45.0, 70.0]]])
    assert model.corroboration(p, q, parallel, 0.1) > 0.45
    assert model.corroboration(p[::-1], q, parallel[:, ::-1], 0.1) == model.corroboration(
        p, q, parallel, 0.1
    )
    assert model.corroboration(p, q, transverse, 0.1) == 0.0


def test_protect_a_crossing_with_an_apex_and_a_courtyard_between_arms():
    photo = Image.new("RGB", (120, 100), "#999999")
    a = line("first", [10, 50], [110, 50])
    b = line("second", [50, 20], [50, 80])
    frame = model.Aerial(photo, box(5, 5, 115, 95), 0.1)
    assert not model.interactions(frame, dict(lines=[a, b], apexes=[dict(point=[51, 51])]), {})
    cut = box(5, 5, 115, 95).difference(box(48, 47, 53, 52))
    frame = model.Aerial(photo, cut, 0.1)
    assert not model.interactions(frame, dict(lines=[a, b], apexes=[]), {})


def test_published_model_removes_only_the_reported_cambridge_crossbar():
    root = Path(__file__).resolve().parents[3] / "docs/mooroolbark-residential"
    c = json.loads((root / "cambridge-hips/detector-input.json").read_bytes())
    p = root / "cambridge-hips/original.png"
    assert hashlib.sha256(p.read_bytes()).hexdigest() == c["sourceSha256"]
    with Image.open(p) as img:
        got = model.predict(
            img.convert("RGB"), Polygon(c["eave"]["ring"], c["eave"]["holes"]), c["gsd"]
        )
    before = json.loads((root / "roof-line-continuity-v12/cambridge.json").read_bytes())["after"]
    assert got["lines"] == before["lines"]
    before_layer = before["reviewCrests"]
    after = got["reviewCrests"]
    assert after["lines"] == [r for r in before_layer["lines"] if r["id"] != "wing-ridge-2"]
    assert [(r["line"], r["kept"]) for r in after["crossingChecks"]] == [
        ("wing-ridge-2", "wing-ridge-3")
    ]
    assert after["apexes"] == before_layer["apexes"]
    card = json.loads(model.REGISTRATION.read_bytes())
    assert card["sourceSha256"] == hashlib.sha256(Path(model.__file__).read_bytes()).hexdigest()
    with pytest.raises(ValueError):
        model.registered(
            json.dumps({**card, "bias": card["bias"] + 1}).encode(),
            model.parent.REGISTRATION.read_bytes(),
        )
