from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from scripts.ml import roof_valley_network as model
from scripts.ml import valley_span_agreement as spans
from shapely.geometry import box


def ridge():
    return dict(id="through", kind="ridge", points=[[10, 50], [90, 50]])


def test_valley_can_end_at_a_ridge_and_must_not_pass_through_or_repeat_it():
    old = [np.array(ridge()["points"], float)]
    candidate = np.array([[50, 20], [50, 50]], float)
    assert not model.conflict(candidate, old, 0.1)
    assert model.conflict(np.array([[50, 20], [50, 80]], float), old, 0.1)
    assert model.conflict(np.array([[85, 52], [30, 52]], float), old, 0.1)
    assert not model.conflict(np.array([[10, 35], [90, 35]], float), old, 0.1)


def test_both_layers_draw_the_right_typed_lines_on_their_own_graph():
    points = np.array([[[50, 20], [50, 50]], [[75, 25], [75, 50]], [[51, 51], [51, 20]]], float)
    base = dict(
        status="predicted",
        lines=[ridge()],
        apexes=[],
        reviewCrests=dict(lines=[ridge()], apexes=[]),
    )
    card = dict(
        automatic=0.9, review=0.7, automaticLimit=2, reviewLimit=3, checkpointSha256="example"
    )
    result = model.drawing(base, points, np.array([0.95, 0.75, 0.85]), 0.1, card)
    assert [r["id"] for r in result["lines"]] == ["through", "seam-valley-1"]
    assert [r["id"] for r in result["reviewCrests"]["lines"]] == [
        "through",
        "seam-valley-1",
        "seam-valley-2",
    ]
    assert all(r["kind"] == "valley" for r in result["reviewCrests"]["lines"][1:])
    assert base["lines"] == base["reviewCrests"]["lines"] == [ridge()]


def test_featureless_or_clipped_roof_does_not_generate_optical_valleys():
    image = Image.new("RGB", (128, 128), "#97989a")
    for roof in (box(20, 20, 110, 110), box(0, 0, 70, 80)):
        pts, x = model.observations(image, roof, 0.12)
        assert pts.shape == (0, 2, 2) and x.shape == (0, len(model.FEATURES))


def test_valley_weights_and_training_source_are_registered():
    import json

    registration = model.REGISTRATION.read_bytes()
    raw = model.parent.REGISTRATION.read_bytes()
    card, _ = model.registered(registration, raw)
    assert model.source_hash(Path(model.__file__)) == card["sourceSha256"]
    assert 0 < card["review"] <= card["automatic"] <= 1
    with pytest.raises(ValueError):
        model.registered(json.dumps({**card, "checkpointSha256": "0" * 64}).encode(), raw)


def test_disputed_short_valley_is_an_alternative_axis_on_the_review_layer(monkeypatch):
    from types import SimpleNamespace

    base = dict(id="v8", source="directValleyNet", kind="valley", points=[[9, 2], [9, 10]])
    new = dict(id="v13", source="opticalValleyNet", kind="valley", points=[[10, 4], [10, 7]])
    full = np.array([[10.0, 2.0], [10.0, 10.0]])
    monkeypatch.setattr(spans, "align", lambda *_: (full, 0.42))
    frame = SimpleNamespace(g=0.15)
    layer = dict(lines=[base, ridge(), new], apexes=[])
    auto = spans.resolve(frame, layer, 0.65, defer_from=0.2)
    review = spans.resolve(frame, layer, 0.2)
    assert auto["lines"] == [base, ridge()]
    assert auto["pendingValleyAlignments"] == [{"line": "v8", "seam": "v13"}]
    assert review["lines"][1] == ridge()
    assert review["lines"][0]["points"] == full.tolist()
    assert review["lines"][0]["id"] == base["id"]
    assert review["valleyAlignments"] == [{"line": "v8", "seam": "v13"}]
    assert layer["lines"] == [base, ridge(), new]


def test_two_distinct_troughs_and_a_protected_apex_are_not_joined(monkeypatch):
    from types import SimpleNamespace

    frame = SimpleNamespace(g=1)
    one = dict(id="one", source="directValleyNet", kind="valley", points=[[0, 0], [0, 10]])
    two = dict(one, id="two", points=[[3, 0], [3, 10]])
    seed = dict(one, id="short", source="opticalValleyNet", points=[[1, 4], [1, 7]])
    monkeypatch.setattr(spans, "align", lambda *_: (np.array([[1.0, 0.0], [1.0, 10.0]]), 0.88))
    ambiguous = dict(lines=[one, two, seed], apexes=[])
    assert spans.resolve(frame, ambiguous, 0.65) is ambiguous
    anchored = dict(lines=[one, seed], apexes=[dict(point=[0, 0])])
    assert spans.resolve(frame, anchored, 0.65) is anchored
