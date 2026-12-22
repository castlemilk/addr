import numpy as np
import pytest
from PIL import Image
from scripts.ml import roof_form_router as route
from scripts.ml import roof_terrace_steps as steps
from shapely.geometry import Polygon, box


def forbidden(*args, **kwargs):
    pytest.fail("The pitched builder cannot run on a low-slope or unobservable roof")


def test_terrace_precedes_pitch_and_preserves_the_courtyard(monkeypatch):
    photo = Image.linear_gradient("L").resize((150, 150)).convert("RGB")
    roof = Polygon(box(10, 10, 140, 140).exterior.coords, [box(27, 25, 50, 48).exterior.coords])
    original = route.model.probabilities

    def vote(head, x, w):
        if head in ("family", "relief"):
            scores = [0.97, 0.02, 0.01] if head == "family" else [0.05, 0.95]
            return np.tile(scores, (len(np.atleast_2d(x)), 1))
        return original(head, x, w)

    monkeypatch.setattr(route.model, "probabilities", vote)
    result = route.draw(photo, roof, 0.15, forbidden)
    assert result["roofForm"]["family"] == "low-slope"
    assert result["lines"] == [] and result["apexes"] == []
    assert route.envelope_ok(result, roof, 0.15)
    assert any(f["holes"] for f in result["roofFaces"])


def test_a_disagreeing_relief_expert_prevents_flat_classification(monkeypatch):
    photo = Image.linear_gradient("L").resize((100, 100)).convert("RGB")
    roof = box(10, 10, 90, 90)

    def vote(head, x, w):
        return np.array([[0.98, 0.01, 0.01] if head == "family" else [0.8, 0.2]])

    monkeypatch.setattr(route.model, "probabilities", vote)
    graph = route.draw(photo, roof, 0.2, lambda: dict(lines=[], roofFaces=[], apexes=[]))
    assert graph["roofForm"]["family"] == "unresolved"
    assert not graph["roofFaces"]


def test_a_uniform_or_missing_image_never_implies_flat():
    photo = Image.new("RGB", (100, 100), (53, 48, 75))
    for roof in (box(10, 10, 90, 90), box(-50, 10, 60, 90)):
        graph = route.draw(photo, roof, 0.15, forbidden)
        assert graph["roofForm"]["family"] == "unresolved" and graph["roofFaces"] == []


def test_measured_graph_takes_precedence_over_learned_geometry(monkeypatch):
    monkeypatch.setattr(route.model, "registered", forbidden)
    measured = {"heightSource": {"sha256": "survey"}, "lines": []}
    assert route.draw(None, None, None, forbidden, measured=measured) is measured


def test_terrace_elbow_creates_two_regions_without_a_fictitious_fold():
    roof = box(0, 0, 20, 20)
    elbow = np.array([[[0, 10], [9, 10]], [[9, 10], [9, 20]]], float)
    faces, marks = steps.assemble(roof, 1, elbow, np.array([0.92, 0.97]), np.array([0.85, 0.85]))
    assert len(marks) == 2 and sorted(f["areaM2"] for f in faces) == [90, 310]
    assert {q["kind"] for q in marks} == {"terrace-step"}
    graph = dict(lines=[], visibleSeams=[], apexes=[], roofFaces=faces, terraceSteps=marks)
    assert route.envelope_ok(graph, roof, 1)
    assert not route.envelope_ok(
        {**graph, "terraceSteps": [dict(points=[[0, 0], [24, 0]])]}, roof, 1
    )
