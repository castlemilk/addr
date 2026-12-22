import numpy as np
import pytest
from scripts.ml import roof_face_release as model
from scripts.ml import roof_segment_model as trial
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union


def test_courtyard_and_unconnected_stroke_do_not_become_faces():
    roof = Polygon([(0, 0), (18, 0), (18, 12), (0, 12)], holes=[[(6, 4), (12, 4), (12, 8), (6, 8)]])
    lines = [LineString([(0, 6), (18, 6)]), LineString([(2, 2), (3, 3)])]
    faces = trial.partition(roof, lines, 1, 0.5)
    assert len(faces) == 2
    assert unary_union(faces).equals(roof)
    assert sum(f.area for f in faces) == pytest.approx(roof.area)
    assert sum(
        np.linalg.norm(p[1] - p[0]) for _, _, p in trial.fold_spans(faces, 1)
    ) == pytest.approx(12)


def test_unresolved_face_does_not_replace_a_measured_valley(monkeypatch):
    roof = Polygon([(0, 0), (12, 0), (12, 8), (0, 8)])
    p = [[5, 3], [5, 7]]
    prior = {
        "lines": [{"id": "earlier", "kind": "valley", "points": p}],
        "apexes": [{"id": "earlier-peak", "point": p[0]}],
    }
    options = {k: [] for k in (*trial.KINDS, "apex")}
    options["ridge"] = [({"id": "parallel", "points": [[5.12, 3], [5.12, 7]]}, np.ones(3))]
    monkeypatch.setattr(model, "features", lambda *args: ([roof], [roof], np.ones(3), options))
    monkeypatch.setattr(model, "probabilities", lambda x, _: np.ones(len(x)))
    cfg = ({k: {} for k in model.FILES}, {k: 0.5 for k in model.FILES})
    result = model.compute(None, roof, 1, prior, {"faceAudit": {"layout": "field"}}, cfg)
    assert [(r["id"], r["kind"], r["points"]) for r in result["lines"]] == [
        ("earlier", "valley", p)
    ]
    assert result["apexes"] == prior["apexes"]
    assert result["faceAudit"]["openFolds"] == 1
    assert result["faceAudit"]["status"] == "single_region"
