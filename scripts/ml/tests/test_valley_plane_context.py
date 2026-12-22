from types import SimpleNamespace

import numpy as np
import pytest
from scripts.ml import valley_plane_context as model


def test_paired_rims_need_two_overlapping_edges_and_survive_endpoint_reversal():
    path = np.array([[0.0, 0.0], [2.0, 0.0]])
    rims = np.array([[[-0.2, -0.22], [2.1, -0.22]], [[0.2, 0.23], [1.85, 0.23]]])
    result = {"widthM": 0.45, "overlapM": 1.65}
    assert model.rim_pair(path, rims, 0.12) == result
    assert model.rim_pair(path[::-1], rims[::-1, ::-1], 0.12) == result
    assert model.rim_pair(path, rims[:1], 0.12) is None
    assert model.rim_pair(path, np.repeat(rims[:1], 2, axis=0), 0.12) is None
    rims[1] += [2.0, 0]
    assert model.rim_pair(path, rims, 0.12) is None


def test_current_drawings_keep_measured_anchored_and_face_bound_valleys():
    def line(name, **kwargs):
        return dict(id=name, kind="valley", points=[[1, 2], [4, 6]], **kwargs)

    graph = dict(
        faceAudit={"status": "needs review"},
        crestContacts={"ridges": [{"attachedValleys": ["connected"]}]},
        lines=[
            line("loose"),
            line("edge", faces=["A", "B"]),
            line("partialFace", openInFace=True),
            line("contact", junctionOnDrawnCrest=True),
            line("connected"),
            line("fixed", inferredFromJunctions=True),
        ],
    )
    assert [q["id"] for q in model.candidates(graph)] == ["loose"]
    for k in ("geometry_reviewed", "heightSource", "roof_line_edits"):
        assert not model.candidates({**graph, k: True})
    graph["lines"].append(line("signed", source="human"))
    assert not model.candidates(graph)


def test_rim_warning_keeps_short_connector_and_faces(monkeypatch):
    line = dict(
        id="return",
        kind="valley",
        source="photographed roof return",
        inferredFromJunctions=True,
        points=[[0, 0], [2, 0]],
    )
    graph = dict(lines=[line], roofFaces=[{"id": "left"}])
    view = SimpleNamespace(
        segments=np.array([[[0, -0.25], [2, -0.25]], [[0, 0.25], [2, 0.25]]]),
        scale=1,
        origin=np.zeros(2),
        g=0.10,
    )
    monkeypatch.setattr(model, "registered", lambda: ({"weights": "frozen"}, None))
    changed = model.apply(graph, None, 1, [view])
    assert changed["lines"] is graph["lines"] and changed["roofFaces"] is graph["roofFaces"]
    flags = changed["valleyPlaneContext"]
    assert flags["changes"] == []
    assert flags["ambiguousReturns"][0]["witnesses"] == [dict(capture=1, widthM=0.5, overlapM=2.0)]
    assert model.apply(changed, None, 1, [view]) is changed


@pytest.mark.parametrize("flank, expected", [(1, 0), (-1, 1)])
def test_junction_evidence_counts_a_fan_on_both_sides(flank, expected):
    p = np.array([[[0.0, 0.0], [4.0, 0.0]]])
    e = np.array([[[0.0, 0.0], [0.0, 2.0]], [[0.0, 0.0], [0.0, flank * 3.0]]])
    assert model.junction_support(p, e)[0, 8] == pytest.approx(expected)
