import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from scripts.ml import (
    connected_pitch_study,
    roof_cover_registration,
    roof_flat_square,
    roof_form_router,
)
from shapely.geometry import Polygon, box

FIXTURES = Path(__file__).parent / "fixtures/single-plane-surfaces"


def draw_fixture(row):
    def photo(suffix, sha):
        path = FIXTURES / (row["key"] + suffix)
        assert hashlib.sha256(path.read_bytes()).hexdigest() == sha
        return Image.open(path).convert("RGB")

    image = photo(".png", row["photo"])
    peers = [photo("-paired.png", row["paired"])]
    roof, g = Polygon(row["ring"]), row["g"]
    optics = dict(image=image, views=peers, origin=(0, 0), factor=1)

    def pitched():
        return roof_cover_registration.resolve(
            image, roof, g, connected_pitch_study.predict(image, roof, g), optics=optics
        )

    return roof, g, roof_form_router.draw(image, roof, g, pitched, optics=optics)


@pytest.mark.parametrize(
    "row", json.loads((FIXTURES / "cases.json").read_bytes()), ids=lambda r: r["key"]
)
def test_unsupported_nine_line_template_yields_exactly_one_photographic_face(row):
    roof, g, graph = draw_fixture(row)
    assert graph["singlePlaneModel"]["replacedTemplateLines"] == 9
    assert graph["roofForm"]["branch"] == "single continuous surface"
    assert graph["lines"] == graph["apexes"] == graph["visibleSeams"] == graph["terraceSteps"] == []
    (face,) = graph["roofFaces"]
    assert Polygon(face["ring"], face["holes"]).symmetric_difference(roof).area * g * g < 0.001
    assert roof_form_router.envelope_ok(graph, roof, g)
    assert all(k not in graph for k in ("jointLayout", "fittedShape", "gableJunctions"))


@pytest.mark.parametrize(
    "evidence",
    [
        {"heightSource": "survey"},
        {"visibleSeams": [{}]},
        {"terraceSteps": [{}]},
        {"roofAttachments": [{}]},
        {"geometry_reviewed": True},
        {"roof_line_edits": [{}]},
        {"lines": [{"source": "human", "points": [[1, 2], [2, 3]]}]},
        {"terraceModel": {"evidence": "aerial and registered heights"}},
    ],
)
def test_a_single_face_cannot_replace_supported_geometry(evidence):
    graph = dict(
        lines=[{"source": "pitched layout for review", "points": [[1, 2], [2, 3]]}],
        terraceModel={"evidence": "aerial"},
    )
    graph.update(evidence)
    assert roof_flat_square.revise(graph, [], box(0, 0, 10, 10), 0.2) is graph


def test_one_supported_capture_can_veto_a_template_with_no_support_on_another(monkeypatch):
    aligned = np.zeros(116)
    aligned[89] = 0.75
    monkeypatch.setattr(
        roof_flat_square,
        "graph_appearance",
        lambda view, lines: aligned if view == 2 else np.zeros(116),
    )
    assert (
        roof_flat_square.supported_plane(
            [1, 2],
            [{"points": [[2, 5], [3, 6]]}],
            0.98,
            {"rectangularityMin": 0.90, "alignmentMax": 0.24, "facetContrastMax": 0.2},
            {},
        )
        is None
    )


def test_panel_cover_triggers_review_instead_of_an_invented_single_face():
    row = json.loads((FIXTURES / "panel-case.json").read_bytes())
    _, _, graph = draw_fixture(row)
    assert graph["roofForm"]["branch"] == "panel-covered surface"
    assert "singlePlaneModel" not in graph
    assert graph["lines"] == graph["roofFaces"] == []
    current, prior = graph["singlePlaneReview"]["panelCoverByCapture"]
    assert current >= 0.50 and prior < 0.50
