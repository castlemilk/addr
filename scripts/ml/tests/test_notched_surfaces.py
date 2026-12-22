import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from scripts.ml import (
    connected_pitch_study,
    roof_cover_registration,
    roof_form_router,
    roof_notched_surfaces,
)
from shapely import union_all
from shapely.geometry import Polygon

FIXTURES = Path(__file__).parent / "fixtures/notched-surfaces"


def test_registered_surgery_changes_only_bounded_leaf_values():
    card, weights = roof_notched_surfaces.registered()
    parent_card, parent = roof_notched_surfaces.parent.registered()
    assert card["parentWeightsSha256"] == parent_card["weightsSha256"]
    for key, original in parent.items():
        if key in ("layout_value", "material_value"):
            changed = weights[key] != original
            name = key.split("_")[0]
            assert changed.sum() == card["changedLeaves"][name]
            assert bool(changed.any()) == (name in card["editedHeads"])
            assert np.max(abs(weights[key] - original)) <= card["editLimit"] + 1.0e-6
            assert (parent[name + "_feature"][changed] < 0).all()
        else:
            np.testing.assert_array_equal(original, weights[key])


@pytest.mark.parametrize(
    "row", json.loads((FIXTURES / "cases.json").read_text()), ids=lambda row: row["name"]
)
def test_aerial_main_face_decision_preserves_cover_and_checks_ambiguous_terraces(row):
    def load(suffix, sha):
        file = FIXTURES / (row["name"] + suffix + ".png")
        assert hashlib.sha256(file.read_bytes()).hexdigest() == sha
        with Image.open(file) as image:
            return image.convert("RGB")

    im = load("", row["photo"])
    peers = [load("-paired", row["paired"])] if row["paired"] else []
    roof, g = Polygon(row["ring"], row["holes"]), row["g"]
    optics = dict(image=im, views=peers, origin=(0, 0), factor=1)

    def pitched():
        return roof_cover_registration.resolve(
            im, roof, g, connected_pitch_study.predict(im, roof, g), optics=optics
        )

    before = roof_form_router.draw(im, roof, g, pitched, optics=optics, include_notched=False)
    # Compare the two sides of the notched-surface decision using the same downstream stages.
    after = roof_form_router.draw(im, roof, g, pitched, optics=optics, include_intersections=False)
    assert roof_form_router.envelope_ok(after, roof, g)
    if row["name"] == "main-and-cover":
        assert len(before["lines"]) == 28 and not after["lines"]
        assert len(after["roofFaces"]) == 2
        assert after["roofAttachments"] == before["roofAttachments"]
        assert before["roofFaces"][0] in after["roofFaces"]
        faces = [Polygon(f["ring"], f["holes"]) for f in after["roofFaces"]]
        assert (
            faces[0].intersection(faces[1]).area + union_all(faces).symmetric_difference(roof).area
        ) * g * g < 0.001
        assert after["roofForm"]["branch"] == "continuous main surface"
        assert round(after["roofFaces"][0]["areaM2"], 2) == 357.12
    elif row["name"] == "mixed-ridge-extension":
        assert any(line["kind"] == "ridge" for line in before["lines"])
        assert after["lines"] == before["lines"]
        released = roof_form_router.draw(im, roof, g, pitched, optics=optics)
        for kind in ("ridge", "hip"):
            assert [q["points"] for q in released["lines"] if q["kind"] == kind] == [
                q["points"] for q in before["lines"] if q["kind"] == kind
            ]
        assert sum(q["kind"] == "valley" for q in released["lines"]) <= sum(
            q["kind"] == "valley" for q in before["lines"]
        )
        assert roof_form_router.envelope_ok(released, roof, g)
    else:
        assert after["roofForm"]["branch"] == "main roof under review"
        assert not after["roofFaces"] and len(after["lines"]) < len(before["lines"])


@pytest.mark.parametrize(
    "protected",
    [
        {"heightSource": "survey"},
        {"roof_line_edits": {"checked": True}},
        {"geometry_reviewed": True},
        {"terraceSteps": [{"id": "step"}]},
        {"terraceReview": [{"id": "step"}]},
        {"visibleSeams": [{"id": "seam"}]},
        {"lines": [{"points": [[1, 1], [4, 4]], "source": "reviewer"}]},
    ],
)
def test_scoped_weight_edits_respect_measured_or_reviewed_geometry(protected):
    roof = Polygon([(0, 0), (20, 0), (20, 9), (12, 9), (12, 20), (0, 20)])
    data = dict(
        lines=[dict(points=[[2, 2], [5, 5]], source="pitched layout for review")],
        terraceModel={"evidence": "aerial"},
    )
    data.update(protected)
    assert roof_notched_surfaces.parts(data, roof, 1) is None
