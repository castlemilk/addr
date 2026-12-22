import pytest
from PIL import Image
from scripts.ml.experiments.roof_benchmark import pilot_details
from shapely.geometry import LineString, Polygon, box, mapping, shape


def test_native_crop_keeps_eave_holes_and_withholds_numeric_pitch(monkeypatch):
    image = Image.new("RGB", (120, 80))
    eave = Polygon(box(10, 10, 90, 60).exterior.coords, [box(22, 20, 31, 30).exterior.coords])

    def fitted(metric, actual_image, gsd):
        assert actual_image is image and gsd == 0.2
        assert metric.bounds == pytest.approx((-10, -4, 6, 6))
        return dict(
            status="image_proposal",
            family="gable",
            family_uncertain=True,
            features=[dict(kind="face", geometry=mapping(metric), pitch_deg=31.0)],
        )

    monkeypatch.setattr(pilot_details, "from_image", fitted)
    result = pilot_details.image_proposal(image, eave, 0.2)
    face = result["features"][0]
    assert face["pitch_deg"] is None and result["measured_pitch_faces"] == 0
    assert shape(face["geometry"]).symmetric_difference(eave).area < 1e-8
    assert result["face_coverage"] == pytest.approx(1) and result["overlapping_face_area_m2"] == 0


def test_partial_line_comparison_preserves_unknowns_and_source_identity():
    coordinates = [[10, 10], [40, 10]]
    line = dict(kind="ridge", geometry=mapping(LineString(coordinates)))
    proposal = dict(crop_sha256="a", gsd_m=0.1, features=[line, line])
    reference = dict(
        sourceSha256="a",
        lines=[
            dict(kind="ridge", confidence="visible", points=coordinates),
            dict(kind="valley", confidence="uncertain", points=coordinates),
        ],
    )
    counts = pilot_details.compare_visible(proposal, reference)
    assert counts["ridge"] == dict(
        visible_typed_segments=1, proposed_segments=2, one_to_one_matches=1
    )
    assert counts["valley"]["visible_typed_segments"] == 0
    with pytest.raises(ValueError, match="different image"):
        pilot_details.compare_visible(proposal, dict(reference, sourceSha256="b"))


def test_crop_rejects_outside_eave():
    with pytest.raises(ValueError, match="eave"):
        pilot_details.image_proposal(Image.new("RGB", (50, 50)), box(-2, 5, 20, 25), 0.2)
