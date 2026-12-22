"""A display fit is reproducible, image-bound and never writes the source scene."""

import hashlib
import json

import pytest
from PIL import Image
from scripts.ml import address_roof_surfaces as surfaces


@pytest.fixture
def capture(tmp_path):
    folder = tmp_path / "data/scenes/scene-42"
    folder.mkdir(parents=True)
    png = folder / "capture.png"
    Image.new("RGB", (48, 40), color="wheat").save(png)
    digest = hashlib.sha256(png.read_bytes()).hexdigest()
    png.rename(folder / (digest + ".png"))
    obj = dict(
        id="building-1",
        kind="building",
        source="sam3-text-onnx",
        status="candidate",
        ring=[[4, 4], [44, 4], [44, 36], [4, 36]],
        holes=[[[10, 10], [12, 10], [12, 12], [10, 12]]],
        model=dict(height_m=3.2),
    )
    model = dict(
        id="scene-42",
        image_sha256=digest,
        model_signature="a" * 64,
        image_width=48,
        image_height=40,
        pixel_to_meters=[[0.5, 0], [0, -0.5], [-12, 10]],
        meters_to_pixel=[[2, 0], [0, -2], [24, 20]],
        objects=[obj],
    )
    (folder / "latest.json").write_text(json.dumps(model))
    review = dict(model_signature=model["model_signature"], revision=7, objects=[obj])
    (folder / "review.json").write_text(json.dumps(review))
    row = dict(
        scene=model["id"], signature=model["model_signature"], image_sha=digest, object_id=obj["id"]
    )
    return folder, row, review


def mock_result():
    return dict(
        audit=dict(passed=True, drainage=dict(passed=True)),
        annotation=dict(roof_type="hipped"),
        form_uncertain=True,
        note="example only",
    )


def test_project_once_on_bound_image(tmp_path, capture, monkeypatch):
    folder, row, _ = capture
    before = {f.name: f.read_bytes() for f in folder.iterdir()}

    def check(outer, eave, rise, style, *, image, meters_to_pixel, holes):
        assert outer == [[-10, 8], [10, 8], [10, -8], [-10, -8]]
        assert holes == [[[-7, 5], [-6, 5], [-6, 4], [-7, 4]]]
        assert image.size == (48, 40)
        assert meters_to_pixel == [[2, 0], [0, -2], [24, 20]]
        assert (eave, rise, style) == (3.2, 2.0, "auto")
        return mock_result()

    monkeypatch.setattr(surfaces, "propose_roof", check)
    assert surfaces.build(tmp_path, row) == "fitted"
    target = tmp_path / surfaces.DIRECTORY / row["scene"] / row["signature"] / "building-1-7.json"
    result = json.loads(target.read_bytes())
    assert result["binding"]["imageSha"] == row["image_sha"]
    assert result["uncertain"]
    monkeypatch.setattr(surfaces, "propose_roof", None)
    assert surfaces.build(tmp_path, row) == "reused"
    result["binding"]["eave"] = 9
    target.write_text(json.dumps(result))
    with pytest.raises(ValueError, match="Refusing"):
        surfaces.build(tmp_path, row)
    assert json.loads(target.read_bytes()) == result
    assert {f.name: f.read_bytes() for f in folder.iterdir()} == before


@pytest.mark.parametrize(
    "edit",
    [
        {"status": "confirmed"},
        {"clipped_by_frame": True},
        {"visibility": "partial"},
        {"holes": []},
        {"ring": [[1, 1], [10, 1], [1, 10]]},
        {"model": {"height_m": 8}},
        {"roof_line_edits": ["saved"]},
        {"roof_feedback": {"note": "feedback"}},
        {"roof_annotation": {"roof_type": "flat"}},
        {"review_issues": ["outline"]},
        {"roof_parts": [{"z": [3, 3, 3]}]},
        {"geometry_reviewed": True},
    ],
)
def test_never_fits_an_edited_object(tmp_path, capture, edit):
    folder, row, review = capture
    review["objects"][0].update(edit)
    (folder / "review.json").write_text(json.dumps(review))
    assert surfaces.build(tmp_path, row) == "withheld"
    assert not (tmp_path / surfaces.DIRECTORY).exists()


def test_cannot_swap_image_or_scene(tmp_path, capture):
    folder, row, review = capture
    assert surfaces.build(tmp_path, {**row, "signature": "d" * 64}) == "withheld"
    assert surfaces.build(tmp_path, {**row, "object_id": "missing"}) == "withheld"
    (folder / (row["image_sha"] + ".png")).write_bytes(b"new capture")
    with pytest.raises(ValueError, match="photo changed"):
        surfaces.build(tmp_path, row)
    review["model_signature"] = "b" * 64
    (folder / "review.json").write_text(json.dumps(review))
    assert surfaces.build(tmp_path, row) == "withheld"
    assert not (tmp_path / surfaces.DIRECTORY).exists()


@pytest.mark.parametrize(
    "audit",
    [
        {"passed": False, "drainage": {"passed": True}},
        {"passed": True, "drainage": {"passed": False}},
        {"passed": True},
    ],
)
def test_only_valid_fits_can_be_cached(tmp_path, capture, monkeypatch, audit):
    _, row, _ = capture
    monkeypatch.setattr(
        surfaces, "propose_roof", lambda *a, **kw: {**mock_result(), "audit": audit}
    )
    assert surfaces.build(tmp_path, row) == "failed_checks"
    assert not (tmp_path / surfaces.DIRECTORY).exists()
