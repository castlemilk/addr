"""Check independence from stored folds, native coordinate mapping and real deployed weights."""

import hashlib
import io
import json

import numpy as np
import pytest
from PIL import Image
from scripts.ml import direct_valley_inference as detector
from scripts.ml import direct_valleys, query_scene_folds
from shapely.geometry import LineString, Polygon, box


def test_native_frame_mask_and_courtyard():
    image = np.zeros((120, 140, 3), np.uint8)
    y, x = np.mgrid[:120, :140]
    image[:, :, :2] = np.stack((x, y), axis=-1)
    roof = Polygon(
        [(13, 24), (96, 24), (96, 90), (13, 90)], [[(35, 40), (55, 40), (55, 60), (35, 60)]]
    )
    chip, origin, step = direct_valleys.roof_chip(Image.fromarray(image), roof, 0.2)
    for sx, sy, inside in ((30, 34, True), (46, 50, False)):
        cx, cy = np.rint((np.array([sx, sy]) - origin) / step).astype(int)
        np.testing.assert_allclose(chip[cy, cx, :2], origin + step * np.array([cx, cy]), atol=0.6)
        assert bool(chip[cy, cx, 3]) == inside
    assert detector.bound_line(np.array([[22.0, 50.0], [77.0, 50.0]]), roof, 0.2) is None


def test_perimeter_snap_and_interior_receiver():
    roof = box(0, 0, 20, 18)
    np.testing.assert_allclose(
        detector.bound_line(np.array([[7.0, 8.0], [19.6, 8.0]]), roof, 1), [[7, 8], [20, 8]]
    )
    np.testing.assert_allclose(
        detector.bound_line(np.array([[7.0, 8.0], [15.0, 8.0]]), roof, 1), [[7, 8], [15, 8]]
    )


@pytest.mark.parametrize(
    ("option", "expected"),
    [
        ("direct_valleys", "direct-valleys-v8"),
        ("direct_crests", "direct-roof-crests-v9"),
        ("detailed_crests", "direct-roof-crests-v10"),
    ],
)
def test_direct_request_runs_on_an_unseen_id_without_legacy_folds(
    tmp_path, monkeypatch, option, expected
):
    directory = tmp_path / "scenes" / "arbitrary-roof"
    directory.mkdir(parents=True)
    image = Image.new("RGB", (100, 100), (86, 92, 75))
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    sha = hashlib.sha256(buffer.getvalue()).hexdigest()
    (directory / f"{sha}.png").write_bytes(buffer.getvalue())
    obj = dict(id="new-object", kind="building", ring=[[15, 15], [84, 15], [84, 84], [15, 84]])
    scene = dict(
        id=directory.name,
        model_signature="8" * 64,
        image_sha256=sha,
        meters_to_pixel=[[4, 0], [0, 4], [0, 0]],
        objects=[obj],
    )

    def forbidden(*args, **kwargs):
        pytest.fail("Direct detection invoked an older model or a review")

    for helper in ("_machine_drawing", "scene_prediction", "assess"):
        monkeypatch.setattr(query_scene_folds, helper, forbidden)

    def run():
        (directory / "latest.json").write_text(json.dumps(scene))
        return query_scene_folds.query(
            tmp_path, scene["id"], obj["id"], scene["model_signature"], **{option: True}
        )

    first = run()
    obj.update(roof_lines=[{"invalid": "unrelated older output"}])
    assert run() == first
    assert first["sourceSha256"] == sha
    trace = first["modelRetrace"]
    assert trace["version"] == expected
    if option == "direct_valleys":
        assert trace["status"] == "no_supported_lines" and trace["lines"] == []
    else:
        assert isinstance(trace["apexes"], list)
    assert all(
        r["kind"] in {"valley", "ridge", "hip"}
        and Polygon(obj["ring"]).buffer(0.001).covers(LineString(r["points"]))
        for r in trace["lines"]
    )
    (directory / f"{sha}.png").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Aerial bytes differ"):
        run()
