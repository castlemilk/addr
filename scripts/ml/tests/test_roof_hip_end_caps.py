import json

import numpy as np
import pytest
from PIL import Image, ImageDraw
from scripts.ml.experiments.roof_benchmark import hip_end_caps, hip_replay, pilot_details
from shapely.affinity import translate
from shapely.geometry import LineString, box, mapping


def example(style):
    """Original roof pixels and an unmodified terminal ridge in a tenth-metre grid."""
    im = Image.new("RGB", (220, 160), "#59735c")
    ink = ImageDraw.Draw(im)
    ink.rectangle((36, 42, 184, 113), fill="#906e61")
    if style != "plain":
        ink.polygon([(36, 42), (184, 42), (184, 77.5), (36, 77.5)], fill="#c29883")
    if style == "capped":
        ink.polygon([(36, 42), (71, 77.5), (36, 113)], fill="#714236")
        for end in [(36, 42), (36, 113)]:
            ink.line([end, (71, 77.5)], fill="#d7b6a1", width=2)
    return (
        im,
        box(36, 42, 184, 113),
        [{"id": "main", "kind": "ridge", "points": [[36, 77.5], [184, 77.5]]}],
    )


@pytest.mark.parametrize("style", ["plain", "gable"])
def test_a_fascia_or_full_length_gable_crest_does_not_make_a_hip(style):
    image, eave, ridges = example(style)
    result = hip_end_caps.propose(image, eave, ridges, 0.12)
    assert not result["candidates"] and not result["reviewAlternatives"]
    assert len(result["ends"]) == 2


def test_paired_diagonals_on_a_pitched_end_have_two_distinct_source_corners_and_no_duplicate_alternatives():
    image, eave, ridges = example("capped")
    before = json.dumps(ridges)
    graph = hip_end_caps.propose(image, eave, ridges, 0.12)
    assert before == json.dumps(ridges)
    assert len(graph["candidates"]) == 2 and not graph["reviewAlternatives"]
    assert {round(line["points"][0][1]) for line in graph["candidates"]} == {42, 113}
    assert all(
        line["kind"] == "hip" and line["confidence"] == "visible" for line in graph["candidates"]
    )
    old = hip_end_caps.propose(image, eave, [*ridges, *graph["candidates"]], 0.12)
    assert old["status"] == "existing_hips" and not old["candidates"]
    assert hip_end_caps.propose(image, eave, [], 0.12)["status"] == "no_pitched_crest"


def test_results_use_original_pixels_even_when_the_review_draws_on_a_wider_scene():
    im, eave, base = example("capped")
    wide = Image.new("RGB", (350, 310))
    wide.paste(im, (35, 72))
    translated = [{**base[0], "points": (np.array(base[0]["points"]) + [35, 72]).tolist()}]
    before = hip_end_caps.propose(im, eave, base, 0.12)
    after = hip_end_caps.propose(wide, translate(eave, 35, 72), translated, 0.12)
    assert len(before["candidates"]) == len(after["candidates"]) == 2
    for original, candidate in zip(before["candidates"], after["candidates"], strict=True):
        np.testing.assert_allclose(
            np.array(candidate["points"]) - [35, 72], original["points"], atol=1e-5
        )


def test_normal_image_proposal_keeps_review_suggestions_out_of_the_fitted_mesh(monkeypatch):
    im, eave, lines = example("capped")

    def existing_model(metric, image, gsd):
        pixel = np.array(lines[0]["points"])
        metric_line = (pixel - [im.width / 2, im.height / 2]) * [gsd, -gsd]
        return {
            "features": [
                {"kind": "face", "geometry": mapping(metric)},
                {"kind": "ridge", "geometry": mapping(LineString(metric_line))},
            ],
            "status": "image_proposal",
            "family": "gabled",
            "family_uncertain": False,
        }

    monkeypatch.setattr(pilot_details, "from_image", existing_model)
    graph = pilot_details.image_proposal(im, eave, 0.12)
    assert len(graph["hip_review"]["candidates"]) == 2
    assert [f["kind"] for f in graph["features"]] == ["face", "ridge"]
    assert graph["measured_pitch_faces"] == 0


def test_replay_refuses_a_changed_original_before_freezing(tmp_path):
    im, eave, lines = example("gable")
    path = tmp_path / "photo.png"
    im.save(path)
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps({"sourceSha256": "0" * 64}))
    with pytest.raises(ValueError, match="Original photograph"):
        hip_replay.predict(baseline, path, tmp_path / "frozen.json")
    assert not (tmp_path / "frozen.json").exists()
