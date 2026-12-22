"""The learned fold trace must transfer without a review packet or a stored drawing."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from scripts.ml import fold_retrace as model
from scripts.ml import scene_fold_model, scene_roof_network
from shapely.geometry import LineString, Polygon

FIXTURE = Path(__file__).resolve().parents[3] / "docs/mooroolbark-residential/255a-manchester"


@pytest.fixture
def original():
    fixture = json.loads((FIXTURE / "source.json").read_bytes())
    scene, obj = fixture["scene"], fixture["object"]
    assert (
        hashlib.sha256((FIXTURE / "native.png").read_bytes()).hexdigest()
        == fixture["nativeCropSha256"]
    )
    image = Image.new("RGB", (scene["image_width"], scene["image_height"]))
    with Image.open(FIXTURE / "native.png") as crop:
        image.paste(crop, tuple(fixture["crop"][:2]))
    return scene, obj, image


def test_visible_graph_is_independent_of_saved_lines_address_and_reviews(original):
    scene, obj, photo = original
    trace = model.scene_prediction(scene, obj, photo)
    other = {
        **obj,
        "id": "new-building",
        "roof_lines": [],
        "roof_type": "unknown",
        "roof_annotation": {},
    }
    assert model.scene_prediction({**scene, "id": "new-city"}, other, photo) == trace
    assert trace["status"] == "partial_trace"
    assert {line["kind"] for line in trace["lines"]} >= {"ridge", "hip"}
    assert scene_fold_model.compose(scene, obj, photo, trace)["strategy"] == "image"
    assert scene_fold_model.compose(scene, other, photo, trace)["lines"] == trace["lines"]
    # An identically shaped roof with no visible folds must abstain.
    blank = Image.new("RGB", photo.size, (115, 116, 117))
    blank_scene = {**scene, "image_sha256": hashlib.sha256(blank.tobytes()).hexdigest()}
    assert not model.scene_prediction(blank_scene, {**other, "roof_fold_prediction": trace}, blank)[
        "lines"
    ]
    prior = scene_roof_network.machine_lines(obj, scene_roof_network.grid(scene)[0])
    assert scene_fold_model.compose(scene, obj, photo, {**trace, "lines": []})["lines"] == prior
    cached = {**obj, "roof_fold_prediction": trace}
    assert model.scene_prediction(scene, cached, photo) is trace
    with_hole = {**cached, "holes": [[(232, 382), (239, 382), (239, 389), (232, 389)]]}
    changed = model.scene_prediction(scene, with_hole, photo)
    assert changed["sourceSha256"] != trace["sourceSha256"]
    polygon = Polygon(with_hole["ring"], with_hole["holes"])
    for edge in changed["lines"]:
        assert polygon.buffer(0.002).covers(LineString(edge["points"]))


def test_one_connected_apex_and_no_crossings(original):
    scene, obj, photo = original
    learned = model.scene_prediction(scene, obj, photo)
    roof = Polygon(obj["ring"])
    paths = [LineString(r["points"]) for r in learned["lines"]]
    nodes = Counter(tuple(p) for row in learned["lines"] for p in row["points"])
    assert any(count >= 3 for count in nodes.values())
    assert len({r["id"] for r in learned["lines"]}) == len(paths)
    for i, path in enumerate(paths):
        assert roof.buffer(0.002).covers(path)
        for other in paths[:i]:
            h = other.intersection(path)
            assert h.is_empty or (
                h.geom_type == "Point"
                and h.distance(path.boundary) < 0.004
                and h.distance(other.boundary) < 0.004
            )


def test_model_respects_reviewed_and_cut_roofs(original):
    scene, obj, photo = original
    for change in (
        {"roof_type": "flat"},
        {"clipped_by_frame": True},
        {"roof_line_edits": {"checked": True}},
        {"manual_template": True},
        {"status": "rejected"},
    ):
        assert model.scene_prediction(scene, {**obj, **change}, photo) is None
    roof = Polygon(obj["ring"])
    assert model.predict(photo, roof, 0.7)["status"] == "outside_training_range"


def test_deployed_checkpoint_matches_geographically_separate_evaluation():
    report = json.loads(model.WEIGHTS.with_suffix(".json").read_bytes())
    params, digest = model._checkpoint()
    assert (
        digest
        == report["checkpointSha256"]
        == hashlib.sha256(model.WEIGHTS.read_bytes()).hexdigest()
    )
    splits = [set(report["splits"][key]["windows"]) for key in ("train", "val", "test")]
    assert [len(s) for s in splits] == [42, 9, 9]
    assert sum(map(len, splits)) == len(set.union(*splits))
    probs = model.probabilities(np.asarray([params["mean"]]), params)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0)


def test_checkpoint_failure_preserves_assisted_review(original, monkeypatch):
    from scripts.ml import query_scene_folds

    scene, obj, photo = original
    args = (Path("unused"), scene["id"], obj["id"], scene["model_signature"])
    raw = {**scene, "objects": [obj]}
    monkeypatch.setattr(Path, "read_bytes", lambda _: json.dumps(raw).encode())
    monkeypatch.setattr(query_scene_folds.network, "read_source", lambda *_: photo)
    monkeypatch.setattr(query_scene_folds, "_machine_drawing", lambda *_: {"status": "optical_fit"})
    monkeypatch.setattr(
        query_scene_folds,
        "assess",
        lambda *_: {"status": "image_reviewed", "revised": [{"id": "kept"}]},
    )

    def missing(*_, **_options):
        raise model.FoldModelUnavailable("missing")

    monkeypatch.setattr(query_scene_folds, "scene_prediction", missing)
    assert query_scene_folds.query(*args) == {
        "status": "image_reviewed",
        "revised": [{"id": "kept"}],
        "modelStatus": "unavailable",
    }
    assert query_scene_folds.query(*args, include_review=False) == {"status": "optical_fit"}


def test_normal_scene_inference_persists_the_same_learned_drawing(original, tmp_path):
    from io import BytesIO

    from scripts.ml.query_scene_folds import query
    from scripts.ml.scene_extract import save_scene
    from scripts.ml.scene_house import add_roof_estimates

    source, candidate, photo = original
    encoded = BytesIO()
    photo.save(encoded, format="PNG")
    raw = encoded.getvalue()
    forward, _ = scene_roof_network.grid(source)
    inverse = np.linalg.inv(forward[:2])
    scene = {
        **source,
        "id": "new-roof-prediction",
        "pixel_to_meters": np.vstack((inverse, -forward[-1] @ inverse)).tolist(),
        "image_sha256": hashlib.sha256(raw).hexdigest(),
        "objects": [
            {
                "kind": "building",
                "id": "unseen",
                "ring": candidate["ring"],
                "model": {"height_m": 4.0},
            }
        ],
    }
    add_roof_estimates(scene, photo)
    building = scene["objects"][0]
    assert scene["analysis"]["rgb_folds"]["statuses"]["partial_trace"] == 1
    assert building["roof_fold_prediction"]["lines"] and building["roof_fold_model"]["lines"]
    saved = save_scene(scene, raw, tmp_path)
    queried = query(tmp_path / "data", scene["id"], "unseen", saved["model_signature"])
    assert queried["modelRetrace"] == building["roof_fold_prediction"]
    assert queried["modelDrawing"] == building["roof_fold_model"]
