import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from scripts.ml import (
    connected_pitch_study,
    roof_cover_registration,
)
from scripts.ml import (
    roof_form_router as router,
)
from scripts.ml import (
    roof_terrace_rims as model,
)
from scripts.ml.experiments.roof_benchmark.reviews import line_match_pairs
from scripts.ml.training.terrace_rim_learning import reference_pairs
from shapely.geometry import Polygon

FIXTURES = Path(__file__).parent / "fixtures/interior-terrace-rims"


@pytest.mark.parametrize(
    "case", json.loads((FIXTURES / "cases.json").read_text()), ids=lambda r: r["name"]
)
def test_existing_terrace_and_new_first_step_follow_different_routes(case, monkeypatch):
    # Exercise the extension-only rule even when the challenger is registered for review.
    card, weights = model.registered()
    monkeypatch.setattr(
        model, "registered", lambda: ({**card, "requireExistingStep": True}, weights)
    )
    photos = []
    for m in case["photos"]:
        file = FIXTURES / m["file"]
        assert hashlib.sha256(file.read_bytes()).hexdigest() == m["sha256"]
        with Image.open(file) as im:
            photos.append(im.convert("RGB"))
    roof = Polygon(case["eave"]["ring"], case["eave"]["holes"])
    g = case["g"]
    optics = dict(image=photos[0], views=photos[1:], origin=[0, 0], factor=1)

    def pitched():
        return roof_cover_registration.resolve(
            photos[0], roof, g, connected_pitch_study.predict(photos[0], roof, g), optics=optics
        )

    def draw(enabled):
        return router.draw(photos[0], roof, g, pitched, optics=optics, include_rims=enabled)

    before = draw(False)
    after = draw(True)
    review = model.for_review(photos[0], roof, g, before, optics)
    assert review["terraceRimReview"]
    assert all(
        review.get(key) == before.get(key)
        for key in ("roofFaces", "lines", "terraceSteps", "apexes")
    )
    assert before["lines"] == after["lines"]
    assert not model.eligible(after)
    if case["name"] == "single-plane":
        assert after["terraceRimReview"] and not after["terraceSteps"]
        assert after["roofFaces"] == before["roofFaces"]
    else:
        refs = (np.array(case["reference"]) * g).tolist()

        def matches(graph):
            return len(
                line_match_pairs(
                    refs, [(np.array(q["points"]) * g).tolist() for q in graph["terraceSteps"]]
                )
            )

        assert matches(after) == matches(before) + 1
        assert all(q in after["terraceSteps"] for q in before["terraceSteps"])


def test_scoped_tree_weight_changes_and_protected_drawings():
    _, w = model.registered()
    raw = model.parent.registered()[1]
    leaf = w["span_leaves"]
    assert len(leaf) and np.all(raw["span_feature"][leaf] < 0)
    np.testing.assert_array_equal(
        np.delete(w["span_value"], leaf), np.delete(raw["span_value"], leaf)
    )
    np.testing.assert_allclose(
        w["span_value"][leaf] - raw["span_value"][leaf], w["span_delta"], atol=1e-12
    )
    assert np.max(abs(w["span_delta"])) <= 0.12000001
    for k in (
        "heightSource",
        "geometry_reviewed",
        "roof_line_edits",
        "singlePlaneModel",
        "roofAttachments",
        "terraceRimModel",
        "terraceRimReview",
    ):
        assert not model.eligible({"terraceModel": {"evidence": "aerial"}, k: True})


def test_vectorized_training_labels_agree_with_independent_line_judge():
    rng = np.random.default_rng(417)
    base = np.array([[0.0, 0.0], [6.0, 0.8]])
    refs = base[None, :, :] + rng.normal(0, 0.65, (12, 2, 2))
    paths = np.concatenate(
        [refs, base[None, :, :] + rng.normal(0, 0.6, (16, 2, 2)), refs[:3, ::-1]]
    )
    actual = reference_pairs(paths, refs)
    expect = [[bool(line_match_pairs([r.tolist()], [p.tolist()])) for r in refs] for p in paths]
    np.testing.assert_array_equal(actual, expect)


def test_face_partition_retries_on_submillimetre_grid(monkeypatch):
    from shapely.errors import GEOSException

    calls = []
    roof = Polygon([(1.123456, 2), (70, 3), (67, 45), (1, 40)])

    def partition(_, polygon, g):
        calls.append(polygon)
        if len(calls) == 1:
            raise GEOSException("invalid tolerance band")
        assert polygon.hausdorff_distance(roof) * g < 0.0001
        return None, {"lines": []}

    monkeypatch.setattr(connected_pitch_study.model, "predict_pair", partition)
    assert connected_pitch_study.predict(None, roof, 0.125) == {"lines": []}
    assert len(calls) == 2


def test_explicit_scene_review_displays_the_candidates_only_on_request(tmp_path, monkeypatch):
    from scripts.ml import query_roof_line_field as route

    case = next(
        r for r in json.loads((FIXTURES / "cases.json").read_text()) if r["name"] == "single-plane"
    )
    with Image.open(FIXTURES / case["photos"][0]["file"]) as f:
        photo = f.convert("RGB")
    g = case["g"]
    roof = Polygon(case["eave"]["ring"], case["eave"]["holes"])
    scene_id = "rim-fixture"
    object_id = "building"
    version = "a" * 64
    path = tmp_path / "data/scenes" / scene_id
    path.mkdir(parents=True)
    (path / "latest.json").write_text(
        json.dumps(
            dict(
                id=scene_id,
                model_signature=version,
                objects=[{"id": object_id, "kind": "building"}],
            )
        )
    )
    monkeypatch.setattr(route.scenes, "read_source", lambda *_: photo)
    monkeypatch.setattr(route.scenes, "grid", lambda *_: (None, g))
    info = dict(image=photo, views=[], origin=[0, 0], factor=1)
    base = router.draw(
        photo,
        roof,
        g,
        lambda: pytest.fail("Unexpected pitched route"),
        optics=info,
        include_rims=False,
    )

    def current(*args, optics, **kwargs):
        optics.update(info)
        return {"modelRetrace": base, "automaticEave": case["eave"]}

    monkeypatch.setattr(route, "current_drawing", current)
    args = (tmp_path, scene_id, object_id, version)
    plain = route.query(*args, pitch_junctions=True)["modelRetrace"]
    review = route.query(*args, pitch_junctions=True, review=True)["modelRetrace"]
    assert plain == base and not plain.get("terraceRimReview")
    assert review["terraceRimReview"] and review["terraceSteps"] == plain["terraceSteps"]
