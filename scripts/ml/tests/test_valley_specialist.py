"""Regressions for true troughs, false roof steps, frozen human data and the optional detail layer."""

import json
from pathlib import Path

import numpy as np
from PIL import Image
from scripts.ml import fold_retrace, fold_valleys, roof_fold_detail
from scripts.ml.evaluate_valleys import compare
from scripts.ml.scene_roof_network import grid
from scripts.ml.training.swiss_valley_labels import classify
from shapely.geometry import Polygon

REPORT = Path(__file__).resolve().parents[3] / "docs/mooroolbark-residential/valley-training"
FIXTURE = REPORT.parent / "255a-manchester"


def roof_faces(rise, jump):
    tri = []
    for left, right in ((-4, 0), (0, 4)):
        delta = jump if left == 0 else 0
        face = [
            [x, y, 10 + rise * abs(x) + delta]
            for x, y in ((left, 0), (right, 0), (right, 10), (left, 10))
        ]
        tri.extend([[face[0], face[1], face[2]], [face[0], face[2], face[3]]])
    return np.array(tri, float)


def test_survey_labels_distinguish_a_valley_from_the_same_slopes_at_a_step():
    line = np.array([[[0, 1], [0, 9]]], float)
    for rise, jump, want in ((0.4, 0, 1), (0.4, 1.2, 2), (-0.4, 0, 0), (0, 0, 0)):
        tri = roof_faces(rise, jump)
        assert classify(np.concatenate((line, line[:, ::-1])), tri).tolist() == [want, want]
    hidden = roof_faces(0.4, 0)
    top = roof_faces(0, 0)
    top[:, :, 2] += 3
    assert classify(line, np.concatenate((hidden, top))).tolist() == [0]
    assert classify(line + np.array([4.0, 0.0]), hidden).tolist() == [-1]


def test_a_partial_human_edit_only_confirms_explicit_wrong_types():
    refs = [("valley", [[0, 0], [4, 0]]), ("hip", [[0, 1], [4, 1]])]
    predicted = [p for _, p in refs] + [[[0, 3], [4, 3]]]
    sparse = compare(refs, predicted, False)
    complete = compare(refs, predicted, True)
    assert (sparse["matched"], sparse["confirmedFalsePositives"], sparse["unresolved"]) == (1, 1, 1)
    assert (complete["confirmedFalsePositives"], complete["unresolved"]) == (2, 0)


def test_valley_weights_bound_to_disjoint_photos_and_thresholds():
    report = json.loads(fold_valleys.WEIGHTS.with_suffix(".json").read_bytes())
    head, digest = fold_valleys.checkpoint()
    assert (
        digest == report["checkpointSha256"] and head["thresholds"].tolist() == report["thresholds"]
    )
    for region in ("Bern", "Christchurch"):
        splits = [set(report[s][region]["tiles"]) for s in ("training", "validation", "test")]
        assert sum(map(len, splits)) == len(set.union(*splits))
    assert report["baseCheckpointSha256"] == fold_retrace.model_identity(False)["checkpointSha256"]
    assert fold_retrace.model_identity()["checkpointSha256"] != report["baseCheckpointSha256"]
    trained = json.loads((REPORT / "human-trained-ranking.json").read_bytes())
    for fold in trained["foldModels"].values():
        assert not set(fold["trainedOn"]).intersection(fold["heldOut"])
    assert sum(len(f["heldOut"]) for f in trained["foldModels"].values()) == 6


def test_finer_aerial_adds_only_review_hypotheses_and_rejects_mismatched_pixels(tmp_path):
    raw = json.loads((FIXTURE / "source.json").read_bytes())
    s = raw["scene"]
    image = Image.new("RGB", (s["image_width"], s["image_height"]))
    with Image.open(FIXTURE / "native.png") as crop:
        image.paste(crop, tuple(raw["crop"][:2]))
    # XYZ grid for this frozen scene. The live implementation determines these from registration.
    from scripts.ml.tiles import tile_xy_to_lonlat

    x, y = 121285568 / 256, 82335680 / 256
    west, north = tile_xy_to_lonlat(x, y, 19)
    east, south = tile_xy_to_lonlat(x + s["image_width"] / 256, y + s["image_height"] / 256, 19)
    scene = {
        **s,
        "region": {"provider": "google", "imagery_zoom": 19, "bounds": [west, south, east, north]},
    }
    roof = Polygon(raw["object"]["ring"])
    gsd = grid(scene)[1]
    assert roof_fold_detail.registered_detail(scene, image, roof, gsd, tmp_path) is None
    blank = Image.new("RGB", image.size, "white")
    assert roof_fold_detail.registered_detail(scene, blank, roof, gsd, REPORT / "imagery") is None
    native = fold_retrace.scene_prediction(
        scene, raw["object"], image, branches=False, detail_cache=tmp_path
    )
    with_cache = {**raw["object"], "roof_fold_prediction": native}
    extended = fold_retrace.scene_prediction(
        scene, with_cache, image, branches=False, detail_cache=REPORT / "imagery"
    )
    assert native["lines"] == extended["lines"]
    assert extended["detailImagery"]["registrationCorrelation"] > 0.86
    expected = json.loads((REPORT / "local-evaluation.json").read_bytes())["picturedRoof"]["after"]
    actual = [r for r in extended["visibleSeams"] if r.get("possibleKind") == "valley"]
    assert actual == expected["possibleValleys"] and len(actual) > 0
    # Losing the source must invalidate cached supplementary lines as well.
    fallback = fold_retrace.scene_prediction(
        scene,
        {**with_cache, "roof_fold_prediction": extended},
        image,
        branches=False,
        detail_cache=tmp_path,
    )
    assert fallback == native
