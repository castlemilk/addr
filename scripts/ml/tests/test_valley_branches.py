"""Freeze the separation between automatic typing, inspection suggestions and subpixel human marks."""

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scripts.ml import fold_retrace, valley_branches
from scripts.ml.scene_roof_network import grid
from scripts.ml.tiles import tile_xy_to_lonlat
from shapely.geometry import Polygon

DOCS = Path(__file__).resolve().parents[3] / "docs/mooroolbark-residential"


def test_branch_gate_requires_independent_eave_and_image_support():
    x = np.zeros((6, 19), dtype=np.float32)
    x[:, [2, 5, 12, 13]] = 1
    for row, column in enumerate([2, 5, 12, 13], start=1):
        x[row, column] = 0
    x[5, 3] = 1
    assert valley_branches.structural_evidence(x).tolist() == [
        True,
        False,
        False,
        False,
        False,
        False,
    ]
    params, digest = valley_branches.checkpoint()
    policy, policy_sha = valley_branches.selection_policy()
    assert policy["checkpointSha256"] == digest
    assert fold_retrace.model_identity()["branchPolicySha256"] == policy_sha
    assert np.isfinite(params["value"]).all()
    calibration = next(row for row in policy["validation"] if row["cut"] == policy["automatic"])
    assert calibration["matched"] >= 8
    assert calibration["matched"] >= 0.65 * calibration["drawn"]
    assert calibration["unmatched"] <= 0.01 * policy["validationRoofs"]


def test_frozen_255a_replays_with_labels_hidden_and_suggestions_stay_untyped():
    fixture = json.loads((DOCS / "255a-manchester/source.json").read_bytes())
    scene, roof = fixture["scene"], fixture["object"]
    image = Image.new("RGB", (scene["image_width"], scene["image_height"]))
    with Image.open(DOCS / "255a-manchester/native.png") as chip:
        image.paste(chip, tuple(fixture["crop"][:2]))
    x, y = 121285568 / 256, 82335680 / 256
    west, north = tile_xy_to_lonlat(x, y, 19)
    east, south = tile_xy_to_lonlat(x + image.width / 256, y + image.height / 256, 19)
    scene = {
        **scene,
        "region": {"provider": "google", "imagery_zoom": 19, "bounds": [west, south, east, north]},
    }
    kwargs = dict(detail_cache=DOCS / "valley-training/imagery")
    old = fold_retrace.scene_prediction(scene, roof, image, branches=False, **kwargs)
    new = fold_retrace.scene_prediction(scene, roof, image, junctions=False, **kwargs)
    report = json.loads((DOCS / "valley-branches/255a.json").read_bytes())
    assert not [r for r in new["lines"] if r["kind"] == "valley"]
    for name, trace in (("before", old), ("after", new)):
        assert [r for r in trace["visibleSeams"] if r.get("possibleKind") == "valley"] == report[
            name
        ]["possible"]
    assert len(report["before"]["assistedSeamMatches"]) == 3
    assert len(report["after"]["assistedSeamMatches"]) == 5
    assert not valley_branches.generate(
        Image.new("RGB", image.size), Polygon(roof["ring"]), grid(scene)[1]
    )[0].size
    assert (
        fold_retrace.scene_prediction(
            scene, {**roof, "roof_line_edits": {"checked": True}}, image, **kwargs
        )
        is None
    )


def test_branch_reports_bind_distinct_test_roofs_and_keep_every_human_mark():
    report = json.loads((DOCS / "valley-branches/human-edits.json").read_bytes())
    cases = [s for r in report["perRoof"] for s in r["strokes"]]
    missing = [c for c in cases if c["baseline"] == "missing"]
    skipped = [c for c in cases if c["baseline"] == "skipped"]
    assert len(cases) == 22 and len(missing) == 5 and len(skipped) == 8
    assert sum(s["availableAfter"] for s in missing) == 4
    unresolved = next(s for s in missing if not s["availableAfter"])
    assert unresolved["lengthM"] < unresolved["nativeCmPerPixel"] / 100
    assert sum(s["afterTwo"] for s in skipped) > sum(s["beforeTwo"] for s in skipped)
    training = json.loads(valley_branches.WEIGHTS.with_suffix(".json").read_bytes())
    tile_ids = set()
    for tile in ("2600-1199", "2598-1199", "2601-1197"):
        result = json.loads((DOCS / "valley-branches" / (tile + ".json")).read_bytes())
        assert tile not in training["trainingTiles"] + training["validationTiles"]
        assert (
            result["checkpointSha256"]
            == hashlib.sha256(valley_branches.WEIGHTS.read_bytes()).hexdigest()
        )
        ids = {r["building"] for r in result["perRoof"]}
        assert len(ids) == result["roofs"] and not ids.intersection(tile_ids)
        tile_ids.update(ids)
        for view in result["totals"].values():
            assert view["matched"] + view["missed"] == result["valleys"]
