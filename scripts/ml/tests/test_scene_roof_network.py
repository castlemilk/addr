"""Frozen native-image regression checks for the roof drawing seen by reviewers."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from scripts.ml import query_scene_folds, validate_scene_folds
from scripts.ml import scene_fold_evidence as fold_evidence
from scripts.ml import scene_roof_network as network
from scripts.ml.roof_network_portfolio import process_scene, recipe_hash
from scripts.ml.scene_experiment import digest
from shapely.geometry import LineString, Polygon

ROOT = Path(__file__).resolve().parents[3]
CAMBRIDGE = ROOT / "docs/mooroolbark-residential"
CITY = Path(__file__).parent / "fixtures/scene-roof-network"


def read(file):
    return json.loads(file.read_bytes())


def test_connected_cambridge_drawing_and_garage_evidence():
    earlier = CAMBRIDGE / "cambridge-hips"
    result = CAMBRIDGE / "cambridge-network"
    source = read(earlier / "detector-input.json")
    assert digest(earlier / "original.png") == source["sourceSha256"]
    eave = Polygon(source["eave"]["ring"], source["eave"]["holes"])
    packet = read(result / "document-evidence.json")
    with Image.open(earlier / "original.png") as img:
        drawing = network.review_network(img, eave, source["lines"], source["gsd"], (packet, source["sourceSha256"]))
    archived = read(result / "prediction.json")
    assert drawing["status"] == "optical_fit"
    for actual, stored in zip(drawing["revised"], archived["reviewNetwork"]["lines"], strict=True):
        assert (actual["id"], actual["kind"]) == (stored["id"], stored["kind"])
        np.testing.assert_allclose(actual["points"], stored["points"], atol=0.00001, rtol=0)
    assert len(drawing["junctions"]) == 2
    assert 0.24 < drawing["maximumMoveM"] < 0.26
    assert not drawing["hipCandidates"] and len(drawing["hipAlternatives"]) == 3
    assert drawing["contextDecisions"][0]["interpretation"] == "gable_verge"
    human = read(result / "historical-marks.json")
    assert human["sourceSha256"] == source["sourceSha256"]
    gsd = source["gsd"]
    scores = validate_scene_folds.compare(drawing, [(r["kind"], np.asarray(r["points"]) * gsd)
                                                     for r in human["lines"]], lambda x: np.asarray(x) * gsd)
    for kind, before, after in (("ridge", 0.566, 0.791), ("valley", 0.815, 0.888)):
        for phase, expected in (("before", before), ("after", after)):
            m = scores[phase][kind]
            assert m["coveredM"] / m["referenceM"] == pytest.approx(expected, abs=0.001)


@pytest.mark.parametrize("case", ["com-811261", "com-802699", "com-811441"])
def test_other_building_families_follow_the_same_image_path(case):
    fixture = read(CITY / f"{case}.json")
    scene = fixture["scene"]
    assert digest(CITY / f"{case}.png") == scene["image_sha256"]
    with Image.open(CITY / f"{case}.png") as photo:
        row = network.inspect_roof(scene, fixture["object"], photo)
    # Ground reference only enters after inference. A later improvement can add supported lines.
    before = row["before"]
    after = row["revised"] or before
    assert [(x["id"], x["kind"]) for x in after] == [(x["id"], x["kind"]) for x in before]
    assert 0 <= row["maximumMoveM"] <= 0.80
    matrix = np.array(scene["meters_to_pixel"])
    def to_meters(xy):
        return (np.asarray(xy) - matrix[-1]) @ np.linalg.inv(matrix[:2])
    scores = validate_scene_folds.compare(row, fixture["heightFolds"], to_meters)
    for kind in network.KINDS:
        assert scores["after"][kind]["coveredM"] >= scores["before"][kind]["coveredM"] - 1e-5
    if case == "com-811261":
        assert scores["after"]["ridge"]["coveredM"] >= 20.9


def test_flat_cut_roof_and_foreign_document_are_handled_separately():
    fixture = read(CITY / "com-802699.json")
    scene, obj = fixture["scene"], fixture["object"]
    with Image.open(CITY / "com-802699.png") as image:
        assert network.inspect_roof(scene, {**obj, "roof_type": "flat"}, image)["status"] == "flat_model"
        assert network.inspect_roof(scene, {**obj, "clipped_by_frame": [0, 0, 256, 256]}, image)["status"] == "needs_wider_image"
        assert network.inspect_roof(scene, {**obj, "structure_kind": "shade-sail"}, image)["status"] == "excluded_structure"
        tiny = {"kind": "building", "id": "tiny", "ring": [[15, 15], [16, 15], [16, 16], [15, 16]]}
        assert network.inspect_roof(scene, tiny, image)["status"] == "below_fit_area"
        with pytest.raises(ValueError, match="different roof"):
            network.inspect_roof(scene, obj, image, evidence={"sceneId": scene["id"], "objectId": "neighbour", "packet": {}})
        with pytest.raises(ValueError, match="dimensions"):
            network.inspect_roof(scene, obj, image.crop((0, 0, 50, 50)))
    with pytest.raises(ValueError, match="square-pixel"):
        network.grid({"meters_to_pixel": [[1, 0], [0, -3], [0, 0]]})


def test_legacy_and_new_captures_same_result_with_or_without_batch(tmp_path):
    f = read(CITY / "com-811261.json")
    scene = {**f["scene"], "model_signature": "1" * 64, "objects": [f["object"]]}
    directory = tmp_path / "scenes" / scene["id"]
    directory.mkdir(parents=True)
    original = (CITY / "com-811261.png").read_bytes()
    aerial = directory / (hashlib.sha256(original).hexdigest() + ".png")
    aerial.write_bytes(original)
    latest = directory / "latest.json"
    latest.write_text(json.dumps(scene))
    args = (scene["id"], f["object"]["id"], scene["model_signature"])
    cold = query_scene_folds.query(tmp_path, *args)
    process_scene((latest, tmp_path / "roof-network", recipe_hash()))
    warm = query_scene_folds.query(tmp_path, *args)
    assert cold == warm and warm["status"] == "optical_fit"
    with pytest.raises(ValueError, match="changed"):
        query_scene_folds.query(tmp_path, *args[:2], "2" * 64)
    with pytest.raises(ValueError, match="Invalid roof"):
        query_scene_folds.query(tmp_path, "../other", *args[1:])
    # Even if a caller retains a snapshot ID, changed bytes invalidate the cached drawing.
    latest.write_text(json.dumps({**scene, "objects": [{**f["object"], "roof_type": "flat"}]}))
    assert query_scene_folds.query(tmp_path, *args)["status"] == "flat_model"
    aerial.write_bytes(b"substituted source")
    with pytest.raises(ValueError, match="Aerial bytes"):
        query_scene_folds.query(tmp_path, *args)


def test_missing_linework_is_seeded_on_native_grid():
    f = read(CITY / "com-802699.json")
    obj = {"id": "outline", "kind": "building", "ring": [[19, 30], [70, 30], [70, 68], [19, 68]]}
    with Image.open(CITY / "com-802699.png") as image:
        result = network.inspect_roof(f["scene"], obj, image)
    assert result["input"] == "aerial_seed"
    assert result["status"] in ("original", "flat_model", "optical_fit", "unresolved_form", "topology_guard")
    for edge in result.get("revised") or result.get("before", []):
        assert Polygon(obj["ring"]).buffer(0.001).covers(LineString(edge["points"]))


def test_blind_fieldwork_scores_require_verified_images_and_completed_drawings(tmp_path):
    from scripts.ml import fieldwork_fold_validation as blind
    from scripts.ml.fieldwork_review import DEFAULT_PROJECT

    item_dir = tmp_path / "items"
    item_dir.mkdir()
    source = "a" * 64
    crop = {"x0": 40, "y0": 20, "width": 100, "height": 80}
    row = {"sourceSha256": source, "crop": crop, "signature": "b" * 64, "pixelToMeters": [[0.2, 0], [0, -0.2], [0, 0]],
           "drawing": {"input": "saved_lines", "before": [{"id": "a", "kind": "ridge", "points": [[50, 36], [110, 36]]}],
                       "revised": [{"id": "a", "kind": "ridge", "points": [[50, 40], [110, 40]]}]}}
    frozen, receipt = tmp_path / "frozen.json", tmp_path / "receipt.json"
    frozen.write_text(json.dumps({"blind": row}))
    receipt.write_text(json.dumps({"frozenPredictionsSha256": digest(frozen), "items": [{"id": "blind", "sourceSha256": source}]}))
    item = {"id": "blind", "projectId": DEFAULT_PROJECT, "status": "unreviewed",
            "annotations": [{"labelId": DEFAULT_PROJECT + "-roof-ridge", "geometry": {"type": "LineString", "coordinates": [[.1, .25], [.7, .25]]}}],
            "revision": 2, "source": {"sha256": source}, "metadata": {"addr": {
                "base": {"modelSignature": row["signature"]}, "crop": crop, "worklist": "independent-roof-graph"}}}
    file = item_dir / "blind.json"
    file.write_text(json.dumps(item))
    assert blind.score(frozen, item_dir, receipt)["pending"] == ["blind"]
    item["status"] = "approved"
    file.write_text(json.dumps(item))
    result = blind.score(frozen, item_dir, receipt)
    assert not result["pending"]
    assert result["totals"]["before"]["ridge"]["matched"] == 0
    assert result["totals"]["after"]["ridge"]["matched"] == 1
    file.write_text(json.dumps({**item, "annotations": []}))
    assert blind.score(frozen, item_dir, receipt)["pending"] == ["blind"]
    file.write_text(json.dumps({**item, "source": {"sha256": "0" * 64}}))
    with pytest.raises(ValueError, match="registered"):
        blind.score(frozen, item_dir, receipt)
    frozen.write_text(frozen.read_text() + " ")
    with pytest.raises(ValueError, match="publication"):
        blind.score(frozen, item_dir, receipt)


def test_addressed_photo_and_plan_at_the_scene_entry_point(tmp_path):
    case = CAMBRIDGE / "cambridge-hips"
    source = read(case / "detector-input.json")
    gsd = source["gsd"]
    scene_id, oid, signature = "cambridge-original-crop", "dwelling", "a" * 64
    directory = tmp_path / "scenes" / scene_id
    directory.mkdir(parents=True)
    native = (case / "original.png").read_bytes()
    (directory / (source["sourceSha256"] + ".png")).write_bytes(native)
    with Image.open(case / "original.png") as im:
        width, height = im.size
    obj = {**source["eave"], "kind": "building", "id": oid, "roof_type": "mixed",
           "roof_lines": [{"kind": r["kind"], "line_meters": (np.asarray(r["points"]) * [gsd, -gsd]).tolist()}
                          for r in source["lines"]]}
    scene = {"id": scene_id, "model_signature": signature, "image_sha256": source["sourceSha256"],
             "image_width": width, "image_height": height, "objects": [obj],
             "meters_to_pixel": [[1 / gsd, 0], [0, -1 / gsd], [0, 0]]}
    (directory / "latest.json").write_text(json.dumps(scene))
    args = (tmp_path, scene_id, oid, signature)
    aerial = query_scene_folds.query(*args)
    file = tmp_path / "roof-network-evidence" / scene_id / signature / (oid + ".json")
    file.parent.mkdir(parents=True)
    evidence = read(CAMBRIDGE / "cambridge-network/document-evidence.json")
    file.write_text(json.dumps({"sceneId": scene_id, "objectId": oid, "packet": evidence}))
    reviewed = query_scene_folds.query(*args)
    assert reviewed["contextStatus"] == "verified_end" and len(reviewed["contextDecisions"]) == 1
    assert len(reviewed["hipAlternatives"]) == 3 < len(aerial["hipAlternatives"])
    assert reviewed["revised"] == aerial["revised"]
    file.write_text(json.dumps({"sceneId": scene_id, "objectId": "another-roof-on-same-image", "packet": evidence}))
    fallback = query_scene_folds.query(*args)
    assert fallback == {**aerial, "contextStatus": "evidence_needs_review"}


@pytest.fixture
def manchester():
    directory = CAMBRIDGE / "255a-manchester"
    fixture = read(directory / "source.json")
    assert digest(directory / "native.png") == fixture["nativeCropSha256"]
    scene, obj = fixture["scene"], fixture["object"]
    # Only the original roof crop is distributed. Its full-scene coordinates,
    # scale and real surrounds inside the fitter's margin are preserved.
    photo = Image.new("RGB", (scene["image_width"], scene["image_height"]))
    with Image.open(directory / "native.png") as chip:
        x, y, w, h = fixture["crop"]
        assert chip.size == (w, h)
        photo.paste(chip, (x, y))
    raw = network.inspect_roof(scene, obj, photo)
    return scene, obj, photo, raw


def test_stepped_roof_requires_new_branches_and_keeps_untyped_seams_separate(manchester, tmp_path):
    scene, obj, photo, raw = manchester
    unassisted = fold_evidence.assess(*manchester, review_dir=tmp_path)
    assert raw["status"] == "optical_fit" and len(raw["revised"]) == 7
    assert unassisted["foldAudit"]["weakJunctions"][0]["weakLines"] == ["fold-2", "fold-3", "fold-4"]
    result = fold_evidence.assess(*manchester)
    assert result["status"] == "image_reviewed" and len(result["revised"]) == 11
    assert result["before"] == raw["before"]
    assert [result[k]["supportedShare"] for k in ("beforeAudit", "fitAudit", "foldAudit")] == pytest.approx(
        [0.2343, 0.4017, 0.7668], abs=0.002)
    assert all("kind" not in s for s in result["visibleSeams"]) and len(result["visibleSeams"]) == 6
    assert not result["foldAudit"]["needsRetrace"] and not result["hipAlternatives"]
    assert {s["provider"] for s in result["reviewSources"]} == {"google", "esri"}
    for override in ({"roof_line_edits": {"checked": True}}, {"roof_type": "flat"}):
        other = {**obj, **override}
        assert not fold_evidence.assess(scene, other, photo, network.inspect_roof(scene, other, photo)).get("revised")


def test_review_rejects_wrong_image_outline_and_unchanged_topology(manchester, tmp_path):
    scene, obj, _, raw = manchester
    relative = Path(scene["id"]) / (obj["id"] + ".json")
    packet = read(fold_evidence.REVIEWS / relative)
    file = tmp_path / relative
    file.parent.mkdir(parents=True)
    crop_origin = np.asarray(packet["crop"][:2])
    prior = [{**r, "points": (np.asarray(r["points"]) - crop_origin).tolist()} for r in raw["revised"]]
    for change in ({"imageSha256": "0" * 64}, {"objectId": "neighbour"}, {"outlineSha256": "a" * 64},
                   {"modelSignature": "b" * 64}, {"lines": prior, "visibleSeams": []},
                   {"lines": [{"id": "off-roof", "kind": "hip", "points": [[0, 0], [3, 4]]}]}):
        file.write_text(json.dumps({**packet, **change}))
        result = fold_evidence.assess(*manchester, review_dir=tmp_path)
        assert result["reviewStatus"] == "needs_recheck" and result["revised"] == raw["revised"]
        assert result["status"] == "optical_fit"
    blank = Image.new("RGB", (scene["image_width"], scene["image_height"]))
    file.write_text(json.dumps(packet))
    result = fold_evidence.assess(scene, obj, blank, raw, review_dir=tmp_path)
    assert result["reviewStatus"] == "needs_recheck"
    assert not result["foldAudit"]["observedSegments"] and not result["foldAudit"]["needsRetrace"]
