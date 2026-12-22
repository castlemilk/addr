"""A model may use the eave of a registered Fieldwork item, never its fold labels."""

import copy
import json
from pathlib import Path

import pytest
from PIL import Image
from scripts.ml import fieldwork_roof_outline as eaves
from scripts.ml import scene_valley_cache
from scripts.ml.roof_segment_model import face_data
from shapely import affinity
from shapely.geometry import LineString, Polygon, box, mapping


@pytest.fixture
def review(tmp_path):
    data = tmp_path / "data"
    directory = data / "scenes/test-roof"
    directory.mkdir(parents=True)
    photo = Image.linear_gradient("L").resize((160, 120)).convert("RGB")
    file = directory / "photo.png"
    photo.save(file)
    sha = eaves.fw.sha_file(file)
    file.rename(directory / (sha + ".png"))
    obj = {
        "id": "building",
        "kind": "building",
        "status": "candidate",
        "ring": [[30, 45], [100, 45], [100, 85], [30, 85]],
    }
    scene = {
        "id": "test-roof",
        "model_signature": "b" * 64,
        "image_sha256": sha,
        "image_width": 160,
        "image_height": 120,
        "objects": [obj],
        "meters_to_pixel": [[5, 0], [0, -5], [0, 0]],
    }
    raw = json.dumps(scene).encode()
    (directory / "latest.json").write_bytes(raw)
    out = eaves.stage(tmp_path, scene["id"], obj["id"], tmp_path / "stage")
    uid = eaves.item_id(scene, obj)
    item = json.loads((Path(out["stage"]) / "items" / (uid + ".json")).read_bytes())
    item["revision"] = 1
    receipt = {
        "document": copy.deepcopy(item),
        "revision": 1,
        "itemId": uid,
        "origin": eaves.fw.DEFAULT_REMOTE_URL,
        "projectId": eaves.fw.DEFAULT_PROJECT,
    }
    path = data / "fieldwork-sync" / item["projectId"] / "review/items" / (uid + ".json")
    eaves.fw.write_json(path, receipt)
    return data, scene, obj, raw, photo, item


def save_shape(item, polygon):
    crop = item["metadata"]["addr"]["crop"]
    local = affinity.translate(polygon, -crop["x0"], -crop["y0"])
    item["annotations"][0]["geometry"] = mapping(
        affinity.scale(local, 1 / crop["width"], 1 / crop["height"], origin=(0, 0))
    )
    item["revision"] += 1


def test_current_eave_only_and_revised_cache(review, monkeypatch):
    data, scene, obj, raw, photo, item = review
    monkeypatch.setattr(eaves, "read_item", lambda uid: item)
    calls = []

    def model(directory, scene_id, object_id, snapshot, image, polygon, gsd, engine, *, evidence):
        calls.append((directory, polygon, engine.VERSION, evidence))
        return {"lines": [], "roofFaces": [face_data(polygon, 0, gsd)], "apexes": []}

    monkeypatch.setattr(scene_valley_cache, "predict", model)

    def query():
        return eaves.query_if_registered(data, scene, obj, raw, photo)

    assert query()["outlineBasis"]["state"] == "pending" and not calls
    # An agent assessment, an edit to a valley, or a rotated starting vertex doesn't change the eave.
    item["revision"] = 2
    item["agentReviews"] = [{"decision": "looks_right"}]
    ring = item["annotations"][0]["geometry"]["coordinates"][0][:-1]
    item["annotations"][0]["geometry"]["coordinates"] = [ring[1:] + ring[:2]]
    item["annotations"].append(
        {
            "labelId": item["projectId"] + "-roof-valley",
            "geometry": mapping(LineString([(0.1, 0.2), (0.9, 0.9)])),
        }
    )
    assert query()["outlineBasis"]["state"] == "pending" and not calls
    notch = [(30, 45), (100, 45), (100, 85), (70, 85), (70, 64), (56, 64), (56, 85), (30, 85)]
    edited = Polygon(notch)
    save_shape(item, edited)
    result = query()
    assert result["outlineBasis"]["state"] == "draft" and result["modelRetrace"]["lines"] == []
    assert calls[-1][1].hausdorff_distance(edited) < 1e-9
    hole = list(box(37, 55, 45, 66).exterior.coords)
    with_hole = Polygon(notch, [hole])
    save_shape(item, with_hole)
    revised = query()
    assert revised["outlineBasis"]["sha256"] != result["outlineBasis"]["sha256"]
    assert calls[-1][0] != calls[-2][0] and len(calls[-1][1].interiors) == 1
    item["status"] = "approved"
    assert query()["outlineBasis"]["state"] == "approved"
    assert query()["outlineBasis"]["trainingEligible"] is False


@pytest.mark.parametrize(
    "reason", ["rejected", "ambiguous", "different-frame", "off-roof", "outage"]
)
def test_disputed_eave_never_falls_back_to_previous_model(review, monkeypatch, reason):
    data, scene, obj, raw, photo, item = review
    if reason == "rejected":
        item["status"] = "rejected"
    elif reason == "ambiguous":
        item["annotations"].append(copy.deepcopy(item["annotations"][0]))
    elif reason == "different-frame":
        item["metadata"]["addr"]["crop"]["x0"] += 1
    elif reason == "off-roof":
        save_shape(item, box(105, 50, 110, 55))

    def get(uid):
        if reason == "outage":
            raise eaves.PullError("test failure")
        return item

    monkeypatch.setattr(eaves, "read_item", get)
    out = eaves.query_if_registered(data, scene, obj, raw, photo, study=True)
    assert out["outlineBasis"]["state"] == ("unavailable" if reason == "outage" else "invalid")
    assert "modelRetrace" not in out


def test_crease_must_stay_inside_through_elbow_and_courtyard():
    notch = [(0, 0), (20, 0), (20, 20), (12, 20), (12, 10), (8, 10), (8, 20), (0, 20)]
    roof = Polygon(notch, [box(2, 2, 4, 4).exterior.coords])
    graph = {"lines": [], "roofFaces": [face_data(roof, 0, 1)], "visibleSeams": [], "apexes": []}
    assert eaves.fits_eave(graph, roof, 1)
    for stroke in [[(6, 15), (14, 15)], [(1, 3), (6, 3)]]:
        assert not eaves.fits_eave({**graph, "visibleSeams": [{"points": stroke}]}, roof, 1)
    assert not eaves.fits_eave({**graph, "apexes": [{"point": (3, 3)}]}, roof, 1)
    assert not eaves.fits_eave(
        {**graph, "roofFaces": [face_data(box(0, 0, 20, 20), 0, 1)]}, roof, 1
    )
