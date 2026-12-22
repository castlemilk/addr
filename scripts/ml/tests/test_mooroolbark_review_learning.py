import copy
import json
import sqlite3

import pytest
from scripts.ml.experiments.roof_benchmark import review_learning as learning
from scripts.ml.experiments.roof_benchmark.portion_feedback import assessed_feature
from shapely.geometry import box, mapping
from shapely.strtree import STRtree


def test_shape_inputs_exclude_review_outcomes_and_respect_native_aspect_ratio():
    before = box(0.1, 0.2, 0.7, 0.8)
    after = box(0.1, 0.2, 0.8, 0.8)
    doc = {
        "source": {"width": 200, "height": 100},
        "annotations": [
            {"labelId": learning.REVIEW + "-current", "geometry": mapping(before)},
            {"labelId": learning.REVIEW + "-proposed", "geometry": mapping(after)},
        ],
    }
    values = learning.features(doc)
    assert values[0] == pytest.approx(1 / 7)
    assert values[2] == pytest.approx(20 / (120 * 60) ** 0.5)
    doc["agentReviews"] = [{"decision": "approved"}]
    doc["annotations"][1]["properties"] = {"addr": {"overrides": {"status": "rejected"}}}
    doc["notes"] = "wrong"
    assert learning.features(doc) == values
    doc["annotations"][1]["geometry"] = mapping(box(-1, 0, 1, 1))
    with pytest.raises(ValueError, match="extends beyond"):
        learning.features(doc)


def test_grouped_trial_keeps_repeated_objects_tiles_and_ground_together():
    rows = [
        {
            "item": str(i),
            "scene": str(i),
            "image": str(i),
            "tiles": [str(i)],
            "objects": [str(i)],
            "_footprint": box(i * 4, 0, i * 4 + 2, 2),
            "features": [float(i)] * 5,
            "label": "rework" if i % 3 == 0 else "accept",
        }
        for i in range(16)
    ]
    rows[1]["_footprint"] = box(1, 1, 3, 3)
    rows[2]["tiles"] = ["1"]
    rows[3]["objects"] = ["2"]
    rows[4]["image"] = "3"
    rows[5]["scene"] = "4"
    learning.group_rows(rows)
    assert len({r["group"] for r in rows[:6]}) == 1
    repeated = copy.deepcopy(list(reversed(rows)))
    learning.group_rows(repeated)
    first, candidate = learning.replay(rows)
    second, _ = learning.replay(repeated)
    assert candidate["classes"] == ["accept", "rework"] and first == second
    assert len({r["fold"] for r in rows[:6]}) == 1
    assert first["baseline"]["reviewed"] == first["candidate"]["reviewed"] == 4
    for row in rows:
        row["label"] = "accept"
    assert learning.replay(rows)[1] is None


def test_attribution_and_cursor_are_required_for_human_decisions():
    event = {
        "source": "human:fieldwork",
        "origin": "origin",
        "projectId": learning.REVIEW,
        "pullCursor": "8",
        "actor": "workspace",
        "changeActors": ["workspace"],
        "humanRevision": 3,
        "revision": 4,
        "itemId": "item",
    }
    row = {"fieldwork": event, "itemId": "item"}
    assert learning.human_event(row, "8", "origin")
    assert not learning.human_event(row, "9", "origin")
    event["actor"] = "agent:fieldwork:codex"
    assert not learning.human_event(row, "8", "origin")


def test_assisted_measurement_binds_human_redraw_to_both_versions_and_keeps_holes():
    meta = {
        "targetIds": ["island"],
        "scope": "roof-covered portion of the property",
        "roofGroup": "g",
        "pfi": 3,
        "propertyId": "vic:3",
        "proposalId": "new",
        "sceneId": "s",
        "crop": {"x0": 10, "y0": 20, "width": 100, "height": 100},
        "base": {"imageSha256": "scene-sha", "modelSignature": "model"},
    }
    latest = {
        "revision": 1,
        "source": {"imageSha256": "chip"},
        "metadata": {"addr": meta},
        "annotations": [{"id": "island", "geometry": mapping(box(0, 0, 0.8, 0.8))}],
    }
    original = copy.deepcopy(latest)
    original["annotations"][0]["geometry"] = mapping(box(0, 0, 0.5, 0.8))
    row = {"item": "new", "original_item": "old", "revision": 3, "address": "a"}
    event = {
        "fieldwork": {"revision": 3, "humanRevision": 2},
        "itemStatus": "in_review",
        "trainingEligible": False,
        "allTargetGeometryChecked": True,
        "checkedTargetIds": ["island"],
        **{
            k: meta[k] for k in ("pfi", "propertyId", "roofGroup", "proposalId", "scope", "sceneId")
        },
        "targetFeedback": {
            "island": {
                "geometry": True,
                "editedRingFrame": [
                    [[10, 20], [90, 20], [90, 100], [10, 100]],
                    [[65, 65], [75, 65], [75, 75], [65, 75]],
                ],
            }
        },
    }
    model = {
        "centroid": {"lat": -37.8, "lon": 145.3},
        "pixel_to_meters": [[0.25, 0], [0, -0.25], [-10, 10]],
    }
    feature = assessed_feature(row, original, latest, event, model)
    p = feature["properties"]
    assert p["latest"]["iou"] == pytest.approx(6300 / 6400)
    assert p["latest"]["iou"] > p["original"]["iou"]
    assert p["assisted_review"] and p["human_redrew_geometry"] and not p["trainingEligible"]
    assert len(feature["geometry"]["coordinates"]) == 2
    event["allTargetGeometryChecked"] = False
    with pytest.raises(ValueError, match="does not bind"):
        assessed_feature(row, original, latest, event, model)


def test_only_terminal_successor_is_queued_and_a_fork_is_unresolved(tmp_path):
    fw = learning.fw
    origin = fw.DEFAULT_REMOTE_URL
    mark = {"id": "a", "geometry": mapping(box(0.1, 0.1, 0.9, 0.9))}
    h = fw.sha256(fw.canonical([mark]))
    inventory = []

    def publish(key, parent=None):
        meta = {
            "family": fw.COMMERCIAL_FAMILY,
            "set": "later",
            "pfi": 2,
            "propertyId": "VIC:2",
            "scope": "shop portion",
            "sceneId": "s",
            "roofGroup": "g",
            "proposalId": key,
            "targetIds": ["a"],
            "parentItemId": parent,
            "kind": "review-proposal",
            "trainingEligible": False,
            "base": {},
            "crop": {},
        }
        if parent:
            meta.update(parentRevision=1, baselineProposalId="first", parentTargetHash=h)
        doc = {
            "id": key,
            "revision": 1,
            "projectId": learning.REVIEW,
            "title": "Shop · 1 Brice",
            "adapter": "addr-scene",
            "tags": ["commercial-roof", "property-portion"],
            "metadata": {"addr": meta},
            "annotations": [mark],
            "source": {"imageSha256": "crop"},
        }
        (tmp_path / (key + ".json")).write_text(
            json.dumps(
                {
                    "document": doc,
                    "origin": origin,
                    "itemId": key,
                    "revision": 1,
                    "projectId": learning.REVIEW,
                    "family": fw.COMMERCIAL_FAMILY,
                }
            )
        )
        inventory.append(
            {
                "itemId": key,
                "status": "unreviewed",
                "revision": 1,
                "receiptRevision": 1,
                **{k: meta[k] for k in ("pfi", "roofGroup", "parentItemId", "set", "proposalId")},
            }
        )

    publish("first")
    publish("second", "first")
    publish("third", "second")
    paths, docs = learning.lineage(inventory, tmp_path, origin)
    queue, audit, stats = learning.commercial_work(
        inventory, {"origin": origin, "decisions": [], "cursor": "7"}, {"reviews": []}, paths, docs
    )
    assert (
        [row["item"] for row in queue] == ["third"] and len(audit) == 1 and stats["superseded"] == 2
    )
    publish("competing", "second")
    with pytest.raises(ValueError, match="competing successors"):
        learning.lineage(inventory, tmp_path, origin)


def test_physical_roof_receipt_binds_the_portion_and_a_parent_edit_reopens_it(tmp_path):
    origin = "http://localhost:8080"
    parent = {
        "family": learning.fw.COMMERCIAL_PHYSICAL_FAMILY, "set": "shared", "kind": "review-proposal",
        "trainingEligible": False, "unitPfis": [42], "roofGroup": "g", "sceneId": "s",
        "scope": "physical roof", "proposalId": "roof-v1", "targetIds": ["roof"],
    }
    physical = {
        "id": "parent", "revision": 1, "projectId": learning.REVIEW, "adapter": "addr-scene",
        "tags": ["commercial-roof", "physical-roof"], "metadata": {"addr": parent},
        "annotations": [{"id": "roof", "labelId": learning.REVIEW + "-proposed"}],
    }
    receipt = {"document": physical, "origin": origin, "projectId": learning.REVIEW,
               "itemId": "parent", "revision": 1, "family": parent["family"]}
    (tmp_path / "parent.json").write_text(json.dumps(receipt))
    roof_inventory = [{"itemId": "parent", "revision": 2, "receiptRevision": 1,
                       **{k: parent[k] for k in ("roofGroup", "set", "proposalId", "unitPfis", "targetIds")}}]
    portion = {"pfi": 42, "propertyId": "VIC:1", "roofGroup": "g", "physicalItemId": "parent", "physicalTargetId": "roof"}
    doc = {"metadata": {"addr": portion}, "title": "Unit 1 · Brice Avenue", "source": {"imageSha256": "image"}}
    docs = {"shop": doc}
    assert learning.physical_roof_documents(roof_inventory, docs, tmp_path, origin) == {"parent": physical}
    portion["physicalTargetId"] = "other"
    with pytest.raises(ValueError, match="unbound physical roof for portion"):
        learning.physical_roof_documents(roof_inventory, docs, tmp_path, origin)
    portion["physicalTargetId"] = "roof"
    event = {"family": parent["family"], "itemId": "parent", "targetFeedback": {"roof": {"geometry": True}}}
    inventory = [{"itemId": "shop", "pfi": 42, "roofGroup": "g", "revision": 1, "status": "unreviewed", "set": "shared"}]
    queue, _, _ = learning.commercial_work(inventory, {"origin": origin, "cursor": "8", "decisions": [event]},
                                           {"reviews": []}, [["shop"]], docs)
    assert "changed shared roof" in queue[0]["human_state"]
    event["targetFeedback"] = {"roof": {"status": "confirmed", "geometry_reviewed": True}}
    queue, _, _ = learning.commercial_work(inventory, {"origin": origin, "cursor": "8", "decisions": [event]},
                                           {"reviews": []}, [["shop"]], docs)
    assert queue[0]["human_state"] == "Awaiting human review"


def test_later_unit_binds_to_exact_published_roof_lot_intersection():
    def doc(x, annotations, **meta):
        return {
            "source": {"sceneId":"scene", "width":100, "height":100},
            "metadata": {"addr": {
                "sceneId":"scene", "base":{"imageSha256":"photo", "modelSignature":"model"},
                "crop":{"x0":x, "y0":0, "width":100, "height":100, "sourceWidth":200,
                        "sourceHeight":100, "sourceImageSha256":"photo"},
                **meta,
            }},
            "annotations":annotations,
        }

    def mark(id_, label, bounds):
        return {"id":id_, "labelId":learning.REVIEW+"-"+label, "geometry":mapping(box(*bounds)),
                "properties":{"addr":{"source":"vicmap-property" if label == "lot" else "agent"}}}

    roof = doc(0, [mark("r", "proposed", (.3,.1,.8,.8))], proposalId="roof-version", unitPfis=[1])
    unit = doc(40, [mark("lot-2-1", "lot", (.1,.2,.6,.7)), mark("u", "proposed", (.1,.2,.4,.7))],
               pfi=2, targetIds=["u"], physicalProposalId="roof-version", physicalTargetId="r")
    assert learning.matches_published_roof_intersection(unit, roof)
    partial = copy.deepcopy(unit)
    partial["annotations"][1]["geometry"] = mapping(box(.1,.2,.35,.7))
    assert not learning.matches_published_roof_intersection(partial, roof)
    wrong_frame = copy.deepcopy(unit)
    wrong_frame["metadata"]["addr"]["base"]["imageSha256"] = "new-photo"
    assert not learning.matches_published_roof_intersection(wrong_frame, roof)
    unit["metadata"]["addr"]["pfi"] = 3
    assert not learning.matches_published_roof_intersection(unit, roof)


def test_acquisition_withholds_a_clear_lot_when_the_photo_shows_reserved_ground(tmp_path):
    from scripts.ml.scene_confidence import geographic

    model = {
        "image_width": 512,
        "image_height": 512,
        "image_sha256": "sha",
        "model_signature": "sig",
        "centroid": {"lat": -37.8, "lon": 145.3},
        "pixel_to_meters": [[1, 0], [0, -1], [-256, 256]],
        "meters_to_pixel": [[1, 0], [0, -1], [256, 256]],
    }

    def footprint(x0, y0, x1, y1):
        return geographic({"ring": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]}, model)

    parcel = footprint(245, 245, 265, 265)
    protected = footprint(135, 135, 155, 155)
    assert not parcel.intersects(protected)
    path = tmp_path / "register.sqlite"
    with sqlite3.connect(path) as db:
        db.executescript("""CREATE TABLE coverage(pfi,title,street,number,government_property,roof_evidence,scene,surface,active,numbered,zone_context);
                         CREATE TABLE surface(id,geometry);
                         CREATE TABLE imagery(scene,signature,image_sha);
                         INSERT INTO coverage VALUES(1,'1 Brice','Brice','1','vic:1',0,'scene',1,1,1,'commercial');
                         INSERT INTO imagery VALUES('scene','sig','sha');""")
        db.execute("INSERT INTO surface VALUES(?,?)", (1, json.dumps(mapping(parcel))))
    collection, photos, counts = learning.acquire(
        path, set(), STRtree([protected]), {}, tmp_path, lambda *_: model, set()
    )
    assert (
        not collection["features"]
        and not photos
        and counts["review_crop_overlaps_earlier_material"] == 1
    )
