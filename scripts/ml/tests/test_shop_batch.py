from copy import deepcopy
from types import SimpleNamespace

import pytest
from scripts.ml import fieldwork_review as fw
from scripts.ml.experiments.roof_benchmark import shop_batch_feedback
from scripts.ml.experiments.roof_benchmark.shop_batch import (
    area_comparison,
    boundary_recheck,
    registered_area_agreement,
    site_inventory,
    wall_on_room,
)
from scripts.ml.experiments.roof_benchmark.shop_batch_feedback import score_row
from scripts.ml.experiments.roof_benchmark.shop_batch_fieldwork import shop_number, site_items
from scripts.ml.experiments.roof_benchmark.shop_batch_queue import review_waves
from scripts.ml.experiments.roof_benchmark.shop_plan_alignment import bay_from_plan, register_plan
from shapely.geometry import Polygon, box, mapping


def test_shop_suffix_and_unique_successor_are_preserved(monkeypatch):
    def proposal(key, number, parent=None):
        return {
            "id": key,
            "metadata": {
                "addr": {
                    "unit": number,
                    "pfi": 10,
                    "physicalItemId": "block",
                    "parentItemId": parent,
                }
            },
        }

    rows = [
        proposal("older", "SHOP 2A"),
        proposal("new", "UNIT 2A", "older"),
        proposal("paired", "SHOP 9-10"),
    ]
    monkeypatch.setattr(fw, "_list_all", lambda *args: rows)
    assert shop_number(" SHOP  2A ") == "2A"
    assert site_items(None, "project", "block") == {"2A": rows[1], "9-10": rows[2]}
    rows.append(proposal("rival", "SHOP 2A", "older"))
    with pytest.raises(ValueError, match="Conflicting"):
        site_items(None, "project", "block")


def test_missing_indoor_room_preserves_verified_lot_without_publishing_it(tmp_path):
    osm, parcels, addresses = [tmp_path / name for name in ("osm", "parcels", "addresses")]
    osm.write_text('<osm version="0.6"/>')
    prop = {
        "parcel_plan_number": "PS1",
        "parcel_status": "A",
        "parv_status": "A",
        "parcel_lot_number": "4A",
        "parcel_spi": "4A/PS1",
        "OBJECTID": 44,
    }
    fw.write_json(
        parcels,
        {"features": [{"properties": prop, "geometry": mapping(box(145, -38, 145.01, -37.99))}]},
    )
    addr = {
        "blg_unit_type": "SHOP",
        "blg_unit_id_1": 4,
        "house_number_1": 191,
        "house_number_2": 195,
        "OBJECTID": 22,
        "pfi": 222,
        "is_primary": "Y",
        "property_status": "A",
        "locality_name": "MOOROOLBARK",
        "state": "VIC",
        "postcode": "3138",
        "road_name": "HULL",
        "road_type": "ROAD",
    }
    fw.write_json(
        addresses,
        {
            "features": [
                {
                    "properties": addr,
                    "geometry": {"type": "Point", "coordinates": [145.005, -37.995]},
                }
            ]
        },
    )
    files = {"openStreetMap": osm, "vicmapParcel": parcels, "vicmapAddress": addresses}
    spec = {
        "plan": "PS1",
        "street": "Hull Road",
        "house": "191-195",
        "locality": "Mooroolbark",
        "cases": {},
        "registerExtracts": {k: {"sha256": fw.sha_file(path)} for k, path in files.items()},
    }
    shop = {"id": "roof-4", "metadata": {"addr": {"pfi": 222, "groundParcels": ["4A/PS1"]}}}
    frozen = {"shops": {"4": shop}, "priorEstimateUnits": [], "selectedUnits": []}
    rows, features = site_inventory(spec, frozen, osm, parcels, addresses, None)
    assert len(rows) == 1 and features == []
    assert rows[0]["status"] == "needs-room-or-dimensioned-plan"
    assert (
        rows[0]["registeredLot"] == "4A/PS1"
        and rows[0]["pfi"] == 222
        and "grossAreaM2" not in rows[0]
    )


def test_entrance_wall_follows_both_rooms_and_all_intermediate_nodes():
    points = {
        "a": (0, 0),
        "b": (1, 0),
        "c": (2, 0),
        "d": (2, 1),
        "e": (0, 1),
        "f": (2, -1),
        "g": (0, -1),
    }
    room = ["a", "b", "c", "d", "e", "a"]
    corridor = ["c", "b", "a", "g", "f", "c"]
    assert wall_on_room(room, points, ["c", "b", "a"], corridor).length == 2
    assert list(
        wall_on_room(
            room, points, ["b", "a"], corridor, first_metres=0.25, metric=lambda g: g
        ).coords
    ) == [(1, 0), (0.75, 0)]
    for length in (0, -1, 1.5, float("nan"), True):
        with pytest.raises(ValueError, match="source wall"):
            wall_on_room(
                room, points, ["b", "a"], corridor, first_metres=length, metric=lambda g: g
            )
    with pytest.raises(ValueError, match="straight measured edge"):
        wall_on_room(room, points, ["a", "b", "c"], corridor, first_metres=1, metric=lambda g: g)
    for nodes in (["a", "c"], ["b", "c", "d"], ["a", "b", "a"]):
        with pytest.raises(ValueError):
            wall_on_room(room, points, nodes, corridor)


def test_shared_wall_recheck_uses_both_legs_and_counts_neighbour_as_context(monkeypatch):
    nodes = dict(
        zip(
            "abcdefg",
            [
                (145, -38),
                (145.002, -38),
                (145.002, -37.999),
                (145.001, -37.999),
                (145.001, -37.998),
                (145, -37.998),
                (145.002, -37.998),
            ],
            strict=True,
        )
    )
    ways = {"A": list("abcdefa"), "B": list("dcged")}
    room = Polygon([nodes[n] for n in ways["A"]])
    other = Polygon([nodes[n] for n in ways["B"]])
    src = {
        "id": "saved",
        "metadata": {
            "addr": {
                "sceneId": "scene",
                "pfi": 32,
                "roomWayId": "A",
                "roomVersion": 3,
                "physicalRoofItemId": "roof",
                "workingEstimateSha256": "prior",
            }
        },
    }
    frozen = {"occupancyDocuments": {"32": src}}
    rows = [
        {"unit": "32", "pfi": 32, "roomWayId": "A", "roomVersion": 3},
        {"unit": "1", "registeredLot": "lot-1", "roomWayId": "B", "roomVersion": 1},
    ]
    lots = [{"properties": {"parcel_spi": "lot-1"}, "geometry": mapping(other)}]
    walls = [
        {"id": name, "nodes": ends, "role": "shared-wall", "note": name}
        for name, ends in [("west", ["e", "d"]), ("south", ["d", "c"])]
    ]
    check = {
        "unit": "32",
        "neighbour": "1",
        "existingNote": "Retain",
        "neighbourNote": "Ground",
        "walls": walls,
    }
    spec = {
        "boundaryRecheck": check,
        "priorEstimateFollowUp": {"unit": "32", "itemId": "saved"},
        "physicalRoofItemId": "roof",
    }
    monkeypatch.setattr(
        "scripts.ml.experiments.roof_benchmark.shop_batch.roof_geometry", lambda *args: room
    )
    scenes = SimpleNamespace(verify_image=lambda key: {"model": {}})
    marks = boundary_recheck(spec, frozen, rows, lots, ways, nodes, scenes)
    assert [m["properties"]["role"] for m in marks] == [
        "existing-enclosure",
        "neighbour-ground",
        "shared-wall",
        "shared-wall",
    ]
    assert all(m["properties"]["estimateItemId"] == "saved" for m in marks)
    rows[1]["status"] = "selected-for-review"
    assert boundary_recheck(spec, frozen, rows, lots, ways, nodes, scenes) == marks
    # The neighbour's editable proposal already draws its registered ground.
    rows[1]["estimateBasis"] = "registered-ground"
    simultaneous = boundary_recheck(spec, frozen, rows, lots, ways, nodes, scenes)
    assert [m["id"] for m in simultaneous] == [
        m["id"] for m in marks if m["properties"]["role"] != "neighbour-ground"
    ]
    for invalid in [walls[:1], walls + walls[:1]]:
        check["walls"] = invalid
        with pytest.raises(ValueError, match="entire shared wall exactly once"):
            boundary_recheck(spec, frozen, rows, lots, ways, nodes, scenes)


def test_photographed_door_needs_a_real_wall_and_source():
    evidence = {
        "status": "photo-numbered",
        "sources": {"photo": "https://example.org/shop"},
        "walls": [],
        "description": "Number on glass, threshold depth unresolved.",
    }
    assert not fw._documented_shop_access({"entranceEvidence": evidence})
    for coords in (["wrong"], [[0, 0], [0, 100]], [[0, 1], [0, 1]]):
        evidence["walls"] = [{"geometry": {"type": "LineString", "coordinates": coords}}]
        assert not fw._documented_shop_access({"entranceEvidence": evidence})
    evidence["walls"] = [
        {"geometry": {"type": "LineString", "coordinates": [[145, -37], [145.001, -37]]}}
    ]
    assert fw._documented_shop_access({"entranceEvidence": evidence})
    assert not fw._documented_shop_access({"entranceEvidence": {**evidence, "sources": {}}})
    assert fw._documented_shop_access(
        {"entranceEvidence": {**evidence, "status": "route-only", "walls": []}}
    )


def test_scores_keep_unmeasured_shops_in_coverage_and_report_each_regression():
    ref = {"scope": "numbered-shop-floor-area", "m2": 100, "url": "https://example.org/floor-area"}
    rows = [
        {
            "unit": "2",
            "roofId": "roof-2",
            "roofAreaM2": 60,
            "grossAreaM2": 65,
            "areaReference": None,
        },
        {
            "unit": "12",
            "roofId": "roof-12",
            "roofAreaM2": 95,
            "grossAreaM2": 94,
            "areaReference": ref,
        },
    ]
    earlier = {"roofId": "roof-30", "floorAreaM2": 84, "grossAreaM2": 86}
    result = area_comparison(rows, earlier)
    assert (result["shopCount"], result["matchedUnitCount"]) == (2, 1)
    assert [r["unit"] for r in result["byUnit"]] == ["12"]
    assert result["methods"]["roof"]["meanAbsoluteErrorM2"] == 5
    assert result["methods"]["room"]["meanAbsolutePercentError"] == 6
    assert result["byUnit"][0]["estimateM2"]["scaledFloorArea"] == pytest.approx(94 * 84 / 86)
    assert area_comparison(rows[:1])["methods"]["room"]["meanAbsoluteErrorM2"] is None
    for bad in ({"scope": "land"}, {"m2": float("nan")}, {"url": ""}):
        with pytest.raises(ValueError):
            area_comparison([{**rows[1], "areaReference": {**ref, **bad}}])
    with pytest.raises(ValueError, match="Calibration shop"):
        area_comparison(rows, {**earlier, "roofId": "roof-2"})
    with pytest.raises(ValueError, match="level scope"):
        area_comparison([{**rows[1], "levelEvidence": {"comparableToFootprint": False}}])
    with pytest.raises(ValueError, match="once"):
        area_comparison([rows[1], rows[1]])


def test_registered_reports_measure_land_agreement_on_the_same_shops():
    ref = {
        "scope": "registered-site-area",
        "addressPfi": 10,
        "registeredLot": "9/SP1",
        "m2": 95,
        "url": "https://example.org/ground",
        "documentSha256": "f" * 64,
    }
    row = {
        "unit": "9-10",
        "pfi": 10,
        "registeredLot": "9/SP1",
        "roofAreaM2": 92,
        "grossAreaM2": 96,
        "registeredAreaReference": ref,
    }
    result = registered_area_agreement([row, {"unit": "11"}])
    assert (result["matchedUnits"], result["batchUnits"]) == (1, 2)
    assert (
        result["beforeMeanAbsoluteDifferenceM2"] == 3
        and result["afterMeanAbsoluteDifferenceM2"] == 1
    )
    for incorrect in (
        {"m2": True},
        {"scope": "numbered-shop-floor-area"},
        {"registeredLot": "10/SP1"},
        {"addressPfi": 11},
    ):
        with pytest.raises(ValueError, match="corresponding numbered lot"):
            registered_area_agreement([{**row, "registeredAreaReference": {**ref, **incorrect}}])


def test_review_waves_count_street_identities_once_and_queue_missing_evidence():
    units = ["1", "2", "3", "4A", "9-10", "12"]
    frozen = {
        "roof": {"id": "whole", "title": "Shared roof"},
        "origin": "fw",
        "project": "project",
        "occupancyDocuments": {},
        "cursor": "10",
        "priorEstimateUnits": ["1"],
        "shops": {},
    }
    rows, addresses, parcels = [], [], []
    for index, unit in enumerate(units):
        lot = "9" if unit == "9-10" else unit
        left = 145.0 + index * 0.0001
        right = 145.0 + (index + 1) * 0.0001
        ground = box(left, -38, right, -37.9999)
        rows.append(
            {
                "unit": unit,
                "roofId": "r" + unit,
                "registeredLot": lot + "/P",
                "lotNumber": lot,
                "officialAddressId": str(index),
                "roomWayId": "" if unit == "12" else "w" + unit,
            }
        )
        addresses.append(
            {
                "properties": {"OBJECTID": index, "pfi": index},
                "geometry": mapping(ground.centroid) if unit != "12" else None,
            }
        )
        parcels.append(
            {
                "geometry": mapping(ground),
                "properties": {
                    "parv_status": "A",
                    "parcel_status": "A",
                    "parv_z_level": "G",
                    "parcel_spi": lot + "/P",
                },
            }
        )
        frozen["shops"][unit] = {"id": "r" + unit, "metadata": {"addr": {"pfi": index}}}
    verified = {
        "registeredUnits": 6,
        "origin": "fw",
        "fromCursor": "10",
        "toCursor": "12",
        "beforeEstimateUnits": ["1"],
        "afterEstimateUnits": ["1", "2"],
        "newEstimates": {"2": {"roofSourceId": "r2", "itemId": "footprint2"}},
    }

    def plan(rs, result=verified, start="4A"):
        return review_waves(rs, frozen, result, addresses, parcels, 3, start)

    result = plan(rows)
    assert result == plan(rows[::-1])
    assert result["queueCount"] == 4 and result["waves"][0]["startUnit"] == "4A"
    shops = {s["unit"]: s for w in result["waves"] for s in w["shops"]}
    assert set(shops) == {"3", "4A", "9-10", "12"} and [
        len(w["shops"]) for w in result["waves"]
    ] == [3, 1]
    assert "4A" in shops["3"]["sharedGroundEdgesM"] and shops["3"]["coveredNeighbours"] == ["2"]
    assert result["waves"][0]["neighbourEvidenceLinks"] == {
        "2": "fw/?project=project&item=footprint2"
    }
    assert shops["9-10"]["astraChecks"] == ["Check street unit 9-10 against registered lot 9"]
    assert len(shops["12"]["astraChecks"]) == 2
    assert result["waves"][0]["ordinaryAstraAuditUnit"] in {"3", "4A"}
    assert result["waves"][1]["ordinaryAstraAuditUnit"] is None
    with pytest.raises(ValueError, match="inventory"):
        plan(rows + rows[:1])
    with pytest.raises(ValueError, match="inventory"):
        plan(rows, {**verified, "fromCursor": "11"})
    with pytest.raises(ValueError, match="waiting"):
        plan(rows, start="2")


def test_human_score_requires_a_source_bound_checked_enclosure_and_same_cohort():
    origin, project = fw.DEFAULT_REMOTE_URL, fw.DEFAULT_PROJECT
    unit = "shop-2"
    crop = {"x0": 10, "y0": 3, "width": 20, "height": 20}
    meta = {
        "crop": crop,
        "base": {"imageSha256": "source"},
        "targetIds": ["enclosure"],
        "roofPortionItemId": "roof-2",
        "trainingEligible": False,
    }

    def ring(width):
        return [[2, 2], [2 + width, 2], [2 + width, 12], [2, 12]]

    def mark(width):
        return {
            "id": "enclosure",
            "properties": {"addr": {"objectId": "enclosure"}},
            "geometry": {
                "type": "Polygon",
                "coordinates": fw.normalized_polygon([ring(width)], 20, 20),
            },
        }

    base = {
        "id": unit,
        "source": {"imageSha256": "crop"},
        "metadata": {"addr": meta},
        "annotations": [mark(9)],
    }
    parent = {**deepcopy(base), "id": "roof-2", "annotations": [mark(8)]}
    receipt = {
        "itemId": unit,
        "document": base,
        "revision": 1,
        "origin": origin,
        "projectId": project,
        "family": fw.OCCUPANCY_FAMILY,
    }
    doc = {**deepcopy(base), "revision": 3, "status": "approved", "annotations": [mark(10)]}
    export = {"origin": origin, "projectId": project, "cursor": "4"}
    event = {
        "source": "human:fieldwork",
        "actor": "user:reviewer",
        "changeActors": ["user:reviewer"],
        "origin": origin,
        "projectId": project,
        "pullCursor": "4",
        "cursor": "3",
        "itemId": unit,
        "revision": 3,
        "humanRevision": 2,
    }
    row = {
        "itemId": unit,
        "document": doc,
        "receiptRevision": 1,
        "originalEstimate": base["annotations"][0],
        "lastEventMatches": True,
        "fieldwork": event,
    }

    def score():
        return score_row(
            row, receipt, parent, export, {"pixel_to_meters": [[1, 0], [0, 1], [0, 0]]}
        )

    assert "scores" not in score()
    edit = {
        "source": "fieldwork-user-feedback",
        "status": "confirmed",
        "geometry_reviewed": True,
        "ring": ring(10),
    }
    doc["annotations"][0]["properties"]["addr"]["overrides"] = edit
    assert score()["scores"] == {
        "roof": {"iou": 0.8, "maxEdgeDifferenceM": 2},
        "room": {"iou": 0.9, "maxEdgeDifferenceM": 1},
    }
    edit["ring"] = ring(9)
    assert "scores" not in score()
    del edit["ring"]
    assert "scores" not in score()
    edit["ring"] = ring(10)
    event["actor"] = "agent:fieldwork:codex"
    assert "scores" not in score()
    doc["source"]["imageSha256"] = "unrelated"
    with pytest.raises(ValueError, match="source or scope"):
        score()


def test_human_replay_scores_retained_room_against_its_frozen_enclosure(monkeypatch, tmp_path):
    def doc(unit):
        return {
            "id": unit,
            "metadata": {"addr": {"sceneId": "scene", "base": {"modelSignature": "signature"}}},
            "source": {"imageSha256": "source"},
            "annotations": [],
        }

    old = doc("32")
    before = dict(
        origin="origin",
        project="project",
        shops={"17": {}, "32": {}},
        occupancyDocuments={"32": old},
    )
    fw.write_json(tmp_path / "before.json", before)
    fw.write_json(tmp_path / "review-links.json", {"17": {"itemId": "17"}})
    fw.write_json(
        tmp_path / "footprints.geojson",
        {
            "features": [
                {
                    "properties": {
                        "role": "existing-enclosure",
                        "unit": "32",
                        "estimateItemId": "32",
                    }
                },
                {"properties": {"role": "neighbour-ground", "unit": "1", "estimateItemId": "32"}},
            ]
        },
    )
    export = dict(
        origin="origin",
        projectId="project",
        cursor="10",
        estimates=[{"itemId": u} for u in ("17", "32")],
    )
    monkeypatch.setattr(
        shop_batch_feedback, "checked_receipt", lambda folder, item, origin: {"document": doc(item)}
    )
    monkeypatch.setattr(shop_batch_feedback, "locate", lambda *a, **k: None)
    monkeypatch.setattr(shop_batch_feedback, "scene_model", lambda *a: {})
    roof = {"iou": 0.6, "maxEdgeDifferenceM": 0.7}
    room = {"iou": 0.8, "maxEdgeDifferenceM": 0.3}
    monkeypatch.setattr(
        shop_batch_feedback,
        "score_row",
        lambda *a: {"status": "human-checked", "scores": {"roof": roof, "room": room}},
    )
    paired = shop_batch_feedback.replay(tmp_path, export, receipts=tmp_path)["batchComparison"]
    assert paired["humanChecked"] == paired["total"] == 2
    assert paired["byUnit"]["17"]["before"] == roof
    assert paired["byUnit"]["32"]["before"] == paired["byUnit"]["32"]["after"] == room
    old["annotations"].append({"id": "human-change"})
    fw.write_json(tmp_path / "before.json", before)
    with pytest.raises(ValueError, match="frozen enclosure differs"):
        shop_batch_feedback.replay(tmp_path, export, receipts=tmp_path)


def test_plan_registration_uses_only_external_controls_and_keeps_scale_isotropic():
    src = [[0, 0], [5, 1], [6, 8], [1, 9]]
    # Screen y points downward. This transform adds rotation as well as scale and translation.
    dst = [[0.4 * x + 0.3 * y + 110, 0.3 * x - 0.4 * y - 45] for x, y in src]
    result = register_plan(src, dst)
    assert result["metresPerPixel"] == pytest.approx(0.5)
    assert result["leaveOneControlOutMaxM"] < 1e-8
    assert bay_from_plan([[2, 2], [4, 2], [4, 8], [2, 8]], result).area == pytest.approx(3)
    for bad in ([[0, 0], [0, 0], [2, 3], [3, 6]], [[0, 0], [1, 1], [2, 2], [3, 3]]):
        with pytest.raises(ValueError, match="span the site"):
            register_plan(bad, dst)
