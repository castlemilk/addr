"""Screen every registered shop, stage source-bound enclosure estimates and score published floor areas.

The input evidence file names the units selected for physical review and identifies dated sources by URL.
A door seen in a photograph can select a mapped wall. An exact mapped entrance needs its own node.
"""

import argparse
import csv
import json
import math
from itertools import pairwise
from pathlib import Path
from statistics import mean
from xml.etree import ElementTree

from shapely.affinity import affine_transform
from shapely.geometry import LineString, Polygon, mapping, shape
from shapely.ops import unary_union

from scripts.ml import fieldwork_review as fw
from scripts.ml.commercial_outline_corrections import to_geo
from scripts.ml.experiments.roof_benchmark.review_learning import (
    matches_published_roof_intersection,
)
from scripts.ml.experiments.roof_benchmark.stair_access import compare_site, local_metres
from scripts.ml.training.common import lonlat_to_pixel

WALL_LABELS = {
    "photo-numbered": ("photo-door-wall", "Photographed shop doorway wall", "#007766"),
    "photo-adjacent": ("photo-door-wall", "Photographed shop doorway wall", "#007766"),
    "frontage-only": ("shop-frontage-check", "Frontage to check for doorway", "#B75A05"),
    "route-only": ("shop-frontage-check", "Frontage to check for doorway", "#B75A05"),
    "unlocated": ("shop-frontage-check", "Frontage to check for doorway", "#B75A05"),
}


def read(path):
    return json.loads(Path(path).read_bytes())


def wall_on_room(
    room_ids, coordinates, node_ids, adjacent_ids=None, *, first_metres=None, metric=None
):
    """Require actual consecutive edges on the room and, when cited, on its neighbour."""
    if len(node_ids) < 2 or len(set(node_ids)) != len(node_ids):
        raise ValueError("A wall needs at least two different nodes in order")
    for ring in [room_ids] if adjacent_ids is None else [room_ids, adjacent_ids]:
        if not ring or ring[0] != ring[-1]:
            raise ValueError("A wall must be bound to a closed mapped ring")
        edges = {frozenset(pair) for pair in pairwise(ring)}
        if any(frozenset(pair) not in edges for pair in pairwise(node_ids)):
            raise ValueError(
                "A proposed doorway wall crosses a gap or leaves its declared room or neighbour"
            )
    wall = LineString([coordinates[i] for i in node_ids])
    if wall.length == 0 or not wall.is_simple:
        raise ValueError("Degenerate doorway wall")
    if first_metres is not None:
        if len(node_ids) != 2 or metric is None:
            raise ValueError("A distance from a mapped corner requires one straight measured edge")
        length = metric(wall).length
        if type(first_metres) not in (int, float) or not 0 < first_metres <= length:
            raise ValueError("The photo search interval must fall within the source wall")
        endpoint = wall.interpolate(first_metres / length, normalized=True)
        return LineString([wall.coords[0], endpoint.coords[0]])
    return wall


def area_comparison(rows, calibration=None):
    """Compare the same independently numbered shops on all methods. Retain individual losses."""
    if len({row["roofId"] for row in rows}) != len(rows) or len(
        {row["unit"] for row in rows}
    ) != len(rows):
        raise ValueError("Each shop and source item must occur once in a site batch")

    def positive(value):
        return type(value) in (int, float) and math.isfinite(value) and value > 0

    paired = [r for r in rows if r.get("areaReference")]
    columns = {"roof": "roofAreaM2", "room": "grossAreaM2"}
    factor = None
    if calibration:
        if any(r["roofId"] == calibration["roofId"] for r in rows):
            raise ValueError("Calibration shop cannot also appear in the evaluation batch")
        if not all(positive(calibration[k]) for k in ("floorAreaM2", "grossAreaM2")):
            raise ValueError("Calibration requires positive measured and estimated areas")
        factor = calibration["floorAreaM2"] / calibration["grossAreaM2"]
        columns["scaledFloorArea"] = "scaledFloorAreaM2"
    scored = []
    for row in paired:
        ref = row["areaReference"]
        if (row.get("levelEvidence") or {}).get("comparableToFootprint") is False:
            raise ValueError(
                "A published area with unresolved level scope cannot score a footprint"
            )
        if (
            ref["scope"] != "numbered-shop-floor-area"
            or not positive(ref["m2"])
            or not ref.get("url")
        ):
            raise ValueError("Only a positive, matched floor area can be used for scoring")
        if not all(positive(row[k]) for k in ("roofAreaM2", "grossAreaM2")):
            raise ValueError(
                "Both candidate areas must be positive and finite for every scored shop"
            )
        values = {**row, "scaledFloorAreaM2": row["grossAreaM2"] * factor if factor else None}
        errors = {name: values[column] - ref["m2"] for name, column in columns.items()}
        scored.append(
            {
                "unit": row["unit"],
                "referenceM2": ref["m2"],
                "source": ref["url"],
                "estimateM2": {name: values[column] for name, column in columns.items()},
                "signedErrorM2": errors,
            }
        )
    metrics = {}
    for name in columns:
        metrics[name] = {
            "meanAbsoluteErrorM2": mean(abs(r["signedErrorM2"][name]) for r in scored)
            if scored
            else None,
            "meanAbsolutePercentError": 100
            * mean(abs(r["signedErrorM2"][name]) / r["referenceM2"] for r in scored)
            if scored
            else None,
        }
    return {
        "matchedUnitCount": len(paired),
        "shopCount": len(rows),
        "byUnit": scored,
        "methods": metrics,
        "floorAreaCalibration": calibration,
        "floorAreaFactor": factor,
    }


def feature(key, geom, **properties):
    return {"type": "Feature", "id": key, "geometry": mapping(geom), "properties": properties}


def registered_area_agreement(rows):
    """Compare frozen roof and proposed ground areas with the same printed cadastral reports."""
    checks = []
    for row in rows:
        ref = row.get("registeredAreaReference")
        if not ref:
            continue
        if (
            ref["scope"] != "registered-site-area"
            or ref["addressPfi"] != row["pfi"]
            or ref["registeredLot"] != row["registeredLot"]
            or not ref.get("documentSha256")
            or not ref.get("url")
            or not all(
                type(a) in (int, float) and math.isfinite(a) and a > 0
                for a in (ref["m2"], row["roofAreaM2"], row["grossAreaM2"])
            )
        ):
            raise ValueError("A ground-area check needs the corresponding numbered lot and report")
        checks.append(
            {
                "unit": row["unit"],
                "referenceM2": ref["m2"],
                "source": ref["url"],
                "beforeAbsoluteDifferenceM2": abs(row["roofAreaM2"] - ref["m2"]),
                "afterAbsoluteDifferenceM2": abs(row["grossAreaM2"] - ref["m2"]),
            }
        )
    return {
        "scope": "Agreement with reported registered site areas, which share cadastral source data",
        "byUnit": checks,
        "matchedUnits": len(checks),
        "batchUnits": len(rows),
        "beforeMeanAbsoluteDifferenceM2": mean(r["beforeAbsoluteDifferenceM2"] for r in checks)
        if checks
        else None,
        "afterMeanAbsoluteDifferenceM2": mean(r["afterAbsoluteDifferenceM2"] for r in checks)
        if checks
        else None,
    }


def roof_geometry(doc, model):
    meta = doc["metadata"]["addr"]
    crop = meta["crop"]
    parts = [shape(a["geometry"]) for a in doc["annotations"] if a["id"] in meta["targetIds"]]
    if len(parts) != len(meta["targetIds"]) or not parts:
        raise ValueError(f"Incomplete roof portions on {doc['id']}")
    native = affine_transform(
        unary_union(parts), [crop["width"], 0, 0, crop["height"], crop["x0"], crop["y0"]]
    )
    return to_geo(native, model)


def boundary_recheck(spec, frozen, rows, lots, way_refs, nodes, scenes):
    """Map a preserved enclosure and each shared edge against the neighbouring registered lot."""
    pair = spec.get("boundaryRecheck")
    if not pair:
        return []
    unit, neighbour = pair["unit"], pair["neighbour"]
    by_unit = {row["unit"]: row for row in rows}
    a, b = by_unit[unit], by_unit[neighbour]
    doc = frozen["occupancyDocuments"][unit]
    meta = doc["metadata"]["addr"]
    if (
        unit == neighbour
        or unit != spec["priorEstimateFollowUp"]["unit"]
        or doc["id"] != spec["priorEstimateFollowUp"]["itemId"]
        or not b.get("roomVersion")
        or meta["roomWayId"] != a["roomWayId"]
        or meta["roomVersion"] != a["roomVersion"]
        or meta["physicalRoofItemId"] != spec["physicalRoofItemId"]
        or meta["pfi"] != a["pfi"]
    ):
        raise ValueError("The shared-wall review refers to a different enclosure")
    ring, other = way_refs[a["roomWayId"]], way_refs[b["roomWayId"]]
    room = Polygon([nodes[n] for n in ring])
    common = room.boundary.intersection(Polygon([nodes[n] for n in other]).boundary)
    model = scenes.verify_image(meta["sceneId"])["model"]
    saved = roof_geometry(doc, model)
    metric = local_metres(room.centroid.coords[0])
    if metric(saved).symmetric_difference(metric(room)).area > 0.0001:
        raise ValueError(
            "The existing enclosure has diverged from the mapped room; reconcile it first"
        )

    def mark(key, geom, role, text, subject=unit, **extra):
        return feature(
            key,
            geom,
            kind="boundary-recheck",
            unit=subject,
            role=role,
            note=text,
            estimateItemId=doc["id"],
            **extra,
        )

    items = [
        mark(
            f"unit-{unit}-existing",
            saved,
            "existing-enclosure",
            pair["existingNote"],
            sourceEstimateSha256=meta["workingEstimateSha256"],
        ),
    ]
    if b.get("status") != "selected-for-review" or b.get("estimateBasis") != "registered-ground":
        (lot,) = [
            shape(f["geometry"])
            for f in lots
            if f["properties"]["parcel_spi"] == b["registeredLot"]
        ]
        if lot.geom_type == "MultiPolygon" and len(lot.geoms) == 1:
            lot = lot.geoms[0]
        items.append(
            mark(
                f"unit-{neighbour}-ground-context",
                lot,
                "neighbour-ground",
                pair["neighbourNote"],
                subject=neighbour,
                registeredLot=b["registeredLot"],
            )
        )
    parts = []
    for wall in pair["walls"]:
        shared = wall["role"] == "shared-wall"
        adjacent = other if shared else way_refs[wall["adjacentWayId"]]
        edge = wall_on_room(ring, nodes, wall["nodes"], adjacent)
        if shared:
            parts.append(edge)
        length = metric(edge).length
        items.append(
            mark(
                f"unit-{unit}-{wall['id']}",
                edge,
                wall["role"],
                f"{wall['note']} Mapped length {length:.2f} m.",
                nodes=wall["nodes"],
                lengthM=length,
            )
        )
    if (
        not parts
        or not unary_union(parts).equals(common)
        or sum(p.length for p in parts) > common.length * (1 + 1e-9)
    ):
        raise ValueError("The marked lengths must cover the entire shared wall exactly once")
    return items


def site_inventory(spec, frozen, osm_file, parcel_file, address_file, scenes):
    for key, path in [
        ("openStreetMap", osm_file),
        ("vicmapParcel", parcel_file),
        ("vicmapAddress", address_file),
    ]:
        if fw.sha_file(path) != spec["registerExtracts"][key]["sha256"]:
            raise ValueError(f"{key} extract differs from the frozen source")
    xml = ElementTree.parse(osm_file)
    ways = {w.get("id"): w for w in xml.findall("way")}
    nodes = {n.get("id"): (float(n.get("lon")), float(n.get("lat"))) for n in xml.findall("node")}
    way_refs = {key: [n.get("ref") for n in w.findall("nd")] for key, w in ways.items()}
    lots = [
        f
        for f in read(parcel_file)["features"]
        if f["properties"]["parcel_plan_number"] == spec["plan"]
        and f["properties"]["parv_status"] == f["properties"]["parcel_status"] == "A"
    ]
    addresses = read(address_file)["features"]
    target = dict(house=spec["house"], street=spec["street"], locality=spec["locality"])
    site = compare_site(
        xml,
        [(str(f["properties"]["parcel_lot_number"]), shape(f["geometry"])) for f in lots],
        addresses,
        **target,
    )
    rows, features = [], []
    for match in site:
        unit = match["unit"]
        doc = frozen["shops"].get(unit)
        entry = spec["cases"].get(unit)
        rec = {
            "unit": unit,
            "officialAddressId": match["vicmap_address_id"],
            "lotNumber": match["lot_numbers_at_point"],
            "roomWayId": match["street_unit_room_ids"],
            "mappedDoorNodes": match["marked_door_ids"],
            "alreadyCovered": unit in frozen["priorEstimateUnits"],
            "status": "needs-public-evidence",
        }
        if unit in spec.get("leads", {}):
            rec.update(spec["leads"][unit])
        rows.append(rec)
        room_id = rec["roomWayId"]
        if not doc or match["parcel_count"] != 1:
            rec["status"] = "check-address-and-room"
            continue
        (lotf,) = [f for f in lots if str(f["properties"]["parcel_lot_number"]) == rec["lotNumber"]]
        (address,) = [
            f for f in addresses if f["properties"]["OBJECTID"] == rec["officialAddressId"]
        ]
        pin, lot = shape(address["geometry"]), shape(lotf["geometry"])
        meta = doc["metadata"]["addr"]
        if (
            int(address["properties"]["pfi"]) != meta["pfi"]
            or lotf["properties"]["parcel_spi"] not in meta["groundParcels"]
        ):
            raise ValueError(f"Fieldwork and register identify different properties for {unit}")
        metric = local_metres(pin.coords[0])
        rec.update(
            pfi=meta["pfi"],
            roofId=doc["id"],
            lotAreaM2=metric(lot).area,
            parcelId=lotf["properties"]["OBJECTID"],
            registeredLot=lotf["properties"]["parcel_spi"],
        )
        if not room_id or "|" in room_id:
            rec["status"] = (
                "needs-room-or-dimensioned-plan" if not room_id else "check-address-and-room"
            )
            continue
        room = Polygon([nodes[n] for n in way_refs[room_id]])
        if not room.is_valid or not room.covers(pin) or not lot.covers(pin):
            rec["status"] = "check-address-and-room"
            continue
        rec.update(roomVersion=int(ways[room_id].get("version")), grossAreaM2=metric(room).area)
        if rec["alreadyCovered"]:
            rec["status"] = "existing-estimate"
            continue
        if unit != rec["lotNumber"] and not entry:
            rec["status"] = "check-unit-and-lot-number"
        if not entry:
            continue
        if not entry.get("sources") or not entry.get("humanCheck") or not entry.get("evidence"):
            raise ValueError(f"Missing dated evidence or review question for {unit}")
        if not matches_published_roof_intersection(doc, frozen["roof"]):
            raise ValueError(f"Roof proposal no longer matches its source for {unit}")
        roof = roof_geometry(doc, scenes.verify_image(meta["sceneId"])["model"])
        mroof, mroom, mlot = metric(roof), metric(room), metric(lot)
        estimate = room
        basis = entry.get("estimateBasis", "mapped-room")
        if basis == "registered-ground":
            if lotf["properties"].get("parv_z_level") != "G":
                raise ValueError(f"Unit {unit} needs an explicit ground-level parcel")
            estimate = (
                lot.geoms[0] if lot.geom_type == "MultiPolygon" and len(lot.geoms) == 1 else lot
            )
            if estimate.geom_type != "Polygon" or not estimate.is_valid:
                raise ValueError(f"Unit {unit} needs a review of its multipart registered ground")
            rec.update(estimateBasis=basis, mappedRoomAreaM2=mroom.area, grossAreaM2=mlot.area)
        elif basis != "mapped-room":
            raise ValueError(f"Unknown footprint source for Unit {unit}")
        for key in ("levelEvidence", "tenancyEvidence", "registeredAreaReference"):
            if key in entry:
                rec[key] = entry[key]
        case_id = spec["itemPrefix"] + str(unit) + "-occupied-footprint"
        rec.update(
            status="selected-for-review",
            itemId=case_id,
            roofAreaM2=mroof.area,
            access=entry["access"],
            accessNote=entry["accessNote"],
            humanCheck=entry["humanCheck"],
            evidence=entry["evidence"],
            sources=entry["sources"],
            photoEvidence=entry.get("photoEvidence", []),
            areaReference=entry.get("areaReference"),
            walls=[],
            roofVsGroundIoU=mroof.intersection(mlot).area / mroof.union(mlot).area,
            roomVsGroundIoU=mroom.intersection(mlot).area / mroom.union(mlot).area,
        )
        if rec["access"] not in WALL_LABELS:
            raise ValueError(f"Unknown access evidence for {unit}")
        for wall in entry.get("walls", []):
            adjacent = way_refs[wall["adjacentWayId"]] if wall.get("adjacentWayId") else None
            geom = wall_on_room(
                way_refs[room_id],
                nodes,
                wall["nodes"],
                adjacent,
                first_metres=wall.get("searchMetresFromFirstNode"),
                metric=metric,
            )
            data = {**wall, "lengthM": metric(geom).length, "geometry": mapping(geom)}
            rec["walls"].append(data)
            features.append(
                feature(
                    f"unit-{unit}-{wall['id']}",
                    geom,
                    kind="door-search-wall",
                    unit=unit,
                    access=wall.get("evidenceLevel", rec["access"]),
                    **{k: v for k, v in data.items() if k != "geometry"},
                )
            )
        if rec["access"].startswith("photo-") and not rec["walls"]:
            raise ValueError(f"Photographic placement for {unit} needs an explicit wall")
        features.extend(
            [
                feature(f"unit-{unit}-estimate", estimate, kind="estimated-enclosure", **rec),
                feature(
                    f"unit-{unit}-roof-before", roof, unit=unit, kind="roof-proxy", itemId=doc["id"]
                ),
                feature(f"unit-{unit}-register", lot, unit=unit, kind="registered-ground"),
                feature(f"unit-{unit}-address", pin, unit=unit, kind="official-address-point"),
            ]
        )
    selected = {r["unit"] for r in rows if r["status"] == "selected-for-review"}
    if selected != set(spec["cases"]) or selected != set(frozen["selectedUnits"]):
        raise ValueError(f"Incomplete selected cohort: {selected}")
    if len(set(r["unit"] for r in rows)) != len(rows):
        raise ValueError("Ambiguous registered unit membership")
    estimates = [
        shape(f["geometry"]) for f in features if f["properties"]["kind"] == "estimated-enclosure"
    ]
    if any(
        g.intersection(h).area > 1e-16 for i, g in enumerate(estimates) for h in estimates[i + 1 :]
    ):
        raise ValueError(
            "Selected room footprints overlap. Check any shared or multi-level tenancies before combining them."
        )
    features.extend(boundary_recheck(spec, frozen, rows, lots, way_refs, nodes, scenes))
    return rows, features


def stage_review(spec, frozen, rows, features, out, root="."):
    project, origin = frozen["project"], frozen["origin"]

    def href(key):
        return f"{origin}/?project={project}&item={key}"

    stager = fw.SceneBundle(Path(root), project, set_id=spec["batchId"])
    selected = [r for r in rows if r["status"] == "selected-for-review"]
    by_unit = {r["unit"]: r for r in selected}
    labels = {"proposed": next(label for label in fw.LABELS if label["suffix"] == "proposed")}
    for suffix, name, color in WALL_LABELS.values():
        labels[suffix] = fw._label(suffix, name, color)
    context_styles = {
        "existing-enclosure": "proposed",
        "photographed-frontage": "photo-door-wall",
        "shared-wall": "shared-wall-check",
        "neighbour-ground": "neighbour-ground",
    }
    if spec.get("boundaryRecheck"):
        labels["shared-wall-check"] = fw._label(
            "shared-wall-check", "Shared wall to measure", "#AB510B"
        )
        labels["neighbour-ground"] = fw._label(
            "neighbour-ground", "Neighbouring registered lot", "#526D86"
        )
    label_ids = {stager.label_id(k) for k in labels}
    bounds = []
    map_marks = []
    proposals = {}
    members = {u: r["itemId"] for u, r in by_unit.items()}
    for f in sorted(features, key=lambda f: f["geometry"]["type"] != "Polygon"):
        props, geom = f["properties"], shape(f["geometry"])
        unit = props["unit"]
        if props["kind"] == "boundary-recheck":
            suffix = context_styles[props["role"]]
            mark_note = props["note"]
            item_id = props["estimateItemId"]
            members[spec["boundaryRecheck"]["unit"]] = item_id
            if geom.geom_type == "Polygon":
                bounds.append(geom)
        elif props["kind"] == "door-search-wall":
            row = by_unit[unit]
            item_id = row["itemId"]
            suffix = WALL_LABELS[props["access"]][0]
            mark_note = f"Unit {unit}. {props.get('note', row['accessNote'])} This marked wall is {props['lengthM']:.2f} m long."
        elif props["kind"] == "estimated-enclosure":
            row = by_unit[unit]
            item_id = row["itemId"]
            suffix = "proposed"
            description = (
                "Estimated ground footprint"
                if row.get("levelEvidence")
                else "Estimated enclosed footprint"
            )
            mark_note = (
                f"Unit {unit}. {description} {row['grossAreaM2']:.1f} m². {row['humanCheck']}"
            )
            bounds.append(geom)
            doc = frozen["shops"][unit]
            meta = doc["metadata"]["addr"]
            scene = stager.scenes.verify_image(meta["sceneId"])
            model = scene["model"]
            crop = meta["crop"]
            if (
                model["model_signature"] != meta["base"]["modelSignature"]
                or model["image_sha256"] != crop["sourceImageSha256"]
            ):
                raise ValueError(f"Original capture has changed for Unit {unit}")
            ring = lonlat_to_pixel(list(geom.exterior.coords)[:-1], model).tolist()
            holes = [lonlat_to_pixel(list(h.coords)[:-1], model).tolist() for h in geom.interiors]
            mark_id = "room-" + str(row["pfi"])
            label = f"Unit {unit} · {description.lower()} · {row['grossAreaM2']:.1f} m²"
            obj = fw._object_copy(
                {},
                mark_id,
                "other",
                label,
                ring,
                holes,
                "candidate",
                row["humanCheck"],
                source="agent-proposal:estimated-shop-footprint",
                extra_model={"estimated_enclosed_area_m2": row["grossAreaM2"]},
            )
            sources = {
                **row["sources"],
                "Mapped room": "https://www.openstreetmap.org/way/" + row["roomWayId"],
            }
            evidence = {
                "status": row["access"],
                "description": row["accessNote"],
                "sources": row["sources"],
                "walls": row["walls"],
            }
            data = {
                "pfi": row["pfi"],
                "unit": unit,
                "scope": "estimated enclosed shop footprint",
                "trainingEligible": False,
                "roofPortionItemId": doc["id"],
                "physicalRoofItemId": frozen["roof"]["id"],
                "roomWayId": row["roomWayId"],
                "roomVersion": row["roomVersion"],
                "registeredLot": row["registeredLot"],
                "addressId": row["officialAddressId"],
                "parcelId": row["parcelId"],
                "targetIds": [mark_id],
                "grossAreaM2": row["grossAreaM2"],
                "entranceEvidence": evidence,
                "humanCheck": row["humanCheck"],
                "sources": sources,
                "photoEvidence": row["photoEvidence"],
                "areaReference": row["areaReference"],
                "entranceMapItemId": spec["mapItemId"],
                "workingEstimateSha256": fw.sha256(fw.canonical(f)),
            }
            for key in (
                "estimateBasis",
                "mappedRoomAreaM2",
                "levelEvidence",
                "tenancyEvidence",
                "registeredAreaReference",
            ):
                if key in row:
                    data[key] = row[key]
            if row.get("levelEvidence"):
                data["scope"] = "estimated horizontal shop footprint"
            area = row["areaReference"]
            external = (
                f" The agent advertised {area['m2']:g} m² in the {area['date']} record."
                if area
                else ""
            )
            note_description = (
                description if row.get("levelEvidence") else "Estimated gross enclosure"
            )
            note = (
                f"Unit {unit}, {spec['address']}. {note_description} {row['grossAreaM2']:.1f} m².{external}\n\n"
                + row["evidence"]
                + "\n\n"
                + row["accessNote"]
                + "\n\nHuman check — "
                + row["humanCheck"]
                + "\n\nEntrance map\n"
                + href(spec["mapItemId"])
                + "\nRoof-covered lot\n"
                + href(doc["id"])
                + "\n\n"
                + "\n".join(k + "\n" + v for k, v in sources.items())
            )
            item = stager._scene_item(
                row["itemId"],
                f"Unit {unit} · {spec['address']} · "
                + (
                    description if row.get("levelEvidence") else "Estimated enclosed shop footprint"
                ),
                fw.OCCUPANCY_FAMILY,
                data,
                scene,
                [(obj, "proposed")],
                [],
                None,
                ["estimated-shop-footprint", spec["siteTag"], "unit-" + unit, row["access"]],
                note,
                fixed_crop=tuple(crop[k] for k in ("x0", "y0", "width", "height")),
            )
            if item["source"]["imageSha256"] != doc["source"]["imageSha256"]:
                raise ValueError(f"Unit {unit} has a different aerial crop")
            fw.check_item(item, label_ids)
            proposals[unit] = {
                "parentItemId": doc["id"],
                "parentAnnotationId": "lot-" + str(row["pfi"]) + "-1",
                "itemId": row["itemId"],
                "note": note + "\n\nEditable shop footprint\n" + href(row["itemId"]),
            }
        else:
            continue
        map_marks.append(
            {
                "id": f["id"],
                "labelId": stager.label_id(suffix),
                "geometry": f["geometry"],
                "notes": mark_note,
                "properties": {
                    "estimateItemId": item_id,
                    "unit": unit,
                    "role": props.get("role", props["kind"]),
                },
            }
        )
    center = unary_union(bounds).envelope.centroid
    digest = fw.sha256(fw.canonical(features))
    map_item = {
        "id": spec["mapItemId"],
        "projectId": project,
        "adapter": "map",
        "status": "unreviewed",
        "title": spec["mapTitle"],
        "source": {"center": list(center.coords[0]), "zoom": 19},
        "tags": [spec["siteTag"], "shop-entrance-map"],
        "annotations": map_marks,
        "metadata": {
            "addr": {
                "kind": "review-proposal",
                "schemaVersion": 1,
                "set": spec["batchId"],
                "family": fw.ENTRANCE_MAP_FAMILY,
                "physicalRoofItemId": frozen["roof"]["id"],
                "trainingEligible": False,
                "footprintsSha256": digest,
                "estimateItemIds": list(members.values()),
            }
        },
        "notes": spec["mapNotes"]
        + "\n\n"
        + "\n".join(
            "Unit " + u + " editable footprint\n" + href(item_id) for u, item_id in members.items()
        )
        + "\n\nIndoor mapping © OpenStreetMap contributors. Registered address and lot data © State of Victoria (Vicmap).",
    }
    fw.check_item(map_item, label_ids)
    stager.out_items.append(map_item)
    result = fw.write_bundle(
        stager,
        {"footprintsSha256": digest, "beforeCursor": frozen["cursor"]},
        out / "stage",
        labels=list(labels.values()),
    )
    fw.write_json(out / "stage.json", result)
    fw.write_json(out / "review-links.json", proposals)
    return result


def run(args):
    spec, before = read(args.evidence), read(args.snapshot)
    if before["roof"]["id"] != spec["physicalRoofItemId"]:
        raise ValueError("Evidence and Fieldwork snapshot refer to different physical buildings")
    rows, features = site_inventory(
        spec, before, args.osm, args.parcels, args.addresses, fw.Scenes(args.root)
    )
    selected = [r for r in rows if r["status"] == "selected-for-review"]
    comparison = area_comparison(selected, spec.get("calibration"))
    if any(r.get("registeredAreaReference") for r in selected):
        comparison["registeredGround"] = registered_area_agreement(selected)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fields = [
        "unit",
        "status",
        "alreadyCovered",
        "pfi",
        "officialAddressId",
        "lotNumber",
        "registeredLot",
        "roofId",
        "lotAreaM2",
        "roomWayId",
        "mappedDoorNodes",
        "grossAreaM2",
        "priorityReason",
        "leadUrl",
    ]
    with (out / "site-queue.csv").open("w", newline="") as h:
        writer = csv.DictWriter(h, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    fw.write_json(
        out / "footprints.geojson",
        {
            "type": "FeatureCollection",
            "features": features,
            "metadata": {
                "address": spec["address"],
                "plan": spec["plan"],
                "baselineCursor": before["cursor"],
                "evidenceSha256": fw.sha_file(args.evidence),
                "registerExtracts": spec["registerExtracts"],
                "areaMethod": "WGS84 local tangent at each primary address pin",
                "attribution": "© OpenStreetMap contributors, ODbL. © State of Victoria, Vicmap, CC BY 4.0.",
                "trainingEligible": False,
                "areaComparison": comparison,
            },
        },
    )
    fw.write_json(out / "scores.json", comparison)
    if args.stage:
        stage_review(spec, before, rows, features, out, args.root)
    return rows, comparison


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("evidence", "snapshot", "osm", "parcels", "addresses", "out"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--root", default=".")
    parser.add_argument(
        "--stage", action="store_true", help="Create a local, inspectable Fieldwork proposal bundle"
    )
    args = parser.parse_args()
    rows, comparison = run(args)
    print(
        f"{len(rows)} registered shops, {comparison['shopCount']} selected, {comparison['matchedUnitCount']} comparable floor areas."
    )
