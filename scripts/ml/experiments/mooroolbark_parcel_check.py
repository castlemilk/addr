"""Check the frozen shop proposals against Vicmap's separate parcel/property relationship table."""

import argparse
import json
import sqlite3
from collections import defaultdict
from contextlib import closing
from pathlib import Path

from shapely.geometry import shape
from shapely.ops import unary_union

from scripts.ml import fieldwork_review as fw
from scripts.ml.mooroolbark_register import BASE
from scripts.ml.property_register_sources import query

HOST = "https://services-ap1.arcgis.com/P744lA0wf4LlBZ84/ArcGIS/rest/services"
JOINS = HOST + "/Vicmap_Parcel_Property_Aspatial_Table/FeatureServer/0"
PARCELS = HOST + "/Vicmap_Parcel/FeatureServer/0"


def in_ids(field, ids):
    if not ids or any(not str(i).isascii() or not str(i).isdigit() for i in ids):
        raise ValueError("Expected numeric Vicmap identifiers")
    return field + " IN (" + ",".join("'" + str(i) + "'" for i in sorted(ids)) + ")"


def records(url, where, fields, geometry=False):
    def current():
        resp = query(url, {"f": "json", "where": where, "returnIdsOnly": "true"})
        ids = sorted(resp["objectIds"] or [])
        if resp.get("exceededTransferLimit") or len(ids) != len(set(ids)):
            raise ValueError("Incomplete Vicmap identifier set")
        return ids

    ids = current()
    rows = []
    for n in range(0, len(ids), 75):
        page = ids[n : n + 75]
        data = query(
            url,
            {
                "f": "geojson" if geometry else "json",
                "objectIds": ",".join(map(str, page)),
                "outFields": fields,
                "returnGeometry": "true" if geometry else "false",
                "outSR": "4326",
            },
        )
        key = "properties" if geometry else "attributes"
        if (
            data.get("exceededTransferLimit")
            or sorted(f[key]["OBJECTID"] for f in data["features"]) != page
        ):
            raise ValueError("Incomplete Vicmap records")
        rows.extend(data["features"])
    if current() != ids:
        raise ValueError("Vicmap changed during capture")
    return rows


def capture(proposals, decisions, out):
    features = json.loads(proposals.read_bytes())["features"]
    properties = {p["properties"]["vicmap_property"].removeprefix("VIC:") for p in features}
    old_parcels = set()
    receipt_dir = fw._default_dir(fw.DEFAULT_PROJECT) / "review/items"
    for d in json.loads(decisions.read_bytes())["decisions"]:
        if d["family"] in ("unit", "split", "lot"):
            meta = json.loads((receipt_dir / (d["itemId"] + ".json")).read_bytes())["document"][
                "metadata"
            ]["addr"]
            units = meta["units"] if "units" in meta else [meta.get("unitOf") or meta["lot"]]
            old_parcels.update(str(unit["pfi"]) for unit in units)
    by_id = {}
    for field, keys in (("property_pfi", properties), ("parcel_pfi", old_parcels)):
        keys = sorted(keys)
        for n in range(0, len(keys), 20):
            for f in records(
                JOINS, in_ids(field, keys[n : n + 20]), "OBJECTID,property_pfi,parcel_pfi,ufi"
            ):
                row = f["attributes"]
                by_id[row["OBJECTID"]] = row
    links = list(by_id.values())
    batch_parcels = {r["parcel_pfi"] for r in links if r["property_pfi"] in properties}
    polygons = (
        records(
            PARCELS,
            in_ids("parcel_pfi", batch_parcels),
            "OBJECTID,parcel_pfi,parcel_spi,parcel_lot_number,parcel_plan_number,parcel_status,parv_status,parv_z_level",
            True,
        )
        if batch_parcels
        else []
    )
    fw.write_json(
        out,
        {
            "fetched": fw.now_iso(),
            "links_url": JOINS,
            "parcels_url": PARCELS,
            "properties": sorted(properties),
            "historic_parcels": sorted(old_parcels),
            "proposals_sha256": fw.sha_file(proposals),
            "links": links,
            "polygons": polygons,
        },
    )


def parcel_fit(geometry, pid, properties):
    if geometry is None or pid not in properties:
        return {
            "result": "unresolved",
            "within_linked_parcel": None,
            "largest_other_batch_property": None,
        }
    fraction = geometry.intersection(properties[pid]).area / geometry.area
    rival = max(
        (
            geometry.intersection(ref).area / geometry.area
            for k, ref in properties.items()
            if k != pid
        ),
        default=0,
    )
    return {
        "within_linked_parcel": fraction,
        "largest_other_batch_property": rival,
        "result": "consistent" if fraction >= 0.95 and rival <= 0.05 else "check",
    }


def audit(proposals, frozen, out, db):
    doc = json.loads(frozen.read_bytes())
    if doc["proposals_sha256"] != fw.sha_file(proposals):
        raise ValueError("The cadastral extract belongs to a different proposal batch")
    links = defaultdict(set)
    for r in doc["links"]:
        links[r["property_pfi"]].add(r["parcel_pfi"])
    geoms = defaultdict(list)
    lots = defaultdict(set)
    for r in doc["polygons"]:
        p = r["properties"]
        if (
            p["parcel_status"] == "A"
            and p["parv_status"] == "A"
            and p["parv_z_level"] in {"G", "S"}
        ):
            geoms[p["parcel_pfi"]].append(shape(r["geometry"]))
            lots[p["parcel_pfi"]].add(p["parcel_spi"])
    properties = {}
    for pid in doc["properties"]:
        ids = links[pid]
        if ids and all(k in geoms for k in ids):
            properties[pid] = unary_union([g for k in ids for g in geoms[k]])
    rows = []
    for f in json.loads(proposals.read_bytes())["features"]:
        pid = f["properties"]["vicmap_property"].removeprefix("VIC:")
        props = f["properties"]
        groups = db.execute(
            """SELECT m.geometry FROM premise_member m JOIN premise_roof g ON g.id=m.roof
            JOIN official o ON o.pfi=m.pfi JOIN aerial a ON a.id=g.aerial JOIN imagery i ON i.scene=a.scene
            WHERE g.review_only AND m.pfi=? AND o.government_property=? AND i.image_sha=? AND i.signature=?
            AND g.mapped IN (SELECT value FROM json_each(?)) AND g.aerial IN (SELECT value FROM json_each(?))""",
            (
                f["id"],
                props["vicmap_property"],
                props["image_sha256"],
                props["model_signature"],
                json.dumps(props["mapped_buildings"]),
                json.dumps(props["model_observations"]),
            ),
        ).fetchall()
        matched = shape(json.loads(groups[0][0])) if len(groups) == 1 else None
        rows.append(
            {
                "pfi": f["id"],
                "address": f["properties"]["address"],
                "property_pfi": pid,
                "parcels": sorted(links[pid]),
                "lots": sorted({lot for k in links[pid] for lot in lots[k]}),
                "before": parcel_fit(shape(f["geometry"]), pid, properties),
                "after": parcel_fit(matched, pid, properties),
            }
        )
    result = {
        "source_sha256": fw.sha_file(frozen),
        "source": JOINS,
        "parcels_source": PARCELS,
        "counts": {
            version: {
                label: sum(r[version]["result"] == label for r in rows)
                for label in ("consistent", "check", "unresolved")
            }
            for version in ("before", "after")
        },
        "rows": rows,
    }
    fw.write_json(out, result)
    print(json.dumps(result["counts"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--proposals", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--capture-decisions", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.capture_decisions:
        capture(args.proposals, args.capture_decisions, args.source)
    with closing(sqlite3.connect(f"file:{BASE / 'current.sqlite'}?mode=ro", uri=True)) as db:
        audit(args.proposals, args.source, args.out, db)
