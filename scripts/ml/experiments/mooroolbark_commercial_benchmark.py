"""Compare a frozen batch of roof portions with separately mapped, explicitly addressed shop polygons."""

import argparse
import json
import sqlite3
from collections import defaultdict
from contextlib import closing
from pathlib import Path
from statistics import mean
from xml.etree import ElementTree

from shapely.geometry import Polygon, shape

from scripts.ml import fieldwork_review as fw
from scripts.ml.mooroolbark_register import BASE
from scripts.ml.mooroolbark_support import overlap


def read(path):
    return json.loads(path.read_bytes())


def shop_outlines(source):
    root = ElementTree.parse(source).getroot()
    nodes = {row.get("id"): (float(row.get("lon")), float(row.get("lat"))) for row in root.findall("node")}
    exact = defaultdict(list)
    for row in root:
        tags = {t.get("k"): t.get("v") for t in row.findall("tag")}
        if tags.get("addr:suburb", "Mooroolbark").upper() != "MOOROOLBARK":
            continue
        if not all(tags.get(k) for k in ("addr:street", "addr:housenumber")):
            continue
        if not (tags.get("building") in ("commercial", "retail") or
                any(tags.get(k) for k in ("shop", "craft", "office", "amenity"))):
            continue
        # The protocol uses individually addressed, closed shop outlines. A new addressed
        # relation must be resolved before using a different extract for comparison.
        if row.tag == "relation":
            raise ValueError(f"Inspect addressed multipolygon {row.get('id')} before scoring")
        if row.tag != "way":
            continue
        keys = [n.get("ref") for n in row.findall("nd")]
        if len(keys) < 4 or keys[0] != keys[-1]:
            continue
        polygon = Polygon([nodes[n] for n in keys])
        if polygon.is_empty or not polygon.is_valid:
            raise ValueError(f"Invalid mapped shop {row.get('id')}")
        key = tuple(tags.get(k, "").strip().upper() for k in ("addr:street", "addr:housenumber", "addr:unit"))
        exact[key].append({
            "way": row.get("id"), "version": row.get("version"), "edited": row.get("timestamp"),
            "name": tags.get("name"), "shop": tags.get("shop"), "polygon": polygon,
        })
    return exact


def summary(rows):
    scored = [r for r in rows if r.get("before_iou") is not None]
    result = {"addresses": len(rows), "exact_references": len(scored)}
    for prefix in ("before", "after"):
        values = [r[f"{prefix}_iou"] for r in scored]
        result[prefix] = {
            "at_least_half": sum(v >= 0.5 for v in values),
            "mean_iou": mean(values) if values else None,
        }
    return result


def compare(db, proposals, alternatives, reviews, osm):
    refs = shop_outlines(osm)
    batch = {int(f["id"]): f for f in read(proposals)["features"]}
    fixes = {int(f["id"]): f for f in read(alternatives)["features"]}
    verdicts = {r["pfi"]: r["decision"] for r in read(reviews)}
    if batch.keys() != verdicts.keys():
        raise ValueError("Reviews and frozen proposals do not cover the same addresses")
    rows = []
    for pfi in dict.fromkeys([*batch, *fixes]):
        record = db.execute("SELECT title,street,number,unit,government_property FROM coverage WHERE pfi=?", (pfi,)).fetchone()
        if not record:
            raise ValueError(f"Unknown address {pfi}")
        row = {"address": record["title"], "pfi": pfi, "batch": pfi in batch, "decision": verdicts.get(pfi)}
        key = (record["street"], record["number"], record["unit"].removeprefix("UNIT "))
        if pfi in batch:
            f = batch[pfi]
            if f["properties"]["vicmap_property"] != record["government_property"]:
                raise ValueError(f"Registered property changed for {pfi}")
            initial = shape(f["geometry"])
        if pfi in fixes:
            alt = fixes[pfi]
            props = alt["properties"]
            if pfi in batch and "baselineProposalId" in props and props["baselineProposalId"] != fw.sha256(fw.canonical(batch[pfi])):
                raise ValueError(f"Frozen parent proposal differs at {pfi}")
            m = db.execute("""SELECT m.geometry,i.image_sha,i.signature FROM premise_member m
                JOIN premise_roof g ON g.id=m.roof JOIN aerial a ON a.id=g.aerial JOIN imagery i ON i.scene=a.scene
                WHERE m.pfi=? AND m.roof=?""", (pfi, props["group"])).fetchone()
            if (not m or props["property"] != record["government_property"] or
                    props["originalGeometrySha256"] != fw.sha256(m["geometry"].encode()) or
                    props["imageSha256"] != m["image_sha"] or props["modelSignature"] != m["signature"]):
                raise ValueError(f"Source for proposed change differs at {pfi}")
            if pfi not in batch:
                initial = shape(json.loads(m["geometry"]))
            after = shape(alt["geometry"])
        else:
            after = initial
        matches = refs.get(key, [])
        if len(matches) == 1:
            ref = matches[0]
            row.update({k: v for k, v in ref.items() if k != "polygon"})
            row.update(external_status="exact", before_iou=overlap(initial, ref["polygon"]),
                       after_iou=overlap(after, ref["polygon"]))
        else:
            row["external_status"] = "multiple exact references" if matches else "no exact unit-and-address outline"
        rows.append(row)
    return {
        "reference": "© OpenStreetMap contributors, ODbL 1.0",
        "license": "https://www.openstreetmap.org/copyright",
        "extract_sha256": fw.sha_file(osm), "proposals_sha256": fw.sha_file(proposals),
        "candidate_sha256": fw.sha_file(alternatives), "reviews_sha256": fw.sha_file(reviews),
        "commercial_batch": summary([r for r in rows if r["batch"]]),
        "supported_after_review": summary([r for r in rows if r["decision"] == "approved"]),
        "routed_to_human": summary([r for r in rows if r["decision"] and r["decision"] != "approved"]),
        "frontage_candidates": summary([r for r in rows if r["pfi"] in fixes]),
        "combined": summary(rows), "rows": rows,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--db", type=Path, default=BASE / "current.sqlite")
    for flag in ("proposals", "alternatives", "reviews", "osm", "out"):
        p.add_argument("--" + flag, required=True, type=Path)
    args = p.parse_args()
    with closing(sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        report = compare(db, args.proposals, args.alternatives, args.reviews, args.osm)
    fw.write_json(args.out, report)
    for name, data in report.items():
        if isinstance(data, dict):
            print(name, data)
