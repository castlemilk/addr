"""Compare every quality map address with the installed registers and GEOS."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sqlite3
from collections import defaultdict
from itertools import zip_longest
from pathlib import Path
from statistics import quantiles
from urllib.parse import urlencode

from shapely.geometry import Point, shape

from .street_index import DISTRICT, REGISTER, readonly
from .verify_property_api import get


def lot(db, uuid, title):
    ids, = db.execute('SELECT property_ids FROM record WHERE uuid=?', (uuid,)).fetchone()
    if json.loads(ids) != [title]:
        return None
    raw, = db.execute('SELECT geometry FROM surface JOIN property ON property.surface=surface.id WHERE property.id=?',
                      (title,)).fetchone()
    return shape(json.loads(raw))


def address_pairs(local, district, geo, pins):
    # Check the builder's proposed matches against the two original lot geometries.
    # A shared street address can represent different units or several titles.
    pairs = {}
    candidates = district.execute("""
        SELECT k.local_uuid, k.local_id, o.pfi, o.unit, o.number, o.street, o.government_property
        FROM local_link k JOIN official o ON k.pfi=o.pfi WHERE k.reason='name_and_property'
    """)
    for uid, key, pfi, unit, number, street, title in candidates:
        peer = f"vicmap-addr-{pfi}"
        row = geo.execute("SELECT uuid,coalesce(unit,''),number,street FROM addresses WHERE id=?", (key,)).fetchone()
        assert tuple(row) == (uid, unit or '', number, street), uid
        a, b = lot(local, uid, title), lot(district, peer, title)
        if a is None or b is None or not a.equals(b):
            continue
        if all(a.contains(Point(pins[i]["lon"], pins[i]["lat"])) for i in (uid, peer)):
            pairs[uid] = peer
    assert len(set(pairs.values())) == len(pairs)
    return pairs


def released_metrics():
    # These releases replace four fields by exact lot fingerprint. Never reuse
    # a local surface number across the two address registers.
    values = defaultdict(dict)
    terrain = REGISTER.with_name("elevation.sqlite")
    planning = REGISTER.with_name("planning.sqlite")
    if terrain.is_file():
        with readonly(terrain) as db:
            for key, slope, relief, height in db.execute("SELECT key,grade,relief,elevation FROM lot"):
                values[key].update(grade=slope, relief=relief, elevation=height)
    if planning.is_file():
        with readonly(planning) as db:
            for key, percent in db.execute("SELECT key,json_extract(result, '$.percent') FROM lot"):
                values[key]["planningOverlap"] = percent
    return values


def check_building_counts(db, pins):
    # Count candidates directly on the original surface. Incomplete coverage
    # cannot be converted to a zero or a whole-site percentage.
    for uid, size, complete, observed in db.execute("""
        SELECT r.uuid,r.footprint_count,r.footprint_coverage,
               (SELECT count(*) FROM intersection i WHERE i.surface=p.surface)
        FROM record r JOIN property p ON p.id=json_extract(r.property_ids,'$[0]')
        WHERE json_array_length(r.property_ids)=1
    """):
        if uid not in pins:
            continue
        values = pins[uid]["metrics"]
        assert size == observed and values.get("buildings") == (observed if complete else None), uid
        assert complete or values.get("built") is None, uid


def check_lot_areas(pins, pairs):
    # Long, multipart lots expose area errors from scaling about an address
    # pin. The stored lot total uses the centroid of the original parcel.
    if not pairs:
        return
    uid = max(pairs, key=lambda key: pins[key]["metrics"]["lot"])
    expected = pins[uid]["metrics"]["lot"]
    parts = []
    for key in (uid, pairs[uid]):
        result = get(f"/properties/{key}/record?dimension=land&limit=4096")
        assert result["address"]["uuid"] == key and result["page"]["total"] == len(result["readings"])
        areas = sorted(float(r["original"]) for r in result["readings"]
                       if r["key"].startswith("land.") and r["key"].endswith(".area"))
        assert areas and abs(sum(areas) - expected) <= 0.005001, (key, areas, expected)
        parts.append(areas)
    assert parts[0] == parts[1], "The same outline changed area between address pins"
    print(f"Checked {len(parts[0])} parts of the largest paired lot against {expected:,.2f} m²", flush=True)


def source_data():
    pins = {}
    suburbs = defaultdict(set)
    released = released_metrics()
    local_register = Path(os.environ.get("ADDR_LOCAL_REGISTER_DIR") or REGISTER.parent) / REGISTER.name
    for db_path in (local_register, DISTRICT):
        with readonly(db_path) as source, readonly(db_path.with_name("explore.sqlite")) as db:
            shapes = {}
            db.row_factory = sqlite3.Row
            for row in db.execute("""
                SELECT uuid,name,lat,lon,suburb,status,metrics,surface,site.key
                FROM address LEFT JOIN site USING(surface)
            """):
                uid = row["uuid"]
                assert uid not in pins, uid
                suburbs[row["suburb"]].add(uid)
                if row["key"]:
                    surface = row["surface"]
                    if surface not in shapes:
                        raw, = source.execute("SELECT geometry FROM surface WHERE id=?", (surface,)).fetchone()
                        shapes[surface] = hashlib.sha256(raw.encode()).hexdigest(), shape(json.loads(raw))
                    fingerprint, polygon = shapes[surface]
                    assert fingerprint == row["key"], uid
                    outside = not polygon.covers(Point(row["lon"], row["lat"]))
                    assert outside == (row["status"] == "address_point_outside"), uid
                metrics = json.loads(row["metrics"])
                for field in ("grade", "relief", "elevation", "planningOverlap"):
                    metrics[field] = released.get(row["key"], {}).get(field)
                pins[uid] = {**row, "metrics": metrics}
    with readonly(local_register) as local, readonly(DISTRICT) as district, readonly(REGISTER.parent.parent / 'australia_geo.db') as geo:
        official = district.execute('SELECT pfi FROM official WHERE active AND numbered AND inside_boundary')
        assert {f"vicmap-addr-{pfi}" for pfi, in official} == {uid for uid in pins if uid.startswith("vicmap-addr-")}
        check_building_counts(local, pins)
        check_building_counts(district, pins)
        pairs = address_pairs(local, district, geo, pins)
    return suburbs, pins, pairs


def pages(suburb, metric):
    params = {"suburb": suburb, "metric": metric, "limit": 2500}
    rows = []
    while True:
        report = get("/quality?" + urlencode(params))
        page = report["page"]
        assert (report["suburb"], report["metric"]) == (suburb, metric)
        assert page["offset"] == len(rows) and page["total"] == report["addresses"]
        assert report["version"] == params.setdefault("version", report["version"])
        rows.extend(report["rows"])
        if page["nextOffset"] is None:
            assert len(rows) == page["total"]
            return report, rows
        assert report["rows"] and page["nextOffset"] == len(rows) < page["total"]
        params["offset"] = page["nextOffset"]


def check_readings(report, rows):
    readings = [r.get("value") if r.get("value") is not None else r.get("peerValue") for r in rows]
    present = [v for v in readings if v is not None]
    assert report["missing"] == len(rows) - len(present)
    paired = [r for r in rows if r.get("value") is not None and r.get("peerValue") is not None]
    counts = {c["key"]: c for c in report["comparisons"]}
    key = "metric." + report["metric"]
    compared = counts[key]
    assert compared["compared"] == len(paired)
    assert compared["conflicts"] == sum(r["value"] != r["peerValue"] for r in paired)
    assert report["conflicts"] == sum(bool(r["differences"]) for r in rows)
    assert report["review"] == sum(r["state"] == "review" for r in rows)
    for field, count in counts.items():
        assert 0 <= count["conflicts"] <= count["compared"] <= report["linked"]
        assert count["conflicts"] == sum(d["key"] == field for r in rows for d in r["differences"])
    expected = set()
    if len(present) >= 20:
        a, _, b = quantiles(present, n=4, method="inclusive")
        if a < b:
            margin = (b - a) * 1.5
            expected = {i for i, v in enumerate(readings) if v is not None and not a - margin <= v <= b + margin}
    assert {i for i, row in enumerate(rows) if row["outlier"]} == expected
    assert report["outliers"] == len(expected)
    roof = counts.get("roof.height", {})
    return {
        "Suburb": report["suburb"].title(), "Measurement": report["label"], "Unit": report["unit"] or "count",
        "Register entries": report["records"], "Address rows": len(rows), "Linked pairs": report["linked"],
        "Identity review": report["review"], "With a source value": len(present),
        "Missing": report["missing"], "Unusual": report["outliers"],
        "Pairs with both values": len(paired), "Pairs differing on this measurement": compared["conflicts"],
        "Roof pairs with heights": roof.get("compared"), "Roof pairs differing": roof.get("conflicts"),
        "Metric": report["metric"], "Source report version": report["version"],
    }


def check_field_sites(suburb, metric, rows, pins):
    # Rebuild the entire candidate sequence from installed measurements.
    # Only use quality rows for the independently checked identity links.
    lots = defaultdict(list)
    for row in rows:
        if row.get("siteGroup"):
            lots[row["siteGroup"]].append(row)
    buckets = {k: [] for k in ("shared", "partial", "flat", "slope")}
    for site, addresses in sorted(lots.items()):
        members = [r[k] for r in sorted(addresses, key=lambda r: r["groupId"])
                   for k in ("uuid", "peerUuid") if r.get(k)]
        chosen = next((m for m in members if pins[m]["metrics"].get(metric) is not None), None)
        if not chosen:
            continue
        if len(addresses) > 1:
            key = "shared"
        elif all(pins[m]["metrics"].get("aerialRoof") is None for m in members):
            key = "partial"
        else:
            grades = [pins[m]["metrics"].get("grade") for m in members]
            grade = next((value for value in grades if value is not None), None)
            if grade is None or 2 < grade < 8:
                continue
            key = "flat" if grade <= 2 else "slope"
        buckets[key].append(dict(siteGroup=site, uuid=chosen, name=pins[chosen]["name"],
                                 members=sorted(members), stratum=key))
    ordered = [item for group in zip_longest(*buckets.values()) for item in group if item]
    payload = json.dumps([suburb, metric, ordered], ensure_ascii=False, separators=(",", ":")).encode()
    batch = get("/measurement-sites?" + urlencode(dict(suburb=suburb, metric=metric, limit=64)))
    assert batch["counts"] == {k: len(v) for k, v in buckets.items()}
    assert batch["page"]["total"] == len(ordered)
    assert batch["rows"] == ordered[:64]
    if ordered:
        first = ordered[0]
        record = get("/properties/" + first["uuid"] + "/record?limit=1")
        assert record["identity"]["siteGroup"] == first["siteGroup"]
        assert record["address"]["suburb"].upper() == suburb
    assert batch["version"] == hashlib.sha256(payload).hexdigest()[:32], (suburb, metric)
    print(f"Verified {len(ordered):,} ordered {metric} sites in {suburb} · {batch['counts']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, help="Create a new aggregate CSV after every check succeeds")
    args = parser.parse_args()
    if args.csv and (args.csv.exists() or not args.csv.parent.is_dir()):
        parser.error("Choose a new CSV filename in an existing directory.")
    catalog = get("")
    metrics = [entry["metric"] for entry in catalog["metrics"]]
    sites = next(op for op in catalog["operations"] if op["operationId"] == "measurementSites")
    choices = next(p["schema"]["enum"] for p in sites["parameters"] if p["name"] == "metric")
    assert metrics and len(set(metrics)) == len(metrics)
    suburbs, pins, pairs = source_data()
    check_lot_areas(pins, pairs)
    outside = sum(p["status"] == "address_point_outside" for p in pins.values())
    mapped = sum(bool(p["key"]) for p in pins.values())
    print(f"Checked {mapped:,} pins against original outlines · {outside:,} outside for review", flush=True)
    areas = get("/measurement-areas")["areas"]
    expected_areas = []
    for name, addresses in sorted(suburbs.items()):
        counts = {}
        for metric in choices:
            lots = {pins[u]["key"] for u in addresses if pins[u]["key"] and pins[u]["metrics"].get(metric) is not None}
            if lots:
                counts[metric] = len(lots)
        if counts:
            expected_areas.append(dict(suburb=name, counts=counts))
    assert areas == expected_areas
    print(f"Verified coverage by distinct outline across {len(areas)} suburbs and {len(choices)} site metrics", flush=True)
    groups = {}
    summaries = []
    for suburb, expected in sorted(suburbs.items()):
        for metric in metrics:
            report, rows = pages(suburb, metric)
            assert set(report["suburbs"]) == suburbs.keys()
            found = set()
            for row in rows:
                uid, peer = row["uuid"], row.get("peerUuid")
                assert groups.setdefault(row["groupId"], uid) == uid
                assert pairs.get(uid) == peer and (row["state"] == "linked") == bool(peer), uid
                if pins[uid]["status"] == "address_point_outside":
                    assert row["state"] == "review" and not peer and not row.get("siteGroup"), uid
                surface = pins[uid]["key"]
                if row["state"] in {"single", "linked"} and surface:
                    packed = json.dumps(["site", surface], separators=(",", ":")).encode()
                    assert row.get("siteGroup") == hashlib.sha256(packed).hexdigest()[:32], uid
                    assert not peer or pins[peer]["key"] == surface
                else:
                    assert row.get("siteGroup") is None
                assert all(row[k] == pins[uid][k] for k in ("name", "lon", "lat"))
                for key, field in ((uid, "value"), (peer, "peerValue")):
                    if key:
                        assert key not in found and row.get(field) == pins[key]["metrics"].get(metric), (suburb, key, metric)
                        found.add(key)
            assert expected == found and report["records"] == len(found)
            assert report["linked"] == len(found) - len(rows)
            summaries.append(check_readings(report, rows))
            if metric in choices and any(a["suburb"] == suburb and metric in a["counts"] for a in areas):
                check_field_sites(suburb, metric, rows, pins)
        print(f"Checked {suburb} · {len(expected):,} entries across {len(metrics)} metrics", flush=True)
    assert len(groups) + len(pairs) == len(pins)
    if args.csv:
        with args.csv.open("x", encoding="utf-8-sig", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=list(summaries[0]))
            writer.writeheader()
            writer.writerows(summaries)
    print(f"Verified {len(pins):,} entries in {len(suburbs)} suburbs, {len(groups):,} address rows, "
          f"{len(pairs):,} paired by unit and lot, values, missing data and outliers for all {len(metrics)} metrics.")


if __name__ == "__main__":
    main()
