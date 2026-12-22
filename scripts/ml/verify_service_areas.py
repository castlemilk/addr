"""Compare every address lookup and map window with the full state WFS responses."""

import argparse
import hashlib
import json
import sqlite3
import subprocess
from collections import Counter
from contextlib import closing

import numpy as np
import shapely as sh
from shapely.geometry import MultiPolygon, box, shape

from .service_areas import CACHE, OUTPUT, POWER, WATER
from .verify_property_api import get


def sources(data):
    raw = {}
    for info in data["sources"]:
        layer = info["layer"]
        original = (CACHE/(layer+".json")).read_bytes()
        assert hashlib.sha256(original).hexdigest() == info["sha256"]
        source = json.loads(original)
        assert source["timeStamp"] == info["retrieved"]
        assert len(source["features"]) == source["numberMatched"]
        for item in source["features"]:
            p = item["properties"]
            key = (layer, p["pfi"] if layer == POWER else p["watercorp_id"])
            assert key not in raw
            geom = shape(item["geometry"])
            if not geom.is_valid:
                print("Original issue", key, sh.is_valid_reason(geom))
                geom = sh.make_valid(geom)
            raw[key] = (p, geom)
            sh.prepare(geom)
    for row in data["records"]:
        p, _ = raw[row["layer"], row["id"]]
        if row["layer"] == WATER:
            assert row["role"] == p["watercorp_type"] and row["name"] == p["watercorp_name"]
        else:
            assert row["role"] == "Electricity distributor" and row["name"].upper() == p["energy_distributor"]
    return raw


def pins():
    with closing(sqlite3.connect("file:data/australia_geo.db?mode=ro", uri=True)) as db:
        rows = db.execute("SELECT uuid,lon,lat FROM addresses WHERE state='VIC'").fetchall()
    with closing(sqlite3.connect("file:data/property-register/mooroolbark/current.sqlite?mode=ro", uri=True)) as db:
        rows.extend(db.execute("""SELECT 'vicmap-addr-'||pfi,r.lon,r.lat FROM record r JOIN official ON pfi=address_id
                              WHERE active AND numbered AND inside_boundary"""))
    return rows


def compare_addresses(raw):
    rows = pins()
    coords = np.array([r[1:] for r in rows])
    pts = sh.points(coords)
    expected = [[] for _ in rows]
    for key in sorted(raw):
        _, geom = raw[key]
        covered, inside = sh.covers(geom, pts), sh.contains(geom, pts)
        for i in np.flatnonzero(covered):
            expected[i].append([*key, "inside" if inside[i] else "boundary"])
    results = json.loads(subprocess.check_output(["node", "scripts/test-service-areas.mjs", "--pins"]))
    assert len(results) == len(rows)
    counts = Counter()
    for (uid, _, _), answer in zip(rows, expected, strict=True):
        assert sorted(results[uid]) == answer, (uid, results[uid], answer)
        counts[tuple(key for layer, key, _ in answer if layer == POWER)] += 1
    print(len(rows), "pins matched the original polygons. Electricity record IDs", dict(counts))


def compare_geometry(data, raw):
    # Compare all positive-area regions, including nearby areas with no address pins.
    # Clip the reference shape independently to each window from the full state polygons.
    frames = [box(*cell["bounds"]) for cell in data["cells"]]
    assert len(frames) == len(set(frames))
    total = 0
    for cell, frame in zip(data["cells"], frames, strict=True):
        observed = {}
        for i, paths in cell["areas"]:
            meta = data["records"][i]
            key = (meta["layer"], meta["id"])
            geom = MultiPolygon([(part[0], part[1:]) for part in paths])
            assert geom.is_valid and geom.area > 0 and key not in observed
            observed[key] = geom
        for key, (_, g) in raw.items():
            if not g.intersects(frame):
                continue
            target = frame if g.covers(frame) else g.intersection(frame)
            if target.area == 0:
                continue
            actual = observed.pop(key)
            assert actual.symmetric_difference(target).area < 1e-13, (key, frame.bounds)
            total += 1
        assert not observed
    print(total, "non-empty polygons checked in", len(frames), "map windows")


def check_api(version, raw):
    for key in ("29790", "vicmap-addr-50999467", "13473", "13342", "10001", "2001", "7006"):
        p = get("/properties/"+key)
        source = p["serviceAreas"]
        assert source["version"] == version
        link = p["layers"]["providers"]
        layer = get(link["href"].removeprefix("/api/v1"))
        assert layer["serviceAreas"] == source
        assert layer["page"]["total"] == link["count"] == len(source["areas"])
        address = p["address"]
        pin = sh.Point(address["lon"], address["lat"])
        frame = box(*source["bounds"])
        assert frame.contains(pin)
        for row, feat in zip(source["areas"], layer["features"], strict=True):
            assert feat["properties"]["addressUuid"] == address["uuid"] and row == feat["properties"]["serviceArea"]
            _, full = raw[row["layer"], row["id"]]
            local = shape(feat["geometry"])
            assert local.is_valid and local.symmetric_difference(full.intersection(frame)).area < 1e-13
            assert row["relation"] == ("inside" if full.contains(pin) else "boundary" if full.covers(pin) else "nearby")
        print(key, "checked", len(layer["features"]), "service areas")
    assert "serviceAreas" not in get("/properties/1")
    get("/properties/1/layers/providers", 422)


def verify(live):
    archive = OUTPUT.read_bytes()
    digest = hashlib.sha256(archive).hexdigest()
    assert OUTPUT.with_suffix(".sha256").read_text().strip() == digest
    data = json.loads(archive)
    raw = sources(data)
    compare_addresses(raw)
    if live:
        check_api(digest[:24], raw)
    compare_geometry(data, raw)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    verify(parser.parse_args().live)
