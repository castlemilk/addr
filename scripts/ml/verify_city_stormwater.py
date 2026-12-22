"""Cross-check City of Melbourne drainage against all the original exports."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sqlite3
from collections import Counter
from contextlib import closing

import numpy as np
import shapely as sh
from pyproj import Geod, Transformer
from shapely.geometry import shape

from .city_stormwater import BOUNDARY, CACHE, OUTPUT, PIPES, PITS, REGISTER
from .verify_property_api import get, layer_pages

GEOD = Geod(ellps="WGS84")


def read_sources(data):
    layers = {}
    for info in data["sources"]:
        name = info["layer"]
        raw = (CACHE/(name+".geojson")).read_bytes()
        meta = (CACHE/(name+"-metadata.json")).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == info["sha256"]
        assert hashlib.sha256(meta).hexdigest() == info["metadataSha256"]
        layers[name] = json.loads(raw)["features"]
        properties = json.loads(meta)["metas"]["default"]
        assert info["processed"] == properties["data_processed"]
        assert info["licence"] == properties["license_url"]
        assert len(layers[name]) == properties["records_count"] == info["records"]
    assert set(layers) == {PITS, PIPES, BOUNDARY}
    return layers


def check_assets(data, layers):
    points = {r["properties"]["asset_number"]: r["geometry"]["coordinates"] for r in layers[PITS]}
    indexed = {}
    checks = Counter()
    largest = (0, "")
    for record in data["assets"]:
        a = record["asset"]
        label, index = a["layer"], a["sourceRow"]-1
        feature = layers[label][index]
        assert record["geometry"] == feature["geometry"]
        p = feature["properties"]
        assert a["attributes"] == {k: str(v) for k, v in p.items()
                                   if k not in {"geo_point_2d", "lat", "lon"} and v is not None}
        ref = p["ref" if label == PIPES else "asset_number"] or None
        assert a.get("reference") == ref
        if ref:
            assert a["key"] == ("pipe-" if label == PIPES else "pit-")+str(ref)
        else:
            assert label == PIPES and a["key"].startswith("pipe-local-")
            checks["no ref"] += 1
        assert a["key"] not in indexed
        indexed[a["key"]] = record
        checks[label] += 1
        for role, field in (("upstream", "upstr_pit"), ("downstream", "dnstr_pit")):
            if p.get(field) is None:
                assert role not in a
                continue
            number = p[field]
            assert number == a[role]["number"]
            if number not in points:
                assert "endpointGapM" not in a[role]
                checks["unmatched"] += 1
                continue
            line = record["geometry"]["coordinates"]
            # Compare the referenced point to each end, independently of line order.
            gap = min(GEOD.inv(*points[number], *line[j])[2] for j in (0, -1))
            assert abs(gap-a[role]["endpointGapM"]) <= .000501
            largest = max(largest, (gap, a["key"]))
            checks["number found"] += 1
    print("Verified asset details", dict(checks), "largest reference gap in metres", largest)
    return indexed


def gap(pin, geometry):
    # Construct east and north from geodesic azimuths and lengths, then
    # project onto each segment directly. No index or GEOS nearest pairing.
    positions = geometry["coordinates"]
    if geometry["type"] == "Point":
        return GEOD.inv(*pin, *positions)[2], positions
    vertices = []
    for xy in positions:
        bearing, _, length = GEOD.inv(*pin, *xy)
        a = math.radians(bearing)
        vertices.append((math.sin(a)*length, math.cos(a)*length))
    best = (math.inf, 0, 0)
    for (x, y), (u, v) in zip(vertices, vertices[1:], strict=False):
        dx, dy = u-x, v-y
        t = -(x*dx+y*dy)/(dx*dx+dy*dy) if dx or dy else 0
        t = min(1, max(0, t))
        a, b = x+dx*t, y+dy*t
        best = min(best, (math.hypot(a, b), a, b))
    d, x, y = best
    lon, lat, _ = GEOD.fwd(*pin, math.degrees(math.atan2(x, y)), d)
    return d, (lon, lat)


def check_api(uuid, matches, index, version):
    items = []
    first = None
    for data in layer_pages(uuid, "stormwater", len(matches)):
        info = data["stormwater"]
        assert info["version"] == version
        assert info == (first or info)
        first = info
        items.extend(data["features"])
    for match, feature in zip(matches, items, strict=True):
        entry = index[match["key"]]
        assert feature["geometry"] == entry["geometry"]
        assert feature["properties"] == {"addressUuid": uuid, "stormwater": {**entry["asset"], **match}}
    for geometry, field, distance in (("Point", "pits", "nearestPitM"), ("LineString", "pipes", "nearestPipeM")):
        selected = [f["properties"]["stormwater"]["distanceM"] for f in items if f["geometry"]["type"] == geometry]
        assert info[field] == len(selected) and info.get(distance) == min(selected, default=None)


def verify(live):
    raw = OUTPUT.read_bytes()
    checksum = hashlib.sha256(raw).hexdigest()
    assert checksum == OUTPUT.with_suffix(".sha256").read_text().strip()
    data = json.loads(raw)
    assert data["radiusM"] == 60
    layers = read_sources(data)
    index = check_assets(data, layers)
    bounds = shape(layers[BOUNDARY][0]["geometry"])
    with closing(sqlite3.connect(f"file:{REGISTER}?mode=ro", uri=True)) as db:
        rows = db.execute("SELECT lon,lat,uuid FROM addresses ORDER BY id").fetchall()
    coords = np.array([(x, y) for x, y, _ in rows])
    registered = {}
    counts = Counter()
    for (x, y, uuid), inside in zip(rows, sh.intersects_xy(bounds, *coords.T), strict=True):
        if inside:
            registered.setdefault((x, y), uuid)
            counts[x, y] += 1
    assert len(registered) == len(data["pins"])
    assert set(registered) == {(p["lon"], p["lat"]) for p in data["pins"]}
    original = [(name, i+1, r["geometry"]) for name in (PITS, PIPES) for i, r in enumerate(layers[name])]
    project = Transformer.from_crs("EPSG:4326", "EPSG:7855", always_xy=True).transform
    all_features = sh.transform([shape(row[2]) for row in original], project, interleaved=False)
    used = set()
    pairs = expanded = 0
    for row in data["pins"]:
        pin = row["lon"], row["lat"]
        # Scan every source geometry in MGA2020 with a one-metre margin
        # before testing the exact radial threshold in geodesic metres.
        nearby = np.flatnonzero(sh.distance(sh.Point(*project(*pin)), all_features) <= 61)
        expected = {}
        for i in nearby:
            layer, number, geometry = original[i]
            distance, xy = gap(pin, geometry)
            if distance <= 60:
                expected[layer, number] = (distance, xy)
        matches = row["matches"]
        assert matches == sorted(matches, key=lambda hit: (hit["distanceM"], hit["key"]))
        for match in matches:
            asset = index[match["key"]]["asset"]
            distance, xy = expected.pop((asset["layer"], asset["sourceRow"]))
            assert abs(distance-match["distanceM"]) <= .000501
            assert GEOD.inv(*xy, match["nearestLon"], match["nearestLat"])[2] < .001
            used.add(match["key"])
        assert not expected, (pin, expected)
        pairs += len(matches)
        expanded += counts[pin]*len(matches)
        if live:
            check_api(registered[pin], matches, index, checksum[:24])
    assert used == set(index)
    print(len(registered), "distinct pins,", counts.total(), "address records,", pairs,
          "pin matches,", expanded, "address matches checked. Live API", live)
    if live:
        for key in ("29790", "1", "vicmap-addr-50999467"):
            result = get("/properties/"+key)
            assert "stormwater" not in result and result["layers"]["stormwater"]["count"] is None
            get("/properties/"+key+"/layers/stormwater", 422)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    verify(parser.parse_args().live)
