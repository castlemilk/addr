"""Index public City of Melbourne pit and drain records around registered pins.

The council publishes three GeoJSON exports. Membership uses the municipal
polygon, not suburb names. Keep whole features, including gaps and references
that disagree with the geometry. This is not a hydraulic network.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import requests
import shapely as sh
from pyproj import Geod, Transformer

from .rainfall import encode, write_file

ROOT = Path("data/infrastructure/melbourne/stormwater")
CACHE = ROOT / "source"
OUTPUT = ROOT / "nearby.json"
REGISTER = Path("data/australia_geo.db")
PITS, PIPES, BOUNDARY = "stormwater-pits", "drainpipes", "municipal-boundary"
SHAPES = {PITS: "Point", PIPES: "LineString", BOUNDARY: "MultiPolygon"}
CATALOG = "https://data.melbourne.vic.gov.au/api/explore/v2.1/catalog/datasets/"
LICENCE = "https://creativecommons.org/licenses/by/4.0/legalcode"
RADIUS_M = 60
GEOD = Geod(ellps="WGS84")


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def source(layer, metadata, raw, retrieved):
    catalog = json.loads(metadata)
    props = catalog["metas"]["default"]
    data = json.loads(raw)
    rows = data["features"]
    if (catalog["dataset_id"] != layer or catalog["data_visible"] is not True
            or props["license_url"] != LICENCE or props["publisher"] != "data.melbourne.vic.gov.au"
            or data["type"] != "FeatureCollection" or "crs" in data
            or not rows or len(rows) != props["records_count"]):
        raise ValueError(f"Unexpected or incomplete {layer} export")
    info = {
        "layer": layer, "title": props["title"], "records": len(rows), "licence": LICENCE,
        "url": f"https://data.melbourne.vic.gov.au/explore/dataset/{layer}/",
        "download": CATALOG+layer+"/exports/geojson", "retrieved": retrieved,
        "processed": props["data_processed"], "sha256": digest(raw), "metadataSha256": digest(metadata),
    }
    for stamp in (retrieved, info["processed"]):
        if dt.datetime.fromisoformat(stamp).utcoffset() is None:
            raise ValueError("Missing source time zone")
    if any(f["type"] != "Feature" or not f["geometry"] or f["geometry"]["type"] != SHAPES[layer] for f in rows):
        raise ValueError(f"Unexpected geometry in {layer}")
    features = sh.from_geojson([encode(f["geometry"]) for f in rows])
    west, south, east, north = sh.total_bounds(features)
    if (not sh.is_valid(features).all() or sh.is_empty(features).any()
            or not (144.7 < west < east < 145.2 and -38 < south < north < -37.6)):
        raise ValueError(f"Invalid or misplaced {layer} geometry")
    return info, [r["properties"] for r in rows], features


def identifier(value):
    return type(value) is int and 0 < value < 2**32


def feature_key(layer, row, geometry):
    if layer == PITS:
        value = row["asset_number"]
        if not identifier(value):
            raise ValueError("Invalid council pit number")
        return f"pit-{value}", value
    if row.get("carrying") != "Stormwater":
        raise ValueError("Unexpected drain contents")
    ref = row["ref"]
    if identifier(ref):
        return f"pipe-{ref}", ref
    if ref is not None and (type(ref) is not int or ref != 0):
        raise ValueError("Invalid council pipe reference")
    # A missing or zero reference is not a usable ID. Keep such records
    # distinct without relying on row order or manufacturing a council number.
    return "pipe-local-"+digest(encode([row, sh.get_coordinates(geometry).tolist()]))[:20], None


def endpoint_gap(line, pit):
    # Some published lines point the opposite way. Never infer the direction
    # from line order or connect a distant pit just because its number matches.
    return min(GEOD.inv(x, y, pit.x, pit.y)[2] for x, y in (line.coords[0], line.coords[-1]))


def record(layer, i, properties, geom, key, ref, pits):
    pit = layer == PITS
    name = (properties.get("object_type_lupvalue") or properties.get("asset_description") or "Pit") if pit else "Drainpipe"
    material = properties.get("construction_material_lupvalue" if pit else "material")
    # Retain codes, zeroes and unknown units verbatim. No depths are calculated.
    attrs = {k: str(v) for k, v in properties.items() if v is not None and k not in ("geo_point_2d", "lat", "lon")}
    item = {"key": key, "layer": layer, "sourceRow": i+1, "name": name, "attributes": attrs}
    if ref is not None:
        item["reference"] = ref
    if material:
        item["material"] = material
    if not pit:
        for field, attr in (("upstr_pit", "upstream"), ("dnstr_pit", "downstream")):
            number = properties[field]
            if number is None:
                continue
            if not identifier(number):
                raise ValueError(f"Invalid {field}")
            item[attr] = {"number": number}
            if number in pits:
                item[attr]["endpointGapM"] = round(endpoint_gap(geom, pits[number]), 3)
    return {"asset": item, "geometry": sh.geometry.mapping(geom)}


def neighbourhoods(pins, boundary, records, geometries):
    # Search a conservative candidate square. At these latitudes 0.001°
    # exceeds 87 m in both axes. Apply the radial test before rounding.
    index = sh.STRtree(geometries)
    points = sh.points(pins)
    active = points[sh.covers(boundary, points)]
    if not len(active):
        raise ValueError("No registered City of Melbourne pins")
    results = []
    for pin in active:
        x, y = pin.x, pin.y
        ids = index.query(sh.box(x-.001, y-.001, x+.001, y+.001))
        proj = Transformer.from_crs("EPSG:4326", f"+proj=aeqd +lon_0={x} +lat_0={y} +ellps=WGS84", always_xy=True)
        local = sh.transform(geometries[ids], proj.transform, interleaved=False)
        origin = sh.Point(0, 0)
        distances = sh.distance(origin, local)
        matches = []
        for hit in np.flatnonzero(distances <= RADIUS_M):
            i = ids[hit]
            distance = float(distances[hit])
            point = sh.get_point(sh.shortest_line(origin, local[hit]), -1)
            lon, lat = proj.transform(point.x, point.y, direction="INVERSE")
            if not all(map(math.isfinite, [distance, lon, lat])):
                raise ValueError("Invalid pin distance")
            matches.append({"key": records[i][0], "distanceM": round(distance, 3), "nearestLon": lon, "nearestLat": lat})
        matches.sort(key=lambda hit: (hit["distanceM"], hit["key"]))
        results.append({"lon": x, "lat": y, "matches": matches})
    return results


def prepare(datasets, pins):
    _, council, border = datasets[BOUNDARY]
    if len(border) != 1 or council[0]["name"] != "City of Melbourne":
        raise ValueError("Unexpected municipality")
    records, features, pits = [], [], {}
    for layer in (PITS, PIPES):
        _, rows, shapes = datasets[layer]
        for i, (row, geom) in enumerate(zip(rows, shapes, strict=True)):
            key, ref = feature_key(layer, row, geom)
            records.append((key, layer, i, row, ref))
            features.append(geom)
            if layer == PITS:
                pits[ref] = geom
    if len({r[0] for r in records}) != len(records):
        raise ValueError("Duplicate stormwater record")
    nearby = neighbourhoods(pins, border[0], records, np.array(features))
    used = {m["key"] for pin in nearby for m in pin["matches"]}
    assets = [record(layer, i, row, features[j], key, ref, pits)
              for j, (key, layer, i, row, ref) in enumerate(records) if key in used]
    return {"schema": 1, "sources": [datasets[k][0] for k in SHAPES], "radiusM": RADIUS_M,
            "assets": assets, "pins": nearby}


def build(download=False, cache=CACHE, output=OUTPUT, register=REGISTER):
    files, datasets = {}, {}
    if download:
        for name in SHAPES:
            for suffix, route in (("-metadata.json", ""), (".geojson", "/exports/geojson")):
                response = requests.get(CATALOG+name+route, timeout=120)
                response.raise_for_status()
                files[name+suffix] = response.content
        files["retrieved.txt"] = dt.datetime.now(dt.UTC).isoformat().encode()

    def read(name):
        return files[name] if download else (cache/name).read_bytes()

    for layer in SHAPES:
        datasets[layer] = source(layer, read(layer+"-metadata.json"), read(layer+".geojson"), read("retrieved.txt").decode())
    with closing(sqlite3.connect(f"file:{register}?mode=ro", uri=True)) as db:
        pins = db.execute("SELECT DISTINCT lon,lat FROM addresses WHERE state='VIC' ORDER BY lon,lat").fetchall()
    data = prepare(datasets, pins)
    raw = encode(data)
    for name, payload in files.items():
        write_file(cache/name, payload)
    write_file(output, raw)
    write_file(output.with_suffix(".sha256"), digest(raw).encode())
    print(len(data["pins"]), "pin locations,", len(data["assets"]), "distinct records,",
          sum(len(p["matches"]) for p in data["pins"]), "nearby matches,", len(raw), "bytes,", digest(raw)[:24])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Refresh the three public council exports.")
    build(parser.parse_args().download)
