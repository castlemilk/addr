"""Index the two public Victorian service-area layers without sending an address.

Each one-hundredth of a degree cell has a surrounding margin. The property
reader can display both neighbours of a gap without parsing a state polygon
for every search. The source roles and overlapping areas stay independent.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
from urllib.parse import urlencode

import requests
import shapely
from shapely.geometry import box, mapping, shape

from .rainfall import encode, write_file

FOLDER = Path("data/vicmap/service-areas")
OUTPUT = FOLDER / "areas.json"
CACHE = FOLDER / "source"
# Every supported Victorian search pin, including the separate district register.
GRID = (14490, -3790, 14540, -3770)
PAD = .004
POWER = "electricity_distributor"
WATER = "water_corp"
SOURCES = {
    POWER: "https://spatial.planning.vic.gov.au/gis/rest/services/electricity_infrastructure/MapServer/9",
    WATER: "https://discover.data.vic.gov.au/dataset/water-corporations",
}
WATER_TYPES = {1: "Urban Water Corporation", 2: "Rural Water Corporation",
               3: "Melbourne Water Retailer", 4: "Melbourne Water Corporation"}
DISTRIBUTORS = {"AUSNET": "AusNet", "POWERCOR": "Powercor", "CITIPOWER": "CitiPower",
                "UNITED ENERGY": "United Energy", "JEMENA": "Jemena"}


def endpoint(layer):
    return "https://opendata.maps.vic.gov.au/geoserver/wfs?" + urlencode({
        "service": "WFS", "request": "GetFeature", "version": "2.0.0",
        "typeNames": "open-data-platform:"+layer, "srsName": "EPSG:4326",
        "outputFormat": "application/json", "count": 128,
    })


def metadata(layer, p):
    if layer == POWER:
        if p.get("energy_distributor") not in DISTRIBUTORS:
            raise ValueError("Unknown electricity distributor")
        name, role, key = DISTRIBUTORS[p["energy_distributor"]], "Electricity distributor", p["pfi"]
    else:
        name, role, key = p["watercorp_name"].strip(), p["watercorp_type"], p["watercorp_id"]
        if not role or role != WATER_TYPES.get(p["watercorp_type_id"]):
            raise ValueError("Unknown water corporation role")
    if not name or type(key) is not int or not 0 < key < 2**32:
        raise ValueError("Missing service area name or identifier")
    return {"layer": layer, "id": key, "name": name, "role": role}


def snapshot(layer, raw):
    source = json.loads(raw)
    rows = source["features"]
    if (source.get("type") != "FeatureCollection"
            or source.get("crs", {}).get("properties", {}).get("name") != "urn:ogc:def:crs:EPSG::4326"
            or not 0 < len(rows) < 128
            or not len(rows) == source.get("numberMatched") == source.get("numberReturned")):
        raise ValueError(f"Incomplete or unrecognised {layer} response")
    retrieved = dt.datetime.fromisoformat(source["timeStamp"].replace("Z", "+00:00"))
    if retrieved.utcoffset() != dt.timedelta():
        raise ValueError("Expected a UTC response timestamp")
    records = [metadata(layer, row["properties"]) for row in rows]
    if len(set(r["id"] for r in records)) != len(rows):
        raise ValueError("Duplicate service area identifier")
    if layer == POWER:
        if len(rows) != len(DISTRIBUTORS) or {r["name"] for r in records} != set(DISTRIBUTORS.values()):
            raise ValueError("Incomplete set of electricity areas")
    elif {r["role"] for r in records} != set(WATER_TYPES.values()):
        raise ValueError("Missing water corporation roles")
    info = {"layer": layer, "url": SOURCES[layer], "download": endpoint(layer), "retrieved": source["timeStamp"],
            "sha256": hashlib.sha256(raw).hexdigest()}
    if layer == WATER:
        info["licence"] = "https://creativecommons.org/licenses/by/4.0/"
    return info, [(record, shape(row["geometry"])) for record, row in zip(records, rows, strict=True)]


def clip(geometry, window):
    if geometry.geom_type not in ("Polygon", "MultiPolygon") or geometry.is_empty:
        raise ValueError("Expected a service area polygon")
    if geometry.is_valid:
        return geometry.intersection(window)
    # An off-window ring touches itself in the United Energy record. Do not
    # substitute a repaired boundary. Require agreement in the study region.
    result = shapely.clip_by_rect(geometry, *window.bounds)
    repaired = shapely.make_valid(geometry)
    if not result.is_valid or not result.equals(repaired.intersection(window)):
        raise ValueError("Invalid source changes the service area in the local window")
    return result


def polygons(g):
    if g.is_empty or g.area == 0:
        return []
    if g.geom_type == "Polygon":
        return [g]
    return [part for child in g.geoms for part in polygons(child)]


def index(records, grid=GRID):
    west, south, east, north = grid
    window = box(west/100-PAD, south/100-PAD, east/100+PAD, north/100+PAD)
    local = [(record, clip(source, window)) for record, source in records]
    local = [(record, part) for record, part in local if part.area]
    if {r["layer"] for r, _ in local} != set(SOURCES):
        raise ValueError("Missing local area coverage")
    for _, part in local:
        shapely.prepare(part)
    cells = []
    for y in range(south, north):
        for x in range(west, east):
            frame = box(x/100-PAD, y/100-PAD, (x+1)/100+PAD, (y+1)/100+PAD)
            areas = []
            for i, (_, part) in enumerate(local):
                if not part.intersects(frame):
                    continue
                pieces = [frame] if part.covers(frame) else polygons(part.intersection(frame))
                if pieces:
                    shape_ = shapely.MultiPolygon(pieces)
                    if not shape_.is_valid:
                        raise ValueError("Invalid service area clip")
                    areas.append([i, mapping(shapely.orient_polygons(shape_))["coordinates"]])
            cells.append({"bounds": frame.bounds, "areas": areas})
    return {"grid": grid, "records": [record for record, _ in local], "cells": cells}


def build(cache=CACHE, output=OUTPUT, download=False):
    records, sources, originals = [], [], {}
    for layer in SOURCES:
        if download:
            response = requests.get(endpoint(layer), timeout=100)
            response.raise_for_status()
            raw = response.content
        else:
            raw = (cache / (layer + ".json")).read_bytes()
        info, items = snapshot(layer, raw)
        sources.append(info)
        records.extend(sorted(items, key=lambda pair: pair[0]["id"]))
        originals[layer] = raw
    archive = index(records)
    raw = encode({"schema": 1, "sources": sources, **archive})
    digest = hashlib.sha256(raw).hexdigest()
    if download:
        for layer, data in originals.items():
            write_file(cache / (layer + ".json"), data)
    write_file(output, raw)
    write_file(output.with_suffix(".sha256"), digest.encode())
    print(len(records), "source areas,", len(archive["records"]), "local,", len(archive["cells"]),
          "map windows,", len(raw), "bytes,", digest[:24])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Refresh the two complete, public WFS responses.")
    build(download=parser.parse_args().download)
