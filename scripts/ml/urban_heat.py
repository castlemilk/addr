"""Index Victoria's 2018 urban heat and vegetation layers for the site explorer.

Request a fixed district window. No address, selected area or site outline leaves
the machine. Keep the returned shapes unchanged for joins. Map previews alone
use the district's 10⁻⁷ degree integer scale.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import re
from pathlib import Path
from urllib.parse import urlencode

import numpy as np
import requests
import shapely as shp
from shapely.geometry import shape

from .rainfall import ROOT, encode, write_file
from .street_index import DISTRICT, digest, readonly
from .vicmap_streets import BOUNDS

FOLDER = ROOT / "heat"
CACHE = FOLDER / "source"
OUTPUT = FOLDER / "heat.json"
SERVICE = "https://spatial.planning.vic.gov.au/gis/rest/services/cooling_greening/MapServer"
BLOCKS = 55
SUBURBS = 54
SITES = DISTRICT.parent.parent / "analysis.sqlite"
COVER = {
    "vegetationPercent": "PERANYVEG",
    "treePercent": "PERANYTREE",
    "grassPercent": "PERGRASS",
    "shrubPercent": "PERSHRUB",
    "smallTreePercent": "PERTR03_10",
    "mediumTreePercent": "PERTR10_15",
    "largeTreePercent": "PERTR15PL",
}


def url(layer: int, *, ids=False, native=False):
    query = {
        "f": "json" if ids or native else "geojson",
        "geometry": ",".join(map(str, BOUNDS)),
        "geometryType": "esriGeometryEnvelope",
        "inSR": 4326,
        "spatialRel": "esriSpatialRelIntersects",
    }
    if ids:
        query.update(returnIdsOnly="true", returnGeometry="false")
    else:
        query.update(
            outFields="*",
            returnGeometry="true",
            outSR=3111 if native else 4326,
            orderByFields="OBJECTID ASC",
        )
    return f"{SERVICE}/{layer}/query?" + urlencode(query)


def source_file(file: Path, endpoint: str, download: bool):
    if not file.exists() and download:
        response = requests.get(endpoint, timeout=(15, 90))
        response.raise_for_status()
        doc = response.json()
        if (
            doc.get("error")
            or doc.get("exceededTransferLimit")
            or not (doc.get("objectIds") or doc.get("features"))
        ):
            raise ValueError(f"Missing or truncated response for {file.name}")
        write_file(file, response.content)
    raw = file.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def reading(row, layer):
    code = row["MB_CODE16"] if layer == BLOCKS else row["LOCALITY"]
    if (
        not isinstance(code, str)
        or not code.strip()
        or (layer == BLOCKS and not re.fullmatch("[0-9]{11}", code))
    ):
        raise ValueError("Missing or invalid area code")
    values = {key: row[field] for key, field in COVER.items()}
    excess = row["UHI18_M"]
    if (
        type(excess) not in (int, float)
        or not math.isfinite(excess)
        or any(type(v) not in (int, float) or not 0 <= v <= 100 for v in values.values())
    ):
        raise ValueError(f"Missing or invalid heat or vegetation value for {code}")
    trees = sum(values[k + "TreePercent"] for k in ("small", "medium", "large"))
    if (
        abs(trees - values["treePercent"]) > 1e-6
        or abs(
            trees + values["grassPercent"] + values["shrubPercent"] - values["vegetationPercent"]
        )
        > 1e-6
    ):
        raise ValueError(f"Vegetation classes disagree for {code}")
    return dict(code=code, sourceId=row["OBJECTID"], excessC=excess, **values)


def read_layer(layer, cache, download):
    ids_url, data_url = url(layer, ids=True), url(layer)
    ids, ids_digest = source_file(cache / f"{layer}.ids.json", ids_url, download)
    file = cache / f"{layer}.geojson"
    data, checksum = source_file(file, data_url, download)
    features = data["features"]
    keys = [f["properties"]["OBJECTID"] for f in features]
    if (
        not keys
        or len(set(keys)) != len(keys)
        or data.get("type") != "FeatureCollection"
        or data.get("exceededTransferLimit")
        or ids.get("exceededTransferLimit")
        or ids["objectIdFieldName"] != "OBJECTID"
        or keys != sorted(ids["objectIds"])
        or keys != [f["id"] for f in features]
    ):
        raise ValueError(f"Incomplete or duplicate features in layer {layer}")
    values = [reading(f["properties"], layer) for f in features]
    shapes = np.array([shape(f["geometry"]) for f in features])
    if (
        len({v["code"] for v in values}) != len(values)
        or not all(g.geom_type in ("Polygon", "MultiPolygon") for g in shapes)
        or not shp.is_valid(shapes).all()
        or not shp.coverage_is_valid(shapes)
        or not shp.intersects(shapes, shp.box(*BOUNDS)).all()
    ):
        raise ValueError(f"Check boundaries in layer {layer}")
    source = dict(
        layer=layer,
        count=len(keys),
        url=data_url,
        sha256=checksum,
        idsUrl=ids_url,
        idsSha256=ids_digest,
        retrieved=dt.datetime.fromtimestamp(file.stat().st_mtime, dt.UTC).date().isoformat(),
    )
    return source, values, shapes


def pins_in(points, regions, values):
    # Never choose arbitrarily on a common boundary. A point in a hole misses.
    result = [None] * len(points)
    for pin, region in shp.STRtree(regions).query(points, predicate="covered_by").T:
        result[pin] = values[region]["code"] if result[pin] is None else "boundary"
    return result


def lot_shares(lots, blocks, values):
    # The district uses constant metres per degree on each axis. Both
    # factors cancel in this ratio. Retain even very small positive areas.
    lot_id, block_id = shp.STRtree(blocks).query(lots, predicate="intersects")
    common = shp.area(shp.intersection(lots[lot_id], blocks[block_id]))
    percentages = 100 * common / shp.area(lots)[lot_id]
    result = [[] for _ in lots]
    for i, j, percent in zip(lot_id, block_id, percentages, strict=True):
        if percent > 0:
            result[i].append([values[j]["code"], min(100.0, float(percent))])
    # Decide complete coverage from geometry. Summing intersections alone
    # mapped a fully enclosed site at 2 Demartini Close as partial.
    extent = shp.coverage_union_all(blocks)
    shp.prepare(extent)
    for parts, full in zip(result, shp.covers(extent, lots), strict=True):
        parts.sort(key=lambda item: (-item[1], item[0]))
        total = math.fsum(p[1] for p in parts)
        if total > 100.000001 or (full and abs(total - 100) > 1e-6):
            raise ValueError("Overlapping or incomplete heat blocks")
        if full:
            parts[0][1] = 100.0 - math.fsum(p[1] for p in parts[1:])
    return result


def preview(geometry):
    rings = []
    for polygon in shp.get_parts(geometry):
        for ring in shp.get_rings(polygon):
            points = np.rint(shp.get_coordinates(ring)[:-1] * 1e7).astype(np.int64)
            rings.append({"path": points.flatten().tolist()})
    return rings


def registered_sites(db_path):
    with readonly(db_path) as db:
        files = json.loads(db.execute("SELECT value FROM metadata WHERE key='files'").fetchone()[0])
        inputs = {str(f): digest(f) for f in (DISTRICT, DISTRICT.with_name("explore.sqlite"))}
        if any(files[k] != checksum for k, checksum in inputs.items()):
            raise ValueError("Build the site index from the current district before preparing heat")
        records = db.execute("SELECT id,info,lot FROM site ORDER BY id").fetchall()
    sites = [json.loads(info) for _, info, _ in records]
    lots = shp.from_geojson([g for _, _, g in records])
    addresses = [a for site in sites for a in site["addresses"]]
    points = shp.points([(a["lon"], a["lat"]) for a in addresses])
    if (
        not sites
        or len(set(a["id"] for a in addresses)) != len(points)
        or any(
            site["addresses"][0]["id"] != row[0] for site, row in zip(sites, records, strict=True)
        )
    ):
        raise ValueError("Check the registered address IDs")
    window = shp.box(*BOUNDS)
    if not shp.covers(window, points).all() or not shp.covers(window, lots).all():
        raise ValueError("The heat query window does not cover every registered site")
    return inputs, sites, lots, addresses, points


def build(cache=CACHE, output=OUTPUT, download=False):
    block_source, blocks, regions = read_layer(BLOCKS, cache, download)
    suburb_source, suburbs, localities = read_layer(SUBURBS, cache, download)
    inputs, sites, lots, addresses, points = registered_sites(SITES)
    codes = pins_in(points, regions, blocks)
    names = pins_in(points, localities, suburbs)
    shares = lot_shares(lots, regions, blocks)
    archive = {
        "schema": 1,
        "bounds": BOUNDS,
        "inputs": inputs,
        "blockSource": block_source,
        "suburbSource": suburb_source,
        "suburbs": suburbs,
        "blocks": [
            {"values": v, "rings": preview(g)} for v, g in zip(blocks, regions, strict=True)
        ],
        "pins": {
            a["id"]: [code, name] for a, code, name in zip(addresses, codes, names, strict=True)
        },
        "shares": {s["key"]: row for s, row in zip(sites, shares, strict=True)},
    }
    raw = encode(archive)
    checksum = hashlib.sha256(raw).hexdigest()
    write_file(output, raw)
    write_file(output.with_suffix(".sha256"), checksum.encode())
    mapped = sum(c not in (None, "boundary") for c in codes)
    print(
        f"{checksum[:24]} · {len(blocks)} blocks · {len(suburbs)} suburbs · "
        f"{mapped}/{len(codes)} mapped pins · {sum(map(bool, shares))}/{len(lots)} lots overlap"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Fetch missing public files")
    build(download=parser.parse_args().download)
