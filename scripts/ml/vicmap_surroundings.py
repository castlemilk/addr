"""Whole public Vicmap parcels, road casements and transport lines near registered pins.

Fetch a fixed district in MGA2020 zone 55. WFS rounds GeoJSON coordinates to
six decimals. Requesting metres avoids the collapsed polygon vertices in the
geographic export. The source features are never snapped or reassigned to lots.
"""
from __future__ import annotations

import argparse
import hashlib
import math
import sqlite3
import tempfile
from collections import defaultdict
from contextlib import closing
from pathlib import Path

import numpy as np
import shapely as sh
from pyproj import Transformer

from .rainfall import encode, write_file
from .vicmap_streets import SOURCES, feature_pages

ROOT = Path("data/vicmap/surroundings")
OUTPUT = ROOT / "nearby.json"
CACHE = ROOT / "source"
REGISTER = Path("data/australia_geo.db")
BOUNDS = (144.935, -37.827, 144.974, -37.806)
DISTRICT = Path("data/property-register/mooroolbark/current.sqlite")
MOOROOLBARK = (145.292, -37.8055, 145.3564, -37.7555)
CELL_SCALE = 200
CRS = 7855
RADIUS_M = 120
PARCELS, RESERVES, ROADS = "parcel_view", "road_casement_polygon", "tr_road"
LAYERS = {PARCELS: "MultiPolygon", RESERVES: "Polygon", ROADS: "LineString"}
URLS = {**SOURCES, PARCELS: "https://discover.data.vic.gov.au/dataset/vicmap-property-parcel-polygon"}
TO_LONLAT = Transformer.from_crs(CRS, 4326, always_xy=True)


def attributes(layer, props):
    ufi, pfi = str(props["ufi"]), str(props["pfi"])
    if not all(value.isascii() and value.isdecimal() and int(value) > 0 for value in (ufi, pfi)):
        raise ValueError("Invalid Vicmap identifier")
    item = {"layer": layer, "ufi": ufi, "pfi": pfi}
    if layer == ROADS:
        item["featureType"] = props["feature_type_code"]
        name = props.get("ezi_road_name_label")
        if name:
            item["name"] = name
    else:
        # A = approved, G = ground. A proposed or vertically separated
        # parcel cannot substitute for the ground parcel at an address.
        if layer == PARCELS and props["status"] != "A":
            return None
        if props["z_level"] != "G":
            return None
    return item


def read_layer(layer, cache, download, bounds=BOUNDS):
    features, pages = feature_pages(layer, cache, download, bounds, epsg=CRS)
    sources = [{"layer": layer, "url": URLS[layer], "download": page["url"], "retrieved": page["fetched"],
                "records": page["count"], "sha256": page["sha256"]} for page in pages]
    if any(f["type"] != "Feature" or f["geometry"]["type"] != LAYERS[layer] for f in features):
        raise ValueError(f"Unexpected {layer} geometry")
    if len({str(f["properties"]["pfi"]) for f in features}) != len(features):
        raise ValueError(f"Repeated {layer} PFI")
    shapes = sh.from_geojson([encode(f["geometry"]) for f in features])
    if not sh.is_valid(shapes).all() or sh.is_empty(shapes).any():
        raise ValueError(f"Invalid source geometry in {layer}")
    geo = sh.transform(shapes, TO_LONLAT.transform, interleaved=False)
    # WFS returns bounding-box hits. A curved road may miss the window even
    # when its envelope overlaps. Allow ~5 m reprojection tolerance here only.
    # select() still checks whole geometries at the exact 120 m threshold.
    if (not sh.is_valid(geo).all() or not sh.intersects(sh.envelope(geo), sh.box(*bounds).buffer(.00005)).all()
            or not sh.covered_by(geo, sh.box(144, -39, 146, -37)).all()):
        raise ValueError(f"Unexpected {layer} coordinate range")
    keep = []
    for f, geom in zip(features, geo, strict=True):
        item = attributes(layer, f["properties"])
        if item:
            keep.append((item, geom))
    if not keep:
        raise ValueError(f"No usable {layer} features")
    return sources, keep


def select(rows, pins, bounds=BOUNDS, *, index=None):
    # At Melbourne latitudes .002° is at least 174 m in either direction.
    # Require the entire search to be in the download, even for empty results.
    west, south, east, north = bounds
    tree = index if index is not None else sh.STRtree([g for _, g in rows])
    geometry = tree.geometries
    locations, used = [], set()
    for lon, lat in pins:
        window = (lon-.002, lat-.002, lon+.002, lat+.002)
        if window[0] < west or window[1] < south or window[2] > east or window[3] > north:
            continue
        ids = tree.query(sh.box(*window))
        proj = Transformer.from_crs(4326, f"+proj=aeqd +lon_0={lon} +lat_0={lat} +ellps=WGS84", always_xy=True)
        local = sh.transform(geometry[ids], proj.transform, interleaved=False)
        origin = sh.Point(0, 0)
        distances = sh.distance(origin, local)
        if not np.isfinite(distances).all():
            raise ValueError("Invalid distance")
        matches = []
        for hit in np.flatnonzero(distances <= RADIUS_M):
            i = ids[hit]
            source = rows[i][0]
            distance = float(distances[hit])
            relation = "nearby"
            if distance == 0:
                relation = "inside" if source["layer"] != ROADS and local[hit].contains(origin) else "boundary"
            used.add(i)
            matches.append({"layer": source["layer"], "ufi": source["ufi"], "relation": relation,
                            "distanceM": round(distance, 3)})
        matches.sort(key=lambda m: (m["distanceM"], m["layer"], m["ufi"]))
        locations.append({"lon": lon, "lat": lat, "matches": matches})
    if not locations:
        raise ValueError("No registered pins with complete Vicmap coverage")
    records = [{"record": rows[i][0], "geometry": sh.geometry.mapping(geometry[i])} for i in sorted(used)]
    return {"pins": locations, "records": records}


def tile_key(lon, lat):
    return f"{math.floor(lon*CELL_SCALE)}_{math.floor(lat*CELL_SCALE)}"


def district_tiles(rows, pins, metadata, folder):
    """Keep the browser and worker from loading a suburb of matches per address.

    Each small tile uses the same format as the city snapshot. The manifest
    binds every tile to one release and is published last. Features crossing
    a tile edge remain whole and searches use the entire district index.
    """
    groups = defaultdict(list)
    w, s, e, n = metadata["bounds"]
    for x, y in sorted(set(pins)):
        if x-.002 >= w and x+.002 <= e and y-.002 >= s and y+.002 <= n:
            groups[tile_key(x, y)].append((x, y))
    if not groups:
        raise ValueError("No pins with complete district coverage")
    index = sh.STRtree([g for _, g in rows])
    tiles, features = {}, set()
    matches = size = 0
    for key, points in groups.items():
        data = select(rows, points, metadata["bounds"], index=index)
        features.update((r["record"]["layer"], r["record"]["ufi"]) for r in data["records"])
        matches += sum(len(p["matches"]) for p in data["pins"])
        raw = encode({**metadata, **data})
        size += len(raw)
        checksum = hashlib.sha256(raw).hexdigest()
        write_file(folder / (checksum+".json"), raw)
        tiles[key] = checksum
    print(len(tiles), "tiles,", sum(map(len, groups.values())), "pins,", len(features), "features,",
          matches, "matches,", size, "bytes")
    return {"schema": 1, "scale": CELL_SCALE, "tiles": tiles}


def build(download=False, cache=CACHE, output=OUTPUT, register=REGISTER, *, district=None):
    bounds = MOOROOLBARK if district else BOUNDS
    sources, rows = [], []
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp) if download else cache
        for layer in LAYERS:
            pages, kept = read_layer(layer, directory, download, bounds)
            sources.extend(pages)
            rows.extend(kept)
        with closing(sqlite3.connect(f"file:{register}?mode=ro", uri=True)) as db:
            pins = db.execute("SELECT DISTINCT lon,lat FROM addresses WHERE state='VIC' ORDER BY lon,lat").fetchall()
        metadata = {"schema": 1, "bounds": bounds, "radiusM": RADIUS_M, "sources": sources}
        if district:
            with closing(sqlite3.connect(f"file:{district}?mode=ro", uri=True)) as db:
                pins.extend(db.execute("""SELECT r.lon,r.lat FROM record r JOIN official ON pfi=address_id
                                       WHERE active AND numbered AND inside_boundary"""))
            data = district_tiles(rows, pins, metadata, output.parent/"tiles")
        else:
            data = {**metadata, **select(rows, pins)}
        content = encode(data)
        version = hashlib.sha256(content).hexdigest()
        if download:
            for item in directory.iterdir():
                write_file(cache/item.name, item.read_bytes())
    write_file(output, content)
    write_file(output.with_suffix(".sha256"), version.encode())
    if district:
        print("Mooroolbark release", version[:24])
    else:
        print(len(data["pins"]), "locations,", len(data["records"]), "distinct features,",
              sum(len(p["matches"]) for p in data["pins"]), "matches,", len(content), "bytes,", version[:24])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Fetch the fixed Melbourne district from public WFS.")
    parser.add_argument("--mooroolbark", action="store_true", help="Include both registers in the Mooroolbark window.")
    args = parser.parse_args()
    if args.mooroolbark:
        root = ROOT / "mooroolbark"
        build(args.download, root / "source", root / "nearby.json", district=DISTRICT)
    else:
        build(args.download)
