"""Intersect a complete Vicmap Planning snapshot with registered lot outlines.

These are planning controls. They do not describe the flood depth, likelihood or
safety of a site. Ignore addresses with ambiguous geometry or outside coverage.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import tempfile
from collections import Counter
from pathlib import Path

import requests
import shapely as shp

from .street_frontage import project
from .street_index import DISTRICT, REGISTER, encode, generation, metadata, readonly, sha
from .vicmap_elevation import REGIONS
from .vicmap_streets import query

CACHE = Path("data/vicmap/planning")
OUTPUT = REGISTER.with_name("planning.sqlite")
SOURCES = {
    "plan_overlay": "https://discover.data.vic.gov.au/dataset/vicmap-planning-planning-scheme-overlay-polygon",
    "plan_zone": "https://discover.data.vic.gov.au/en_AU/dataset/vicmap-planning-planning-scheme-zone-polygon",
}
CREDIT = "Vicmap Planning © State of Victoria, Department of Transport and Planning, CC BY 4.0"
CONTROLS = {
    "FO": "Floodway Overlay",
    "LSIO": "Land Subject to Inundation Overlay",
    "SBO": "Special Building Overlay",
    "UFZ": "Urban Floodway Zone",
    "FMZ": "Flood Management Zone",
    "FMO": "Flood Management Overlay",
    "FMOM": "Flood Management Overlay, moderate schedule",
    "FMOH": "Flood Management Overlay, high schedule",
    "FMOVH": "Flood Management Overlay, very high schedule",
}
ZONES = {"UFZ", "FMZ"}


def check(payload, layer):
    rows = payload["features"]
    if (
        payload.get("type") != "FeatureCollection"
        or not rows
        or len(rows) != payload["numberMatched"]
        or len(rows) != payload["numberReturned"]
        or not payload["crs"]["properties"]["name"].endswith("::4326")
        or not payload.get("timeStamp")
    ):
        raise ValueError(f"Incomplete {layer} coverage")
    last = -1
    for row in rows:
        p = row["properties"]
        if p["ufi"] <= last or not p["zone_code"] or row["geometry"]["type"] not in {"Polygon", "MultiPolygon"}:
            raise ValueError("Invalid planning feature or repeated identifier")
        last = p["ufi"]
        code = re.sub(r"[0-9]+$", "", p["zone_code"])
        if code in CONTROLS and layer == ("plan_zone" if code in ZONES else "plan_overlay"):
            yield row, code
        elif code in CONTROLS or code.startswith(("FMO", "FMZ")) or re.search(
            r"flood|special building|inundation|overland flow", p["zone_description"], re.I
        ):
            raise ValueError(f"Review new flood control code {p['zone_code']} before publishing coverage")


def snapshot(directory, download=False, *, full=False):
    """Validate both layers even when retaining the complete records for site design."""
    sources, regions = {}, {}
    for name, bounds in REGIONS.items():
        sources[name] = {}
        controls, layers = [], {}
        for layer in SOURCES:
            url = query(layer, bounds) + "&count=4000&sortBy=ufi"
            file = directory / f"{name}-{layer}.json"
            if download:
                response = requests.get(url, timeout=120)
                response.raise_for_status()
                file.write_bytes(response.content)
            raw = file.read_bytes()
            data = json.loads(raw)
            controls.extend(check(data, layer))
            if full:
                layers[layer] = data["features"]
            sources[name][layer] = {
                "url": url, "matched": data["numberMatched"], "retrieved": data["timeStamp"],
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
        regions[name] = layers if full else Coverage(shp.box(*bounds), controls)
    return regions, sources


def freeze(cache=CACHE, *, local=None):
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache) as temp:
        stage = Path(temp)
        if local is not None:
            for name in REGIONS:
                for layer in SOURCES:
                    file = f"{name}-{layer}.json"
                    (stage / file).write_bytes((local / file).read_bytes())
        _, sources = snapshot(stage, download=local is None)
        raw = encode(sources)
        version = sha(raw)[:16]
        (stage / "sources.json").write_text(raw)
        if not (cache / version).exists():
            stage.rename(cache / version)
        read(cache, version)
        with tempfile.NamedTemporaryFile(dir=cache, mode="w", delete=False) as pointer:
            pointer.write(version + "\n")
        Path(pointer.name).replace(cache / "current")


def read(cache=CACHE, version=None, *, full=False):
    version = version or (cache / "current").read_text().strip()
    if not re.fullmatch(r"[a-f0-9]{16}", version):
        raise ValueError("Invalid planning snapshot")
    directory = cache / version
    raw = (directory / "sources.json").read_text()
    regions, sources = snapshot(directory, full=full)
    if sha(raw)[:16] != version or encode(sources) != raw:
        raise ValueError("Planning snapshot does not match its manifest")
    return regions, sources


def polygons(geometry):
    if geometry.is_empty:
        return
    if geometry.geom_type == "Polygon":
        yield geometry
    elif geometry.geom_type in ("MultiPolygon", "GeometryCollection"):
        for part in geometry.geoms:
            yield from polygons(part)


class Coverage:
    def __init__(self, window, rows):
        self.window = window
        shapes, self.controls = [], []
        for feature, category in rows:
            p = feature["properties"]
            geom = shp.from_geojson(encode(feature["geometry"]))
            if not geom.is_valid:
                geom = shp.make_valid(geom)
            clipped = list(polygons(geom.intersection(window)))
            if not clipped:
                # A WFS bounding box may include a distant part of a large polygon.
                continue
            for part in clipped:
                shapes.append(part)
                self.controls.append({
                    "code": p["zone_code"], "name": CONTROLS[category], "ufi": p["ufi"], "council": p["lga"],
                    "layer": "plan_zone" if category in ZONES else "plan_overlay",
                })
        self.index = shp.STRtree(shapes)

    def for_lot(self, lot):
        if lot.geom_type not in {"Polygon", "MultiPolygon"} or not lot.is_valid or lot.is_empty or not self.window.covers(lot):
            return None
        pieces, features = [], []
        for i in sorted(self.index.query(lot, predicate="intersects")):
            for part in polygons(lot.intersection(self.index.geometries[i])):
                area = project(part).area
                if area < 0.01:
                    continue
                pieces.append(part)
                features.append({
                    **self.controls[i], "areaM2": round(area, 2),
                    "geometry": json.loads(shp.to_geojson(shp.orient_polygons(part))),
                })
        if not pieces:
            return {"areaM2": 0, "percent": 0, "controls": []}
        overlap = shp.union_all(pieces)
        # The local affine scale cancels in a ratio. Retain small intersections
        # when filtering, even if their displayed percentage rounds to zero.
        share = 100 * overlap.area / lot.area
        percent = round(share, 6)
        if percent == 0:
            percent = share
        if percent == 100 and not overlap.covers(lot):
            percent = min(share, math.nextafter(100, 0))
        return {"areaM2": round(project(overlap).area, 2), "percent": percent, "controls": features}


def build(output=OUTPUT, registers=(REGISTER, DISTRICT), cache=CACHE):
    regions, sources = read(cache)
    version = sha(encode(sources) + "/planning-2")[:16]
    seen, counts = set(), Counter()
    with generation(output) as db:
        metadata(db, version=version, sources=sources, credit=CREDIT, urls=SOURCES)
        db.execute("CREATE TABLE lot (key TEXT PRIMARY KEY, region TEXT, result TEXT)")
        for register in registers:
            if not register.exists():
                continue
            with readonly(register) as src:
                for (raw,) in src.execute("SELECT geometry FROM surface"):
                    key = sha(raw)
                    if key in seen:
                        continue
                    seen.add(key)
                    lot = shp.from_geojson(raw)
                    for name, region in regions.items():
                        result = region.for_lot(lot)
                        if result is not None:
                            db.execute("INSERT INTO lot VALUES (?,?,?)", (key, name, encode(result)))
                            counts[name] += 1
                            if result["controls"]:
                                counts[name + "_overlap"] += 1
                            break
        if not counts:
            raise ValueError("No supported lots. Install the property register first.")
    return {"version": version, "outlines": counts}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="Fetch both published planning layers for both windows")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.refresh:
        freeze()
    print(encode(build(args.output)))
