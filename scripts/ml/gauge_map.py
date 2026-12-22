"""Generalise fixed public Vicmap layers for the small offline station locator."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

from shapely import box, get_parts, line_merge, make_valid
from shapely.geometry import MultiLineString, shape

from .rainfall import ROOT, write_file
from .vicmap_elevation import CONTOURS, SOURCE
from .vicmap_streets import SOURCES, feature_pages

CACHE = ROOT / "locator"
OUTPUT = Path("src/gen/gauge-map.json")
STREAMS = "hy_watercourse"
WATER = "hy_water_area_polygon"
ROAD = "tr_road"
LAYERS = {
    ROAD: SOURCES[ROAD],
    STREAMS: "https://discover.data.vic.gov.au/dataset/vicmap-hydro-watercourse-line",
    WATER: "https://discover.data.vic.gov.au/dataset/vicmap-hydro-water-polygon",
    CONTOURS: SOURCE,
}
BOUNDS = (145.25, -37.843, 145.432, -37.746)
W, S, E, N = BOUNDS
CLIP = box(*BOUNDS)
# North-up equidistant cylindrical projection, true scale at the centre.
WIDTH = 1200
SPAN = (E - W) * math.cos(math.radians((N + S) / 2)) * 111_195
HEIGHT = round((N - S) * 111_195 / SPAN * WIDTH)


def path(line):
    coords = []
    for lon, lat in line.simplify(0.00027).coords:
        point = f"{round((lon - W) / (E - W) * WIDTH)},{round((N - lat) / (N - S) * HEIGHT)}"
        if not coords or point != coords[-1]:
            coords.append(point)
    return "M" + " ".join(coords) if len(coords) > 1 else ""


def group(layer, p):
    if layer == CONTOURS:
        return "contours" if p["altitude"] % 50 == 0 else None
    if layer == ROAD:
        if p["road_status"] != "O" or p["class_code"] not in (1, 2, 3, 4):
            return None
        return "arteries" if p["class_code"] <= 2 else "roads"
    if layer == WATER:
        return "areas"
    return "creeks" if p["name"] else "streams"


def build(download=False):
    CACHE.mkdir(parents=True, exist_ok=True)
    lines = defaultdict(list)
    areas = []
    dates = []
    for layer in LAYERS:
        rows, manifest = feature_pages(layer, CACHE, download, BOUNDS)
        dates.extend(page["fetched"][:10] for page in manifest)
        write_file(CACHE / f"{layer}.sources.json", json.dumps(manifest, indent=2).encode())
        print(layer, len(rows))
        for item in rows:
            key = group(layer, item["properties"])
            if not key:
                continue
            geom = shape(item["geometry"])
            if geom.geom_type != ("Polygon" if key == "areas" else "LineString"):
                raise ValueError(f"Unexpected {layer} geometry")
            for part in get_parts(CLIP.intersection(geom if geom.is_valid else make_valid(geom))):
                if key == "areas":
                    if part.area > 0.0000004:
                        areas.append(path(part.exterior) + "".join(path(hole) for hole in part.interiors))
                elif part.geom_type == "LineString" and not part.is_empty:
                    lines[key].append(part)
        del rows
    paths = {"areas": "".join(areas)}
    for key, values in lines.items():
        merged = line_merge(MultiLineString(values))
        paths[key] = "".join(path(line) for line in get_parts(merged) if line.length >= 0.001)
    if not all(paths.get(key) for key in ("contours", "areas", "creeks", "streams", "roads", "arteries")):
        raise ValueError("Incomplete gauge locator")
    result = {
        "credit": "Vicmap Transport, Hydro and Elevation © State of Victoria, Department of Transport and Planning",
        "licence": "https://creativecommons.org/licenses/by/4.0/",
        "sources": LAYERS, "dates": sorted(set(dates)), "bounds": BOUNDS,
        "width": WIDTH, "height": HEIGHT, "spanM": round(SPAN), "paths": paths,
    }
    write_file(OUTPUT, (json.dumps(result, ensure_ascii=False, indent=2) + "\n").encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Update all locator layers from Victoria's open WFS.")
    build(parser.parse_args().download)
